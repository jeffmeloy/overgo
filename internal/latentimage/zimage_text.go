package latentimage

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/comfyquant"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// zImageMixedEncode uses the GGUF only for BPE. The embedding and every
// residual weight come from BookStudio's mixed Qwen3 safetensors file.
func zImageMixedEncode(ctx context.Context, path, tokenizerPath, prompt string) (ids []int32, text []float32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	c := zImageConditioning(prompt)
	file, err := gguf.Open(tokenizerPath)
	if err != nil {
		return nil, nil, err
	}
	// Qwen3 defaults from stable-diffusion.cpp 532d2c15c4 model/te/llm.hpp.
	ids, _, scales, err := c.tokenize(file, 128000)
	if err = errors.Join(err, file.Close()); err != nil {
		return nil, nil, err
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	weights := zImageTextWeights{source}
	p, err := weights.graph(c, ids)
	if err != nil {
		return nil, nil, err
	}
	return c.run(ctx, path, ids, scales, p, weights.read)
}

type zImageTextWeights struct {
	*safetensors.Source
}

func (w zImageTextWeights) graph(c qwen3Conditioning, ids []int32) (*modelEncoderProgram, error) {
	embedding := w.Tensors["model.embed_tokens.weight"]
	if embedding.DType != "BF16" {
		return nil, errors.New("Z-Image: expected BF16 model.embed_tokens.weight")
	}
	rows := make([]int, len(ids))
	for i, id := range ids {
		rows[i] = int(id)
	}
	data, err := safetensors.TensorRowsF32(embedding, c.width, rows)
	if err != nil {
		return nil, err
	}
	embed := reference.Value{Shape: tensor.MustShape(uint64(c.width), uint64(len(ids))), Data: data}
	e := TextEncoderSpec{
		HiddenLayers: 36, SelectLayers: c.blocks, Heads: 32, KVHeads: 8, HeadDim: 128,
		RopeTheta: float64(c.ropeBase), Hidden: c.width, Intermediate: 9728,
	}
	return qwen3Graph(e, 1e-6, embed, nil, tensor.MulMatComputeExact, func(bind tensor.WeightInputs, layer int) (model.LayerGraphWeights, error) {
		prefix := fmt.Sprintf("model.layers.%d.", layer)
		var invalid error
		input := func(suffix string, width int, rows ...int) *tensor.Tensor {
			name := prefix + suffix + ".weight"
			value := w.Tensors[name]
			if len(rows) == 0 {
				if value.DType != "BF16" || !slices.Equal(value.Shape, []uint64{uint64(width)}) {
					invalid = fmt.Errorf("Z-Image: expected BF16 %s of width %d", name, width)
				}
				return bind.Input(name, uint64(width))
			}
			storage, columns := dtype.BF16, width
			switch value.DType {
			case "F8_E4M3":
				storage = dtype.F8E4M3
			case "U8":
				columns /= 2
			case "BF16":
			default:
				invalid = fmt.Errorf("Z-Image: unsupported %s storage %q", name, value.DType)
			}
			if !slices.Equal(value.Shape, []uint64{uint64(rows[0]), uint64(columns)}) {
				invalid = fmt.Errorf("Z-Image: %s shape %v, expected [%d %d]", name, value.Shape, rows[0], columns)
			}
			return bind.InputOf(storage, name, uint64(width), uint64(rows[0]))
		}
		h, q, kv := e.Hidden, e.Heads*e.HeadDim, e.KVHeads*e.HeadDim
		layerWeights := model.LayerGraphWeights{
			AttentionNorm:   input("input_layernorm", h),
			AttentionQ:      input("self_attn.q_proj", h, q),
			AttentionK:      input("self_attn.k_proj", h, kv),
			AttentionV:      input("self_attn.v_proj", h, kv),
			AttentionQNorm:  input("self_attn.q_norm", e.HeadDim),
			AttentionKNorm:  input("self_attn.k_norm", e.HeadDim),
			AttentionOutput: input("self_attn.o_proj", q, h),
			FeedForwardNorm: input("post_attention_layernorm", h),
			FeedForwardGate: input("mlp.gate_proj", h, e.Intermediate),
			FeedForwardUp:   input("mlp.up_proj", h, e.Intermediate),
			FeedForwardDown: input("mlp.down_proj", e.Intermediate, h),
		}
		return layerWeights, errors.Join(invalid, bind.Builder.Err())
	})
}

func (w zImageTextWeights) read(buf *weightBuffer, node *tensor.Tensor) ([]byte, error) {
	value := w.Tensors[node.Name]
	if value.DType == "BF16" {
		return buf.read(value, node.Type)
	}
	size, err := node.Shape.Bytes(node.Type)
	if err != nil {
		return nil, err
	}
	dst := buf.reserve(size)
	if value.DType == "F8_E4M3" {
		return dst, comfyquant.ReadFP8(w.Source, node.Name, dst)
	}
	return dst, comfyquant.DecodeNVFP4(w.Source, node.Name, dst)
}
