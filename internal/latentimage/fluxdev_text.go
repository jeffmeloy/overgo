package latentimage

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/comfyquant"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

const (
	fluxDevCLIPTokens = 77
	fluxDevT5Tokens   = 256
)

// fluxDevText encodes padded chunks as FluxCLIPEmbedder does in stable-diffusion.cpp
// 532d2c15c4, conditioning/conditioner.hpp. Only the first CLIP chunk supplies
// a pooled vector. Prompt weighting applies to T5 rows after each chunk returns.
func fluxDevText(ctx context.Context, clipPath, t5Path string, clipIDs, t5IDs []int32) (pooled, text []float32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(t5IDs) == 0 || len(t5IDs)%fluxDevT5Tokens != 0 {
		return nil, nil, fmt.Errorf("FLUX.1: expected 256-token T5 chunks, got %d tokens", len(t5IDs))
	}
	for chunk := range slices.Chunk(t5IDs, fluxDevT5Tokens) {
		if !slices.Contains(chunk, 1) {
			return nil, nil, errors.New("FLUX.1: T5 chunk lacks EOS")
		}
	}
	clip, err := fluxDevCLIPGraph(clipIDs)
	if err != nil {
		return nil, nil, err
	}
	pooled, err = runFluxDevEncoder(ctx, clipPath, clip, clipIDs[:fluxDevCLIPTokens])
	if err != nil {
		return nil, nil, err
	}
	t5, err := fluxDevT5Graph()
	if err != nil {
		return nil, nil, err
	}
	text, err = runFluxDevEncoder(ctx, t5Path, t5, t5IDs)
	if err != nil {
		return nil, nil, err
	}
	return pooled, text, nil
}

// fluxDevCLIPGraph pools after the full ViT-L/14 stack and final LayerNorm,
// independent of clip_skip (model/te/clip.hpp, CLIPTextModel::forward).
func fluxDevCLIPGraph(ids []int32) (*modelEncoderProgram, error) {
	const width, heads, hidden, tokens = 768, 12, 3072, fluxDevCLIPTokens
	if len(ids) < tokens {
		return nil, fmt.Errorf("FLUX.1: expected a padded CLIP chunk, got %d tokens", len(ids))
	}
	eos := slices.Index(ids[:tokens], 49407)
	if eos < 0 {
		return nil, errors.New("FLUX.1: CLIP chunk lacks EOS")
	}
	b := tensor.NewBuilder()
	p := &modelEncoderProgram{}
	w := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F16}
	p.input = b.Input("text_model.embeddings.token_embedding.weight", dtype.F32, tensor.MustShape(width, tokens))
	x := b.Add(p.input, w.InputOf(dtype.F32, "text_model.embeddings.position_embedding.weight", width, tokens))
	norm := func(name string, x *tensor.Tensor) *tensor.Tensor {
		return b.AffineLayerNorm(x, w.Input(name+".weight", width), w.Input(name+".bias", width), 1e-5)
	}
	linear := func(name string, x *tensor.Tensor, in, out uint64) *tensor.Tensor {
		return b.Add(b.MulMat(w.Input(name+".weight", in, out), x), w.Input(name+".bias", out))
	}
	for i := range 12 {
		prefix := fmt.Sprintf("text_model.encoder.layers.%d.", i)
		y := norm(prefix+"layer_norm1", x)
		headed := func(proj string) *tensor.Tensor {
			return b.Reshape(linear(prefix+"self_attn."+proj+"_proj", y, width, width), width/heads, heads, tokens)
		}
		attn := b.AttentionWithOptions(headed("q"), headed("k"), headed("v"), tensor.AttentionOptions{Causal: true, Scale: 1.0 / 8})
		x = b.Add(x, linear(prefix+"self_attn.out_proj", b.Reshape(attn, width, tokens), width, width))
		y = linear(prefix+"mlp.fc1", norm(prefix+"layer_norm2", x), width, hidden)
		x = b.Add(x, linear(prefix+"mlp.fc2", b.QuickGELU(y), hidden, width))
	}
	p.output = b.FlatSlice(norm("text_model.final_layer_norm", x), uint64(eos)*width, width)
	return p, b.Err()
}

// fluxDevT5Graph shares block zero's bidirectional bias and attends to all
// padding, as T5Stack does in model/te/t5.hpp. The reference scales K by
// sqrt(head width) before scaled attention, giving unit score scale.
func fluxDevT5Graph() (*modelEncoderProgram, error) {
	const width, heads, hidden, tokens = 4096, 64, 10240, fluxDevT5Tokens
	b := tensor.NewBuilder()
	p := &modelEncoderProgram{}
	w := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F8E4M3}
	p.input = b.Input("shared.weight", dtype.F32, tensor.MustShape(width, tokens))
	x := p.input
	bias := w.InputOf(dtype.F32, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", heads, 32)
	norm := func(name string, x *tensor.Tensor) *tensor.Tensor {
		return b.WeightedRMSNorm(x, w.Input(name+".weight", width), 1e-6)
	}
	for i := range 24 {
		prefix := fmt.Sprintf("encoder.block.%d.layer.", i)
		y := norm(prefix+"0.layer_norm", x)
		attention := prefix + "0.SelfAttention."
		headed := func(proj string) *tensor.Tensor {
			return b.Reshape(b.MulMat(w.Input(attention+proj+".weight", width, width), y), width/heads, heads, tokens)
		}
		attn := b.AttentionWithOptions(headed("q"), headed("k"), headed("v"),
			tensor.AttentionOptions{Bias: bias, RelativeBidirectional: true, Scale: tensor.UnitScale})
		x = b.Add(x, b.MulMat(w.Input(attention+"o.weight", width, width), b.Reshape(attn, width, tokens)))
		y = norm(prefix+"1.layer_norm", x)
		ff := prefix + "1.DenseReluDense."
		gate := b.GELUTanhExact(b.MulMat(w.Input(ff+"wi_0.weight", width, hidden), y))
		up := b.MulMat(w.Input(ff+"wi_1.weight", width, hidden), y)
		// T5DenseGatedActDense scales the input of wo to prevent half overflow.
		down := b.MulMat(w.Input(ff+"wo.weight", hidden, width), b.Scale(b.Multiply(gate, up), 1.0/32))
		x = b.Add(x, b.Scale(down, 32))
	}
	p.output = norm("encoder.final_layer_norm", x)
	return p, b.Err()
}

func runFluxDevEncoder(ctx context.Context, path string, p *modelEncoderProgram, ids []int32) (out []float32, err error) {
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	embedding := source.Tensors[p.input.Name]
	width, chunk := int(p.input.Shape.Dims[0]), int(p.input.Shape.Dims[1])
	if embedding.DType != "F16" || len(embedding.Shape) != 2 || embedding.Shape[1] != uint64(width) {
		return nil, fmt.Errorf("FLUX.1: expected F16 %s with width %d", p.input.Name, width)
	}
	for _, id := range ids {
		if id < 0 || uint64(id) >= embedding.Shape[0] {
			return nil, fmt.Errorf("FLUX.1: token %d outside %s", id, p.input.Name)
		}
	}
	rows := make([]int, chunk)
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, session.Close(ctx)) }()
	program, err := session.Compile(ctx, "FLUX.1 text encoder", nil, p.output)
	if err != nil {
		return nil, err
	}
	var buf weightBuffer
	for _, node := range p.weights {
		err = session.Bind(ctx, program, path, node.Name, node, func() ([]byte, error) {
			return fluxDevTextWeight(source, node, &buf)
		})
		if err != nil {
			return nil, fmt.Errorf("FLUX.1: %s: %w", node.Name, err)
		}
	}
	for tokens := range slices.Chunk(ids, chunk) {
		for i, id := range tokens {
			rows[i] = int(id)
		}
		data, err := safetensors.TensorRowsF32(embedding, width, rows)
		if err != nil {
			return nil, err
		}
		result, err := session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{
			p.input: {Shape: p.input.Shape, Data: data},
		})
		if err != nil {
			return nil, err
		}
		values := result[p.output].Data
		if !checked.AllFinite32(values) {
			return nil, fmt.Errorf("FLUX.1: nonfinite conditioning from %s", path)
		}
		if out == nil {
			out = values
		} else {
			out = append(out, values...)
		}
	}
	return out, nil
}

func fluxDevTextWeight(source *safetensors.Source, node *tensor.Tensor, buf *weightBuffer) ([]byte, error) {
	value := source.Tensors[node.Name]
	shape := node.Shape.Slice()
	slices.Reverse(shape)
	if !slices.Equal(value.Shape, shape) {
		return nil, fmt.Errorf("expected shape %v, got %v", shape, value.Shape)
	}
	if node.Type == dtype.F8E4M3 {
		size, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return nil, err
		}
		dst := buf.reserve(size)
		return dst, comfyquant.ReadFP8(source, node.Name, dst)
	}
	if value.DType != "F16" {
		return nil, fmt.Errorf("expected F16, got %q", value.DType)
	}
	if node.Type == dtype.F32 {
		return buf.read(value, node.Type)
	}
	dst := buf.reserve(uint64(value.Size()))
	_, err := value.ReadAt(dst, 0)
	return dst, err
}
