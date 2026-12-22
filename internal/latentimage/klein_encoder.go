package latentimage

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	tokens "overgo/internal/tokenizer"
)

// kleinEncode returns the padded prompt and each token's concatenated Qwen3 residuals.
func kleinEncode(ctx context.Context, ggufPath, prompt string, profile Profile) (tokens []int32, text []float32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	file, err := gguf.Open(ggufPath)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	spec, err := model.ReadSpec(file)
	if err != nil {
		return nil, nil, err
	}
	if spec.Architecture != "qwen3" || spec.EmbeddingLength != uint32(profile.Packed.TextHidden) {
		return nil, nil, fmt.Errorf("latent image: Klein requires a Qwen3 text encoder of width %d, got %s width %d", profile.Packed.TextHidden, spec.Architecture, spec.EmbeddingLength)
	}
	weights, err := model.ReadWeights(file, spec)
	if err != nil {
		return nil, nil, err
	}
	if weights.TokenEmbedding.Type != dtype.Q8_0 {
		return nil, nil, fmt.Errorf("latent image: Klein requires Q8_0 token embeddings, got %s", weights.TokenEmbedding.Type)
	}
	tokens, bias, err := kleinPrompt(file, prompt, profile)
	if err != nil {
		return nil, nil, err
	}
	indices := make([]uint32, len(tokens))
	for i, token := range tokens {
		indices[i] = uint32(token)
	}
	embed, err := model.LoadHostRows(ctx, file, weights.TokenEmbedding, indices)
	if err != nil {
		return nil, nil, err
	}
	p, err := kleinEncoderGraph(spec, weights, embed, bias, profile.Packed.ResidualAfterBlocks)
	if err != nil {
		return nil, nil, err
	}
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, session.Close(ctx)) }()
	program, err := session.Compile(ctx, "Klein text encoder", nil, p.output)
	if err != nil {
		return nil, nil, err
	}
	var buf weightBuffer
	for _, node := range p.weights {
		info, ok := file.Tensor(node.Name)
		if !ok {
			return nil, nil, fmt.Errorf("latent image: Klein text encoder is missing %s", node.Name)
		}
		err = session.Bind(ctx, program, ggufPath, info.Name, node, func() ([]byte, error) {
			if uint64(cap(buf)) < info.Size {
				buf = make(weightBuffer, info.Size)
			}
			data := buf[:info.Size]
			return data, file.ReadTensorData(info, data)
		})
		if err != nil {
			return nil, nil, fmt.Errorf("latent image: Klein text encoder %s: %w", info.Name, err)
		}
	}
	result, err := session.Execute(ctx, program, p.feeds)
	if err != nil {
		return nil, nil, err
	}
	return tokens, result[p.output].Data, nil
}

func kleinPrompt(file *gguf.File, prompt string, profile Profile) ([]int32, []float32, error) {
	kleinPromptPad := profile.Packed.PadID
	vocab, err := tokens.Load(file)
	if err != nil {
		return nil, nil, err
	}
	if pad, ok := vocab.ID("<|endoftext|>"); !ok || int(pad) != kleinPromptPad {
		return nil, nil, fmt.Errorf("latent image: Klein requires <|endoftext|> at %d", kleinPromptPad)
	}
	// The conditioner tokenizes the wrapper and the prompt separately.
	sequence := make([]int32, 0, kleinContextRows)
	for _, part := range []string{profile.Prompt.Prefix, prompt, profile.Prompt.Suffix} {
		partIDs, err := vocab.Encode(part, tokens.EncodeOptions{ParseSpecial: profile.Packed.ParseSpecial})
		if err != nil {
			return nil, nil, err
		}
		if len(sequence)+len(partIDs) > kleinContextRows {
			return nil, nil, fmt.Errorf("latent image: Klein prompt with template exceeds %d tokens", kleinContextRows)
		}
		for _, id := range partIDs {
			sequence = append(sequence, int32(id))
		}
	}
	bias := make([]float32, kleinContextRows)
	for len(sequence) < kleinContextRows {
		bias[len(sequence)] = padKeyBias
		sequence = append(sequence, int32(kleinPromptPad))
	}
	return sequence, bias, nil
}

func kleinEncoderGraph(spec model.Spec, weights model.Weights, embed reference.Value, bias []float32, blocks []int) (*modelEncoderProgram, error) {
	e := TextEncoderSpec{
		HiddenLayers: int(spec.BlockCount), SelectLayers: blocks,
		Heads: int(spec.HeadCount), KVHeads: int(spec.HeadCountKV),
		HeadDim: int(spec.KeyLength), RopeTheta: float64(spec.RopeFrequencyBase),
	}
	slots, err := captureSlots(e)
	if err != nil {
		return nil, err
	}
	b := tensor.NewBuilder()
	p := &modelEncoderProgram{}
	p.input = b.Input("encoder_embed", dtype.F32, embed.Shape)
	keyBias := b.Input("encoder_key_bias", dtype.F32, tensor.MustShape(kleinContextRows))
	p.feeds = map[*tensor.Tensor]reference.Value{p.input: embed, keyBias: {Shape: keyBias.Shape, Data: bias}}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.Q8_0}
	input := func(_ model.LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
		node := bind.Input(info.Name, info.Extents()...)
		if err := b.Err(); err != nil {
			return nil, err
		}
		if node.Type != info.Type {
			return nil, fmt.Errorf("latent image: Klein text encoder %s requires %s, got %s", info.Name, node.Type, info.Type)
		}
		return node, nil
	}
	// Every query has its own rotary position, even when its key is masked.
	positions := attendedPositions(kleinContextRows, nil)
	hidden := p.input
	for l := range e.SelectLayers[len(e.SelectLayers)-1] {
		var w model.LayerGraphWeights
		if err := model.BindLayerGraphInventory(&weights.Layers[l], &w, input); err != nil {
			return nil, err
		}
		hidden = encoderResidual(b, &w, e, spec.RMSNormEpsilon, kleinContextRows, positions, keyBias, hidden)
		if slot, selected := slots[l+1]; selected {
			if slot == 0 {
				p.output = hidden
			} else {
				p.output = b.Concat(p.output, hidden, 0)
			}
		}
		if err := b.Err(); err != nil {
			return nil, err
		}
	}
	return p, nil
}
