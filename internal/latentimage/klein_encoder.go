package latentimage

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	tokens "overgo/internal/tokenizer"
)

// One admitted fileset, exclusively leased by a single flow. Retain the
// tokenizer and GGUF for embedding rows, never a prompt's graph feeds.
type qwen3Encoder struct {
	file    *gguf.File
	vocab   *tokens.Vocab
	program *graphruntime.ResidentProgram
}

func (e *qwen3Encoder) close() error {
	err := e.file.Close()
	*e = qwen3Encoder{}
	return err
}

type qwen3Conditioning struct {
	encoder      *qwen3Encoder
	decoder      *residentSpatialDecoder
	session      *graphruntime.ResidentSession
	parts        []weightedSpan
	width        int
	blocks       []int
	parseSpecial bool
	rows, padID  int
	ropeBase     float32
}

func (c qwen3Conditioning) encode(ctx context.Context, ggufPath string) (tokens []int32, text []float32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if c.encoder == nil {
		c.encoder = &qwen3Encoder{}
		defer func() { err = errors.Join(err, c.encoder.close()) }()
	}
	if c.encoder.file == nil {
		c.encoder.file, err = gguf.Open(ggufPath)
		if err != nil {
			return nil, nil, err
		}
	}
	file := c.encoder.file
	spec, err := model.ReadSpec(file)
	if err != nil {
		return nil, nil, err
	}
	if spec.Architecture != "qwen3" || spec.EmbeddingLength != uint32(c.width) {
		return nil, nil, fmt.Errorf("latent image: expected a Qwen3 text encoder of width %d, got %s width %d", c.width, spec.Architecture, spec.EmbeddingLength)
	}
	weights, err := model.ReadWeights(file, spec)
	if err != nil {
		return nil, nil, err
	}
	if weights.TokenEmbedding.Type != dtype.Q8_0 {
		return nil, nil, fmt.Errorf("latent image: Qwen3 requires Q8_0 token embeddings, got %s", weights.TokenEmbedding.Type)
	}
	tokens, bias, scales, err := c.tokenize(file, int(spec.ContextLength))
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
	if c.ropeBase != 0 {
		spec.RopeFrequencyBase = c.ropeBase
	}
	p, err := qwen3EncoderGraph(spec, weights, embed, bias, c.blocks)
	if err != nil {
		return nil, nil, err
	}
	return c.run(ctx, ggufPath, tokens, scales, p, func(buf *weightBuffer, node *tensor.Tensor) ([]byte, error) {
		info, ok := file.Tensor(node.Name)
		if !ok {
			return nil, fmt.Errorf("missing %s", node.Name)
		}
		data := buf.reserve(info.Size)
		return data, file.ReadTensorData(info, data)
	})
}

func (c qwen3Conditioning) run(ctx context.Context, path string, ids []int32, scales []float32, p *modelEncoderProgram, read func(*weightBuffer, *tensor.Tensor) ([]byte, error)) (tokens []int32, text []float32, err error) {
	session := c.session
	var scratch uint64
	// Only a completed draw tells us how much room to leave for the
	// transformer and decoder. Use their allocation ledger for the encoder
	// too, including when a Z-Image caption changes length.
	if c.decoder != nil {
		session = c.decoder.session
		if err = session.ReleaseStageMemory(ctx); err != nil {
			return nil, nil, err
		}
		if c.encoder.program == nil {
			stats, err := session.Stats()
			if err != nil {
				return nil, nil, err
			}
			scratch = stats.Device.PeakBytes - stats.Device.CurrentBytes
		}
	}
	if session == nil {
		session, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return nil, nil, err
		}
		defer func() { err = errors.Join(err, session.Close(ctx)) }()
	}
	program, err := session.Compile(ctx, "Qwen3 text encoder", nil, p.output)
	if err != nil {
		return nil, nil, err
	}
	if c.session != nil || c.decoder != nil {
		defer func() {
			if program != nil {
				err = errors.Join(err, session.Release(ctx, program))
			}
			err = errors.Join(err, session.ReleaseStageMemory(ctx))
		}()
	}
	var buf weightBuffer
	for _, node := range p.weights {
		err = session.Bind(ctx, program, path, node.Name, node, func() ([]byte, error) {
			return read(&buf, node)
		})
		if err != nil {
			return nil, nil, fmt.Errorf("latent image: Qwen3 text encoder %s: %w", node.Name, err)
		}
	}
	result, err := session.Execute(ctx, program, p.feeds)
	if err != nil {
		return nil, nil, err
	}
	text = result[p.output].Data
	if scales != nil {
		if err := weightQwen3Rows(text, scales, c.width*len(c.blocks)); err != nil {
			return nil, nil, err
		}
	}
	if !checked.AllFinite32(text) {
		return nil, nil, errors.New("latent image: nonfinite Qwen3 conditioning")
	}
	// Bind reuses allocations by source, name, type and shape. Keep the
	// first warm binding alive and drop each later graph after executing.
	if c.decoder != nil && c.encoder.program == nil {
		err = session.Do(ctx, func(state *device.State) error {
			free, _, err := state.Driver.MemInfo()
			if err == nil && free >= scratch {
				c.encoder.program = program
				program = nil
			}
			return err
		})
	}
	return ids, text, err
}

func qwen3EncoderGraph(spec model.Spec, weights model.Weights, embed reference.Value, bias []float32, blocks []int) (*modelEncoderProgram, error) {
	e := TextEncoderSpec{
		HiddenLayers: int(spec.BlockCount), SelectLayers: blocks,
		Heads: int(spec.HeadCount), KVHeads: int(spec.HeadCountKV),
		HeadDim: int(spec.KeyLength), RopeTheta: float64(spec.RopeFrequencyBase),
	}
	return qwen3Graph(e, spec.RMSNormEpsilon, embed, bias, tensor.MulMatComputeMMQ, func(bind tensor.WeightInputs, layer int) (model.LayerGraphWeights, error) {
		bind.MatrixType = dtype.Q8_0
		input := func(_ model.LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
			node := bind.Input(info.Name, info.Extents()...)
			if err := bind.Builder.Err(); err != nil {
				return nil, err
			}
			if node.Type != info.Type {
				return nil, fmt.Errorf("latent image: Qwen3 text encoder %s requires %s, got %s", info.Name, node.Type, info.Type)
			}
			return node, nil
		}
		var w model.LayerGraphWeights
		err := model.BindLayerGraphInventory(&weights.Layers[layer], &w, input)
		return w, err
	})
}

func qwen3Graph(e TextEncoderSpec, eps float32, embed reference.Value, bias []float32, compute tensor.MulMatCompute, layer func(tensor.WeightInputs, int) (model.LayerGraphWeights, error)) (*modelEncoderProgram, error) {
	slots, err := captureSlots(e)
	if err != nil {
		return nil, err
	}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(compute)
	p := &modelEncoderProgram{}
	p.input = b.Input("encoder_embed", dtype.F32, embed.Shape)
	rows := int(embed.Shape.RowCount())
	var keyBias *tensor.Tensor
	p.feeds = map[*tensor.Tensor]reference.Value{p.input: embed}
	if bias != nil {
		keyBias = b.Input("encoder_key_bias", dtype.F32, tensor.MustShape(uint64(rows)))
		p.feeds[keyBias] = reference.Value{Shape: keyBias.Shape, Data: bias}
	}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights}
	// Every query has its own rotary position, even when its key is masked.
	positions := attendedPositions(rows, nil)
	hidden := p.input
	for l := range e.SelectLayers[len(e.SelectLayers)-1] {
		w, err := layer(bind, l)
		if err != nil {
			return nil, err
		}
		hidden = encoderResidual(b, &w, e, eps, rows, positions, keyBias, hidden)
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

// tokenize runs BPE separately for the wrapper and each prompt span.
func (c *qwen3Conditioning) tokenize(file *gguf.File, limit int) (ids []int32, bias, scales []float32, err error) {
	if c.encoder == nil {
		c.encoder = &qwen3Encoder{file: file}
	}

	if c.encoder.vocab == nil {
		c.encoder.vocab, err = tokens.Load(file)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	vocab := c.encoder.vocab
	if c.rows > 0 {
		if pad, ok := vocab.ID("<|endoftext|>"); !ok || int(pad) != c.padID {
			return nil, nil, nil, fmt.Errorf("latent image: expected <|endoftext|> at %d", c.padID)
		}
		limit = min(c.rows, limit)
	}
	for _, part := range c.parts {
		if !checked.Finite32(part.weight) {
			return nil, nil, nil, errors.New("latent image: nonfinite Qwen3 prompt weight")
		}
		partIDs, err := vocab.Encode(part.text, tokens.EncodeOptions{ParseSpecial: c.parseSpecial})
		if err != nil {
			return nil, nil, nil, err
		}
		if len(ids)+len(partIDs) > limit {
			return nil, nil, nil, fmt.Errorf("latent image: Qwen3 prompt with template exceeds %d tokens", limit)
		}
		if scales == nil && part.weight != unweighted {
			scales = make([]float32, len(ids))
			for i := range scales {
				scales[i] = unweighted
			}
		}
		for _, id := range partIDs {
			ids = append(ids, int32(id))
			if scales != nil {
				scales = append(scales, part.weight)
			}
		}
	}
	if c.rows > 0 {
		bias = make([]float32, c.rows)
		for len(ids) < c.rows {
			bias[len(ids)] = padKeyBias
			ids = append(ids, int32(c.padID))
			if scales != nil {
				scales = append(scales, unweighted)
			}
		}
	}
	return ids, bias, scales, nil
}
