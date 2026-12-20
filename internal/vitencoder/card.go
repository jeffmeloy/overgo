package vitencoder

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Card is an encoder whose blocks and final norm run on a CUDA device, every weight resident there in F32. The host
// decodes and prepares each picture and embeds its patches, as the encoder does, and the card gives the tokens Tokens
// gives.
type Card struct {
	cardDevice
	encoder  *Encoder
	compiled *executor.CompiledGraph
	inputs   *executor.DeviceInputs
	// embedded is the input rows the host feeds, tokens the rows after the final
	// norm, and penultimate the rows after the second-to-last block (index
	// len(layers)-2, before final norm) used by Wan 2.1 Fun's CLIP Vision branch.
	embedded, tokens, penultimate *tensor.Tensor
}

// cardDevice is a card's worker, the executor that runs its programs there and the allocations that hold its weights.
type cardDevice struct {
	worker      *device.Worker
	executor    *executor.Executor
	allocations device.AllocationSet
}

// openCardDevice opens the device of ordinal with an executor over it.
func openCardDevice(ordinal int) (cardDevice, error) {
	worker, err := device.New(ordinal)
	if err != nil {
		return cardDevice{}, err
	}
	opened := cardDevice{worker: worker, allocations: device.NewAllocationSet(worker)}
	if opened.executor, err = executor.NewWithWorker(worker); err != nil {
		return cardDevice{}, errors.Join(err, opened.Close())
	}
	return opened, nil
}

// upload puts each weight a compiled graph reads on the card, held by its allocations, and gives the graph's inputs.
func (d *cardDevice) upload(ctx context.Context, compiled *executor.CompiledGraph, weights cardWeights) (*executor.DeviceInputs, error) {
	inputs := compiled.NewDeviceInputs()
	for node, values := range weights {
		pointer, err := d.allocations.Upload(ctx, driver.Bytes(values))
		if err == nil {
			err = inputs.Set(node, pointer)
		}
		if err != nil {
			return nil, err
		}
	}
	return inputs, nil
}

// Close releases the card's weights, its executor and its worker.
func (d *cardDevice) Close() error {
	var closing error
	if d.executor != nil {
		closing = d.executor.Close()
	}
	return errors.Join(closing, d.allocations.Close(context.Background()), d.worker.Close())
}

// OpenCard puts the encoder's blocks and final norm on the device of ordinal.
func (e *Encoder) OpenCard(ctx context.Context, ordinal int) (*Card, error) {
	opened, err := openCardDevice(ordinal)
	if err != nil {
		return nil, err
	}
	card := &Card{cardDevice: opened, encoder: e}
	fail := func(cause error) (*Card, error) { return nil, errors.Join(cause, card.Close()) }
	g := e.geometry
	b, weights := tensor.NewBuilder(), cardWeights{}
	card.embedded = b.Input("embedded", dtype.F32, tensor.MustShape(uint64(g.Hidden), uint64(e.tokens)))
	penultimateLayer := len(e.layers) - 2
	stream := e.cardBlocks(b, weights, card.embedded, uint64(e.tokens), func(index int, s *tensor.Tensor) {
		if index == penultimateLayer {
			card.penultimate = s
		}
	})
	card.tokens = b.AffineLayerNorm(stream, weights.input(b, "final.weight", e.finalWeight, uint64(g.Hidden)),
		weights.input(b, "final.bias", e.finalBias, uint64(g.Hidden)), float32(g.Epsilon))
	if err := b.Err(); err != nil {
		return fail(fmt.Errorf("vitencoder card: %w", err))
	}
	outputs := []*tensor.Tensor{card.tokens}
	if card.penultimate != nil {
		outputs = append(outputs, card.penultimate)
	}
	if card.compiled, err = executor.Compile(outputs...); err != nil {
		return fail(fmt.Errorf("vitencoder card: %w", err))
	}
	if card.inputs, err = card.upload(ctx, card.compiled, weights); err != nil {
		return fail(err)
	}
	return card, nil
}

// cardWeights are a card graph's weight inputs and the values each is fed, as the checkpoint holds them: a matrix
// [out, in] row-major is the graph's [in, out].
type cardWeights map[*tensor.Tensor][]float32

// input is a weight input of the graph b builds, fed values.
func (w cardWeights) input(b *tensor.Builder, name string, values []float32, shape ...uint64) *tensor.Tensor {
	node := b.Input(name, dtype.F32, tensor.MustShape(shape...))
	w[node] = values
	return node
}

// cardBlocks builds the encoder's blocks over stream, count tokens of the hidden width, into b, their weights into
// weights, and gives the stream after the last; after, where given, is called with each block's index and the stream
// after it, as the host's blocks call theirs (DepthModel reads four of them).
func (e *Encoder) cardBlocks(b *tensor.Builder, weights cardWeights, stream *tensor.Tensor, count uint64, after func(index int, stream *tensor.Tensor)) *tensor.Tensor {
	g := e.geometry
	hidden, heads := uint64(g.Hidden), uint64(g.Heads)
	width, epsilon := hidden/heads, float32(g.Epsilon)
	weight := func(name string, values []float32, shape ...uint64) *tensor.Tensor {
		return weights.input(b, name, values, shape...)
	}
	linear := func(input *tensor.Tensor, name string, matrix, bias []float32, in, out uint64) *tensor.Tensor {
		return b.Add(b.MulMat(weight(name+".weight", matrix, in, out), input), weight(name+".bias", bias, out))
	}
	residual := func(stream, branch *tensor.Tensor, name string, scale []float32) *tensor.Tensor {
		if scale != nil {
			branch = b.Multiply(branch, weight(name, scale, hidden))
		}
		return b.Add(stream, branch)
	}
	for index, l := range e.layers {
		name := func(part string) string { return fmt.Sprintf("layer%d.%s", index, part) }
		normed := b.AffineLayerNorm(stream, weight(name("norm1.weight"), l.norm1Weight, hidden), weight(name("norm1.bias"), l.norm1Bias, hidden), epsilon)
		headed := func(part string, matrix, bias []float32) *tensor.Tensor {
			return b.Reshape(linear(normed, name(part), matrix, bias, hidden, hidden), width, heads, count)
		}
		attended := b.AttentionWithOptions(headed("query", l.query, l.queryBias), headed("key", l.key, l.keyBias), headed("value", l.value, l.valueBias),
			tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(float64(width)))})
		stream = residual(stream, linear(b.Reshape(attended, hidden, count), name("output"), l.output, l.outputBias, hidden, hidden), name("scale1"), l.scale1)
		normed = b.AffineLayerNorm(stream, weight(name("norm2.weight"), l.norm2Weight, hidden), weight(name("norm2.bias"), l.norm2Bias, hidden), epsilon)
		inner := uint64(l.intermediate)
		var activated *tensor.Tensor
		if l.up != nil {
			activated = b.GELUErf(linear(normed, name("up"), l.up, l.upBias, hidden, inner))
		} else {
			// The gated feed-forward's fused input holds the gate, then the value.
			fused := linear(normed, name("gate_up"), l.gateUp, l.gateUpBias, hidden, tensor.PairedExtent*inner)
			half := func(offset uint64) *tensor.Tensor {
				return b.Reshape(b.GroupSlice(fused, offset, inner, tensor.SingletonExtent, tensor.PairedExtent*inner), inner, count)
			}
			activated = b.SwiGLU(half(0), half(inner))
		}
		stream = residual(stream, linear(activated, name("down"), l.down, l.downBias, inner, hidden), name("scale2"), l.scale2)
		if after != nil {
			after(index, stream)
		}
	}
	return stream
}

// Tokens decodes one PNG or JPEG image and returns every token after the final norm, as the encoder's Tokens does.
func (c *Card) Tokens(ctx context.Context, image []byte) ([]float32, error) {
	out, err := c.runImage(ctx, image)
	if err != nil {
		return nil, err
	}
	return finite(out[c.tokens].Data)
}

// PenultimateTokens decodes one PNG or JPEG image and returns the hidden states
// after the second-to-last transformer block (layer len(layers)-2, before final
// norm), matching ComfyUI's CLIPVisionEncode penultimate_hidden_states.
func (c *Card) PenultimateTokens(ctx context.Context, image []byte) ([]float32, error) {
	if c.penultimate == nil {
		return nil, errors.New("vitencoder card: encoder has fewer than two layers")
	}
	out, err := c.runImage(ctx, image)
	if err != nil {
		return nil, err
	}
	return finite(out[c.penultimate].Data)
}

// ReadPenultimate is PenultimateTokens of one picture with the encoder on the device of ordinal for that read alone: a
// reader that keeps the rows has no use for the weights beside the work it reads them for.
func (e *Encoder) ReadPenultimate(ctx context.Context, ordinal int, image []byte) (_ []float32, err error) {
	card, err := e.OpenCard(ctx, ordinal)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, card.Close()) }()
	return card.PenultimateTokens(ctx, image)
}

func (c *Card) runImage(ctx context.Context, image []byte) (map[*tensor.Tensor]reference.Value, error) {
	pixels, err := c.encoder.imagePixels(image)
	if err != nil {
		return nil, err
	}
	embedded, err := c.encoder.squareEmbed(pixels)
	if err != nil {
		return nil, err
	}
	out, err := c.executor.ExecuteCompiled(ctx, c.compiled, map[*tensor.Tensor]reference.Value{c.embedded: {Shape: c.embedded.Shape, Data: embedded}}, c.inputs)
	if err != nil {
		return nil, fmt.Errorf("vitencoder card: %w", err)
	}
	return out, nil
}

// Embed is the picture's class token after the final norm, the pooled image embedding the encoder's Embed gives.
func (c *Card) Embed(ctx context.Context, image []byte) ([]float32, error) {
	tokens, err := c.Tokens(ctx, image)
	if err != nil {
		return nil, err
	}
	hidden := c.encoder.geometry.Hidden
	return tokens[:hidden:hidden], nil
}

// Shape is the encoder's: the side of its square input, the side of its patch grid and the width of each token.
func (c *Card) Shape() (input, grid, hidden int) { return c.encoder.Shape() }
