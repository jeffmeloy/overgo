package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"io"
	"slices"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/comfyquant"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/devicebudget"
	"overgo/internal/graphruntime"
	"overgo/internal/latentimage"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

const (
	fl2vaLanguage  = "model.language_model."
	fl2vaHidden    = 2560
	fl2vaConnected = 5120
)

// The first four taps are residuals after one-based layers 13, 19, 25,
// and 31. The fifth is the final RMS-normalized state (out_layer 37 in
// stable-diffusion.cpp 532d2c15, conditioner.hpp and model/te/llm.hpp).
var fl2vaTapEnds = [...]int{13, 19, 25, 31, 36}

// FL2VAText encodes the prompt and optional keyframes in first-to-last order.
// Each expanded token has 5120 consecutive features and a tag of 1 for text
// or 0 for a patch or its vision delimiters.
func FL2VAText(ctx context.Context, encoderPath, tokenizerDir, prompt string, pictures []image.Image) (ids []int32, hidden []float32, tags []int32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, nil, err
	}
	if len(pictures) > 2 || (len(pictures) == 0 && prompt == "") {
		return nil, nil, nil, errors.New("FL2VA: expected a prompt or one or two keyframes")
	}
	p, err := latentimage.H3KeyframeTokens(tokenizerDir, prompt, pictures)
	if err != nil {
		return nil, nil, nil, err
	}
	return encodeFL2VAText(ctx, encoderPath, p, pictures, nil)
}

func encodeFL2VAText(ctx context.Context, encoderPath string, p *latentimage.H3QwenPrompt, pictures []image.Image, weights *FL2VAWeights) (ids []int32, hidden []float32, tags []int32, err error) {
	source, err := safetensors.OpenFile(encoderPath)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	embedding, err := fl2vaEmbedding(source, p)
	if err != nil {
		return nil, nil, nil, err
	}
	var session *graphruntime.ResidentSession
	if weights != nil {
		session, weights.text = weights.text, nil
	}
	if session == nil {
		session, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	defer func() {
		if session != nil {
			err = errors.Join(err, session.Close(ctx))
		}
	}()
	budget, err := devicebudget.Declared()
	if err != nil {
		return nil, nil, nil, err
	}
	deep, err := p.KeyframeVision(ctx, session, source, encoderPath, pictures, embedding)
	if err != nil {
		return nil, nil, nil, err
	}
	stream := fl2vaTextStream{session: session, source: source, path: encoderPath, keep: weights != nil && budget == 0}
	// Reuse the upload buffer across the exclusive component lease. Each
	// payload fills its entire slice from the currently verified file.
	if weights != nil {
		stream.buf = weights.textScratch
		defer func() { weights.textScratch = stream.buf[:0] }()
	}
	hidden, err = stream.encode(ctx, p, embedding, deep)
	if err != nil {
		return nil, nil, nil, err
	}
	if len(hidden) != len(p.IDs)*fl2vaConnected || !checked.AllFinite32(hidden) {
		return nil, nil, nil, errors.New("FL2VA: invalid text connector result")
	}
	if stream.keep {
		if err = session.ReleaseStageMemory(ctx); err != nil {
			return nil, nil, nil, err
		}
		weights.text, session = session, nil
	}
	return p.IDs, hidden, p.Tags, nil
}

func fl2vaEmbedding(source *safetensors.Source, p *latentimage.H3QwenPrompt) ([]float32, error) {
	const name = fl2vaLanguage + "embed_tokens.weight"
	w, ok, err := comfyquant.Find(source, name)
	if err != nil {
		return nil, err
	}
	if !ok || w.Group() != comfyquant.Group {
		return nil, errors.New("FL2VA: expected 2560-wide ConvRot token embeddings")
	}
	return p.Embedding(source, name, fl2vaHidden, fl2vaEmbeddingRow)
}

// ggml_ext_get_rows_i8 applies the row scale before the regular Hadamard
// transform and keeps F32 through all four stages and the first residual.
func fl2vaEmbeddingRow(row []float32, raw []byte, scale float32) {
	scale /= 16 // sqrt(256)
	for i, v := range raw {
		row[i] = float32(int8(v)) * scale
	}
	for stride := 1; stride < comfyquant.Group; stride *= 4 {
		for base := 0; base < len(row); base += 4 * stride {
			for j := base; j < base+stride; j++ {
				a, b, c, d := row[j], row[j+stride], row[j+2*stride], row[j+3*stride]
				row[j], row[j+stride], row[j+2*stride], row[j+3*stride] = a+b+c-d, a+b-c+d, a-b+c+d, -a+b+c+d
			}
		}
	}
}

type fl2vaTextGraph struct {
	weights tensor.WeightBindings
	dynamic []*tensor.Tensor
	feeds   map[*tensor.Tensor]reference.Value
	output  *tensor.Tensor
}

func fl2vaTextTap(p *latentimage.H3QwenPrompt, first, end int, embedding []float32, deep [3][]float32) (*fl2vaTextGraph, error) {
	b := tensor.NewBuilder()
	g := &fl2vaTextGraph{feeds: map[*tensor.Tensor]reference.Value{}}
	w := tensor.WeightInputs{Builder: b, Bindings: &g.weights, MatrixType: dtype.I8ConvRot}
	shape := tensor.MustShape(fl2vaHidden, uint64(len(p.IDs)))
	x := b.Input("hidden", dtype.F32, shape)
	if first == 0 {
		g.feeds[x] = reference.Value{Shape: shape, Data: embedding}
	} else {
		g.dynamic = []*tensor.Tensor{x}
	}
	for i := first; i < end; i++ {
		x = p.Block(w, fmt.Sprintf("%slayers.%d.", fl2vaLanguage, i), x, 32, 9728)
		if i < len(deep) && deep[i] != nil {
			extra := b.Input(fmt.Sprintf("deepstack.%d", i), dtype.F32, shape)
			g.feeds[extra] = reference.Value{Shape: shape, Data: deep[i]}
			x = b.Add(x, extra)
		}
		if err := b.Err(); err != nil {
			return nil, err
		}
	}
	if end == 36 {
		x = b.Multiply(b.RMSNormNative(x, 1e-6), w.Input(fl2vaLanguage+"norm.weight", fl2vaHidden))
	}
	g.output = x
	return g, b.Err()
}

// PH3ImageTextConnector in model/te/ph3_image_connector.hpp standardizes
// the concatenated taps per token. The sink replaces row zero, even when
// there is only one token.
func fl2vaConnector(rows, width, out uint64) (*fl2vaTextGraph, error) {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeExact)
	g := &fl2vaTextGraph{}
	w := tensor.WeightInputs{Builder: b, Bindings: &g.weights, MatrixType: dtype.F32}
	sink := b.Reshape(w.Input("text_connector.sink_embedding", out), out, 1)
	g.output = sink
	if rows == 1 {
		return g, b.Err()
	}
	var x *tensor.Tensor
	for i := range fl2vaTapEnds {
		tap := b.Input(fmt.Sprintf("tap.%d", i), dtype.F32, tensor.MustShape(width, rows))
		g.dynamic = append(g.dynamic, tap)
		part := b.FlatSlice(tap, width, width, rows-1)
		if i == 0 {
			x = part
		} else {
			x = b.Concat(x, part, 0)
		}
	}
	in := width * uint64(len(fl2vaTapEnds))
	x = b.Add(x, b.Scale(w.Input("text_connector.input_mean", in), -1))
	x = b.Divide(x, w.Input("text_connector.input_std", in))
	x = b.MulMat(w.Input("text_connector.proj.weight", in, out), x)
	x = b.Multiply(x, w.Input("text_connector.output_std", out))
	x = b.Add(x, w.Input("text_connector.output_mean", out))
	g.output = b.Concat(sink, x, 1)
	return g, b.Err()
}

type fl2vaTextStream struct {
	session *graphruntime.ResidentSession
	source  *safetensors.Source
	path    string
	buf     []byte
	keep    bool
}

func (s *fl2vaTextStream) payload(node *tensor.Tensor) ([]byte, error) {
	stored := s.source.Tensors[node.Name]
	shape := node.Shape.Slice()
	slices.Reverse(shape)
	if !slices.Equal(stored.Shape, shape) {
		return nil, fmt.Errorf("got shape %v, expected %v", stored.Shape, shape)
	}
	size, err := node.Shape.Bytes(node.Type)
	if err != nil {
		return nil, err
	}
	s.buf = slices.Grow(s.buf[:0], int(size))[:size]
	if node.Type == dtype.I8ConvRot {
		w, ok, err := comfyquant.Find(s.source, node.Name)
		if err != nil {
			return nil, err
		}
		if !ok || w.Group() != comfyquant.Group {
			return nil, errors.New("expected ConvRot over 256 columns")
		}
		return s.buf, w.ReadStored(s.buf)
	}
	want := "BF16"
	if strings.HasPrefix(node.Name, "text_connector.") {
		want = "F32"
	}
	if stored.DType != want {
		return nil, fmt.Errorf("expected %s, got %s", want, stored.DType)
	}
	if stored.DType == "F32" {
		return s.buf, stored.ReadPayload(s.buf, 0)
	}
	reader, err := safetensors.F32Reader(stored)
	if err != nil {
		return nil, err
	}
	_, err = io.ReadFull(reader, s.buf)
	return s.buf, err
}

func (s *fl2vaTextStream) bind(ctx context.Context, g *fl2vaTextGraph, keep bool) (*graphruntime.ResidentProgram, error) {
	program, err := s.session.Compile(ctx, "FL2VA text", g.dynamic, g.output)
	if err != nil {
		return nil, err
	}
	for _, node := range g.weights {
		payload := func() ([]byte, error) { return s.payload(node) }
		if s.keep && keep {
			_, err = s.session.Keep(ctx, s.path, node.Name, node, payload)
		}
		if err == nil {
			err = s.session.Bind(ctx, program, s.path, node.Name, node, payload)
		}
		if err != nil {
			return nil, errors.Join(fmt.Errorf("FL2VA text %s: %w", node.Name, err), s.session.Release(ctx, program))
		}
	}
	return program, nil
}

// Keep only the first (largest) group on an uncapped
// lease. Release intermediate weights between taps and all prompt outputs
// after the connector, even when the next draw has the same shape.
func (s *fl2vaTextStream) encode(ctx context.Context, p *latentimage.H3QwenPrompt, embedding []float32, deep [3][]float32) (_ []float32, err error) {
	connector, err := fl2vaConnector(uint64(len(p.IDs)), fl2vaHidden, fl2vaConnected)
	if err != nil {
		return nil, err
	}
	var retained []*executor.RetainedOutputs
	defer func() {
		for _, rows := range retained {
			err = errors.Join(err, rows.Release(ctx))
		}
	}()
	var pointers []driver.DevicePtr
	first := 0
	for i := range connector.dynamic {
		end := fl2vaTapEnds[i]
		g, err := fl2vaTextTap(p, first, end, embedding, deep)
		if err != nil {
			return nil, err
		}
		program, err := s.bind(ctx, g, i == 0)
		if err != nil {
			return nil, err
		}
		rows, runErr := s.session.Retain(ctx, program, g.feeds, pointers[max(0, i-1):])
		retained = append(retained, rows)
		if err := errors.Join(runErr, s.session.Release(ctx, program)); err != nil {
			return nil, err
		}
		value, ok := rows.Value(g.output)
		if !ok {
			return nil, errors.New("FL2VA: lost Qwen3-VL residual")
		}
		pointers = append(pointers, value.Pointer)
		first = end
	}
	program, err := s.bind(ctx, connector, false)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, s.session.Release(ctx, program)) }()
	results, err := s.session.ExecuteDevice(ctx, program, nil, pointers)
	if err != nil {
		return nil, err
	}
	return results[connector.output].Data, nil
}
