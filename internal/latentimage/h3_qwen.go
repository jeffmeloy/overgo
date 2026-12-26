package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

const (
	h3QwenWidth  = 5120
	h3QwenLayers = 50
)

// H3Ref2VASounds is how many standalone audio references a Ref2VA prompt labels, as BookStudio's graph wires them.
const H3Ref2VASounds = 3

// H3QwenVideo holds a reference sampled at 2 fps on its own canvas.
// Audio requests a soundtrack label immediately before the video.
type H3QwenVideo struct {
	Frames []image.Image
	Audio  bool
}

// H3Ref2VACondition encodes pictures followed by timestamped
// videos and standalone audio labels. The labels count excludes soundtracks.
func H3Ref2VACondition(ctx context.Context, files PackedFiles, r Request, pictures []image.Image, videos []H3QwenVideo, labels int) ([]int32, []float32, []int32, error) {
	vision, err := h3MatchPictures(r, pictures)
	if err != nil {
		return nil, nil, nil, err
	}
	return h3Condition(ctx, files.TextEncoder, files.Tokenizer, r.Prompt, vision, h3Presentation{ref2va: true, videos: videos, audio: labels})
}

// H3Ref2VAPictures encodes each reference picture at its matched size with the H3 video VAE at path, the latent the
// transformer pins: ComfyUI's vae.encode of a still, which tiles as the image VAE does and keeps the normalized
// posterior mean with nothing drawn.
func H3Ref2VAPictures(ctx context.Context, path string, r Request, pictures []image.Image) ([]H3AVReference, error) {
	matched, err := h3MatchPictures(r, pictures)
	if err != nil {
		return nil, err
	}
	latents := make([]H3AVReference, len(matched))
	for i, pic := range matched {
		moments, err := (H3VAEOptions{Tiled: true}).moments(ctx, path, []image.Image{pic}, nil)
		if err != nil {
			return nil, err
		}
		size := pic.Bounds().Size()
		w, h := size.X/h3VAEStride, size.Y/h3VAEStride
		mean := moments[0][:len(moments[0])/2]
		if err := media.NormalizePlanarChannelsInto(mean, mean, h3VAEMean[:], h3VAEStd[:], h3VAEChannels, w*h); err != nil {
			return nil, err
		}
		latents[i] = H3AVReference{Latent: mean, Width: w, Height: h}
	}
	return latents, nil
}

// h3MatchPictures resizes each Ref2VA reference to the canvas's area at its own aspect, never upward, which both the
// vision tower and the video VAE read.
func h3MatchPictures(r Request, pictures []image.Image) ([]image.Image, error) {
	if r.Width <= 0 || r.Height <= 0 || r.Width > 4096 || r.Height > 4096 || r.Width%32 != 0 || r.Height%32 != 0 || len(pictures) > 9 {
		return nil, errors.New("H3 Ref2VA: invalid canvas or reference count")
	}
	matched := make([]image.Image, len(pictures))
	for i, pic := range pictures {
		if pic == nil || pic.Bounds().Empty() {
			return nil, errors.New("H3 Ref2VA: empty reference")
		}
		w, h := h3MatchSize(pic.Bounds().Size(), r.Width, r.Height)
		resized, err := media.ResizeLikeComfyUI(pic, w, h)
		if err != nil {
			return nil, err
		}
		matched[i] = resized
	}
	return matched, nil
}

func h3MatchSize(size image.Point, width, height int) (int, int) {
	scale := min(1.0, math.Sqrt(float64(width*height)/(float64(size.X)*float64(size.Y))))
	side := func(n int) int { return max(1, int(math.RoundToEven(float64(n)*scale/32))) * 32 }
	return side(size.X), side(size.Y)
}

type h3QwenInput struct {
	text     string
	pictures []image.Image
	*H3QwenPrompt
	hidden []float32
	deep   [3][]float32
	rows   *executor.RetainedOutputs
	output *tensor.Tensor
}

func h3Condition(ctx context.Context, path, tokenizerPath, prompt string, pictures []image.Image, format h3Presentation) ([]int32, []float32, []int32, error) {
	q := h3QwenInput{text: prompt, pictures: pictures}
	if err := h3Conditions(ctx, path, tokenizerPath, format, &q); err != nil {
		return nil, nil, nil, err
	}
	return q.IDs, q.hidden, q.Tags, nil
}

// Keep separate causal sequences and positions. Bind each decoder layer
// once across the portrait and motion prompts, releasing it before the next.
func h3Conditions(ctx context.Context, path, tokenizerPath string, format h3Presentation, inputs ...*h3QwenInput) (err error) {
	if err := ctx.Err(); err != nil {
		return err
	}
	// ComfyUI's minimax tokenizer adds these after the Qwen2.5 vocabulary.
	vocab, err := h3QwenVocab(tokenizerPath, []string{"<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>"})
	if err != nil {
		return err
	}
	for _, q := range inputs {
		q.H3QwenPrompt, err = h3QwenTokens(vocab, q.text, q.pictures, format)
		if err != nil {
			return err
		}
		if format.realita {
			limit := realitaMediaOrigin - realitaPromptOrigin
			if len(q.pictures) != 0 {
				limit = realitaPromptOrigin - len(q.pictures)
			}
			if len(q.IDs) > limit {
				return errors.New("realita: prompt overlaps the next position range")
			}
		}
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, session.Close()) }()
	stream := h3QwenStream{session: session, source: source, path: path}
	for _, q := range inputs {
		q.hidden, err = q.Embedding(source, "model.embed_tokens.weight", h3QwenWidth, func(row []float32, buf []byte, scale float32) {
			for j, v := range buf {
				row[j] = dtype.RoundBF16(float32(int8(v)) * scale)
			}
		})
		if err != nil {
			return err
		}
		if err := stream.vision(ctx, q.images, q.hidden, &q.deep, h3ImageVision); err != nil {
			return err
		}
		defer func() { err = errors.Join(err, q.rows.Release()) }()
	}
	layers := countBlocks(source, "model.layers.")
	if layers != h3QwenLayers {
		return fmt.Errorf("H3: expected %d Qwen layers, found %d", h3QwenLayers, layers)
	}
	for index := range layers {
		if err := stream.languageLayer(ctx, index, inputs); err != nil {
			return err
		}
	}
	for _, q := range inputs {
		result, err := q.rows.CopyToHost(ctx, q.output)
		if err != nil {
			return err
		}
		if !checked.AllFinite32(result.Data) {
			return errors.New("H3: nonfinite Qwen3-VL conditioning")
		}
		q.hidden = result.Data
	}
	return nil
}

// Embedding reads only the non-patch rows, decoding each with the checkpoint's row transform.
func (p *H3QwenPrompt) Embedding(source *safetensors.Source, name string, width int, decode func([]float32, []byte, float32)) ([]float32, error) {
	table := source.Tensors[name]
	scale := source.Tensors[name+"_scale"]
	if table.DType != "I8" || !slices.Equal(table.Shape, []uint64{151936, uint64(width)}) || scale.DType != "F32" || !slices.Equal(scale.Shape, []uint64{151936, 1}) {
		return nil, errors.New("H3: expected per-row int8 Qwen3-VL embeddings")
	}
	scales, err := safetensors.ReadF32(scale)
	if err != nil {
		return nil, err
	}
	data := make([]float32, width*len(p.IDs))
	buf := make([]byte, width)
	for i, id := range p.IDs {
		if p.Tags[i] == 0 && id == h3ImagePad {
			continue
		}
		if id < 0 || int(id) >= len(scales) || !checked.PositiveFinite32(scales[id]) {
			return nil, fmt.Errorf("H3: invalid embedding row %d", id)
		}
		if _, err := table.ReadAt(buf, int64(id)*int64(width)); err != nil {
			return nil, err
		}
		decode(data[i*width:][:width], buf, scales[id])
	}
	return data, nil
}

// h3QwenStream shares one upload buffer across the vision tower and all decoder layers. adapters is the LoRA each of
// the tower's projections adds (h3VisionSpec.graph), by its weight's name, and factors each adapter factor's BF16 bytes
// by its name; none for a bare tower.
type h3QwenStream struct {
	session  *graphruntime.ResidentSession
	source   *safetensors.Source
	path     string
	buf      weightBuffer
	adapters map[string]encoderAdapter
	factors  map[string][]byte
}

func h3QwenWeightShape(node *tensor.Tensor, stored safetensors.Tensor) error {
	want := node.Shape.Slice()
	slices.Reverse(want)
	storage := "BF16"
	if node.Type == dtype.BF16 && stored.DType == "U8" {
		storage = "U8"
		want[1] /= 2
	} else if node.Name == "visual.patch_embed.proj.weight" || node.Name == "model.visual.patch_embed.proj.weight" {
		want = []uint64{want[0], 3, 2, 16, 16}
	}
	if stored.DType != storage || !slices.Equal(want, stored.Shape) {
		return fmt.Errorf("H3: expected %s %s %v, got %s %v", node.Name, storage, want, stored.DType, stored.Shape)
	}
	return nil
}

func (s *h3QwenStream) bind(ctx context.Context, weights tensor.WeightBindings, dynamic []*tensor.Tensor, outputs ...*tensor.Tensor) (_ *graphruntime.ResidentProgram, err error) {
	program, err := s.session.Compile(ctx, "H3 Qwen3-VL", dynamic, outputs...)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.session.Release(program))
		}
	}()
	reader := zImageTextWeights{s.source}
	for _, node := range weights {
		factor, held := s.factors[node.Name]
		if !held {
			if err := h3QwenWeightShape(node, s.source.Tensors[node.Name]); err != nil {
				return nil, err
			}
		}
		if err := s.session.Bind(ctx, program, s.path, node.Name, node, func() ([]byte, error) {
			if held {
				return factor, nil
			}
			return reader.read(&s.buf, node)
		}); err != nil {
			return nil, fmt.Errorf("H3: %s: %w", node.Name, err)
		}
	}
	return program, nil
}

func (p *H3QwenPrompt) layer(index int, deep []float32) (*modelEncoderProgram, error) {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeExact)
	seq := uint64(len(p.IDs))
	graph := &modelEncoderProgram{feeds: map[*tensor.Tensor]reference.Value{}}
	graph.input = b.Input("hidden", dtype.F32, tensor.MustShape(h3QwenWidth, seq))
	w := tensor.WeightInputs{Builder: b, Bindings: &graph.weights, MatrixType: dtype.BF16}
	prefix := fmt.Sprintf("model.layers.%d.", index)
	graph.output = p.Block(w, prefix, graph.input, 64, 25600)
	if deep != nil {
		extra := b.Input("deepstack", dtype.F32, graph.input.Shape)
		graph.feeds[extra] = reference.Value{Shape: extra.Shape, Data: deep}
		graph.output = b.Add(graph.output, extra)
	}
	return graph, b.Err()
}

// Block builds one causal Qwen3-VL decoder block with the prompt's interleaved rotary positions.
func (p *H3QwenPrompt) Block(w tensor.WeightInputs, prefix string, input *tensor.Tensor, heads, ff uint64) *tensor.Tensor {
	const head, kv = 128, 8
	b := w.Builder
	width, seq := input.Shape.Dims[0], input.Shape.Dims[1]
	norm := func(x *tensor.Tensor, key string, width uint64) *tensor.Tensor {
		return b.Multiply(b.RMSNormNative(x, 1e-6), w.Input(prefix+key+".weight", width))
	}
	linear := func(x *tensor.Tensor, key string, in, out uint64) *tensor.Tensor {
		// AWQ smoothing is an input-channel scale on the two output projections.
		if w.MatrixType != dtype.I8ConvRot && (key == "self_attn.o_proj" || key == "mlp.down_proj") {
			x = b.Multiply(x, w.Input(prefix+key+".pre_quant_scale", in))
		}
		return b.MulMat(w.Input(prefix+key+".weight", in, out), x)
	}
	x := norm(input, "input_layernorm", width)
	qkv := func(key string, n uint64) *tensor.Tensor {
		y := linear(x, "self_attn."+key+"_proj", width, n*head)
		y = b.Reshape(y, head, n, seq)
		if key == "v" {
			return y
		}
		y = norm(y, "self_attn."+key+"_norm", head)
		return b.RoPEWithOptions(y, tensor.RoPEOptions{
			Layout: tensor.RoPELayoutNeoX, MultiPositions: &p.Positions,
			Sections: [4]int32{24, 20, 20}, InterleavedSections: true,
			RotaryDimensions: head, FrequencyBase: 5000000, FrequencyScale: 1,
		})
	}
	attention := b.AttentionWithOptions(qkv("q", heads), qkv("k", kv), qkv("v", kv), tensor.AttentionOptions{Scale: 1 / float32(math.Sqrt(head)), Causal: true})
	residual := b.Add(input, linear(b.Reshape(attention, heads*head, seq), "self_attn.o_proj", heads*head, width))
	x = norm(residual, "post_attention_layernorm", width)
	gate := linear(x, "mlp.gate_proj", width, ff)
	up := linear(x, "mlp.up_proj", width, ff)
	return b.Add(residual, linear(b.Multiply(b.SiLUNative(gate), up), "mlp.down_proj", ff, width))
}

// languageLayer retains only the residual rows between layers. Layer 50 has no final norm.
func (s *h3QwenStream) languageLayer(ctx context.Context, index int, inputs []*h3QwenInput) (err error) {
	programs := make([]*graphruntime.ResidentProgram, 0, len(inputs))
	defer func() { err = errors.Join(err, s.session.Release(programs...)) }()
	for _, q := range inputs {
		var extra []float32
		if index < len(q.deep) {
			extra = q.deep[index]
		}
		g, err := q.layer(index, extra)
		if err != nil {
			return err
		}
		var dynamic []*tensor.Tensor
		var pointers []driver.DevicePtr
		if q.rows == nil {
			g.feeds[g.input] = reference.Value{Shape: g.input.Shape, Data: q.hidden}
		} else {
			previous, ok := q.rows.Value(q.output)
			if !ok {
				return errors.New("H3: Qwen3-VL layer lost its residual")
			}
			dynamic, pointers = []*tensor.Tensor{g.input}, []driver.DevicePtr{previous.Pointer}
		}
		program, err := s.bind(ctx, g.weights, dynamic, g.output)
		if err != nil {
			return err
		}
		programs = append(programs, program)
		next, runErr := s.session.Retain(ctx, program, g.feeds, pointers)
		err = errors.Join(runErr, q.rows.Release())
		q.rows, q.output = next, g.output
		if err != nil {
			return err
		}
	}
	return nil
}
