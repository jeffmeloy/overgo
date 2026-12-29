package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// The admitted v1.5 Turbo checkpoint uses 16 query heads, 8 KV heads,
// 128 channels per head and two acoustic frames per diffusion patch.
const (
	turboWidth    = 2048
	headWidth     = 128
	acousticWidth = 64
	framesPerCode = 5
	patchFrames   = 2
)

type turboGraph struct {
	*tensor.Builder
	weights tensor.WeightBindings
	bind    tensor.WeightInputs
	feeds   map[*tensor.Tensor]reference.Value
}

func newTurboGraph() *turboGraph {
	g := &turboGraph{Builder: tensor.NewBuilder(), feeds: make(map[*tensor.Tensor]reference.Value)}
	g.bind = tensor.WeightInputs{Builder: g.Builder, Bindings: &g.weights, MatrixType: dtype.BF16}
	return g
}

func (g *turboGraph) input(name string, data []float32, dims ...uint64) *tensor.Tensor {
	n := g.Input(name, dtype.F32, tensor.MustShape(dims...))
	g.feeds[n] = reference.Value{Shape: n.Shape, Data: data}
	return n
}

// In the pinned cuBLAS 12.8 reference the 1024-to-2048 lyric projection
// stores its split-K sum before adding bias for 21 through 64 rows. A
// sweep of 1..1024 rows with the actual weights found equality with
// linear(x, w) + b exactly on that interval. Fusing the bias throughout
// changed 27,334 of 118,784 values in the vocal case on cuBLAS 13.
func lyricSplitProduct(rows uint64) bool {
	return rows >= 21 && rows <= 64
}

func (g *turboGraph) linear(name string, x *tensor.Tensor, in, out uint64, bias bool) *tensor.Tensor {
	w := g.bind.Input(name+".weight", in, out)
	y := g.MulMatWithCompute(w, x, tensor.MulMatComputeNativeTensorCore)
	if bias {
		// The strided reference frames and input convolution also
		// add bias after the product has been stored.
		if name == "decoder.proj_in.1" || name == "encoder.timbre_encoder.embed_tokens" ||
			name == "encoder.lyric_encoder.embed_tokens" && lyricSplitProduct(x.Shape.Dims[1]) {
			y = g.BF16RoundNative(y)
		}
		y = g.Add(y, g.BF16Round(g.bind.Input(name+".bias", out)))
	}
	return g.BF16RoundNative(y)
}

func (g *turboGraph) norm(name string, x *tensor.Tensor, width uint64) *tensor.Tensor {
	y := g.BF16RoundNative(g.RMSNormNative(x, 1e-6))
	return g.BF16RoundNative(g.Multiply(y, g.bind.Input(name+".weight", width)))
}

func (g *turboGraph) mlp(layer string, x *tensor.Tensor) *tensor.Tensor {
	gate := g.linear(layer+".mlp.gate_proj", x, turboWidth, 6144, false)
	up := g.linear(layer+".mlp.up_proj", x, turboWidth, 6144, false)
	y := g.BF16Round(g.Multiply(g.BF16Round(g.SiLUNative(gate)), up))
	return g.linear(layer+".mlp.down_proj", y, 6144, turboWidth, false)
}

// Each semantic token expands into a separate five-position sequence.
// Text, reference audio and diffusion patches each form one sequence.
func (g *turboGraph) attention(layer string, x, context *tensor.Tensor, rows, keys, batch uint64, local bool) *tensor.Tensor {
	cross := context != nil
	prefix := layer + ".self_attn."
	if cross {
		prefix = layer + ".cross_attn."
	} else {
		context = x
	}
	var positions []uint32
	if !cross {
		positions = make([]uint32, rows*batch)
		for i := range positions {
			positions[i] = uint32(uint64(i) % rows)
		}
	}
	project := func(name string, source *tensor.Tensor, heads, n uint64) *tensor.Tensor {
		y := g.linear(prefix+name+"_proj", source, turboWidth, headWidth*heads, false)
		y = g.Reshape(y, headWidth, heads, n*batch)
		if name != "v" {
			y = g.norm(prefix+name+"_norm", y, headWidth)
			if !cross {
				y = g.RoPEWithOptions(y, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, NativeBF16: true, Positions: positions, RotaryDimensions: headWidth, FrequencyBase: 1000000, FrequencyScale: tensor.UnitFrequencyScale})
			}
		}
		if batch > 1 {
			y = g.Reshape(y, headWidth, heads, n, batch)
		}
		return y
	}
	q, k, v := project("q", x, 16, rows), project("k", context, 8, keys), project("v", context, 8, keys)
	opts := tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(headWidth))}
	if local && rows > 128 {
		// The source uses |i-j| <= 128, the builder takes the full window.
		opts.SymmetricWindow = true
		opts.Window = 256
	}
	y := g.AttentionWithOptions(g.BF16RoundNative(q), g.BF16RoundNative(k), g.BF16RoundNative(v), opts)
	return g.linear(prefix+"o_proj", g.BF16RoundNative(g.Reshape(y, turboWidth, rows*batch)), turboWidth, turboWidth, false)
}

func (g *turboGraph) encoder(name string, x *tensor.Tensor, rows, batch uint64, depth int) *tensor.Tensor {
	for i := range depth {
		layer := fmt.Sprintf("%s.layers.%d", name, i)
		y := g.norm(layer+".input_layernorm", x, turboWidth)
		x = g.BF16Round(g.Add(x, g.attention(layer, y, nil, rows, rows, batch, i%2 == 0)))
		y = g.norm(layer+".post_attention_layernorm", x, turboWidth)
		x = g.BF16Round(g.Add(x, g.mlp(layer, y)))
	}
	return g.norm(name+".norm", x, turboWidth)
}

func (g *turboGraph) condition(caption, lyrics, silence []float32) *tensor.Tensor {
	nc, nl, nr := uint64(len(caption)/1024), uint64(len(lyrics)/1024), uint64(len(silence)/acousticWidth)
	text := g.linear("encoder.text_projector", g.input("caption", caption, 1024, nc), 1024, turboWidth, false)
	lyric := g.linear("encoder.lyric_encoder.embed_tokens", g.input("lyrics", lyrics, 1024, nl), 1024, turboWidth, true)
	lyric = g.encoder("encoder.lyric_encoder", lyric, nl, 1, 8)
	timbre := g.linear("encoder.timbre_encoder.embed_tokens", g.input("reference", silence, acousticWidth, nr), acousticWidth, turboWidth, true)
	timbre = g.encoder("encoder.timbre_encoder", timbre, nr, 1, 4)
	return g.Concat(g.Concat(lyric, g.FlatSlice(timbre, 0, turboWidth, 1), 1), text, 1)
}

func (g *turboGraph) hints(levels []float32) *tensor.Tensor {
	n := uint64(len(levels) / 6)
	x := g.linear("tokenizer.quantizer.project_out", g.input("levels", levels, 6, n), 6, turboWidth, true)
	x = g.linear("detokenizer.embed_tokens", x, turboWidth, turboWidth, true)
	special := g.bind.Input("detokenizer.special_tokens", turboWidth, framesPerCode, 1)
	x = g.BF16Round(g.Add(g.Reshape(x, turboWidth, 1, n), special))
	x = g.encoder("detokenizer", g.Reshape(x, turboWidth, framesPerCode*n), framesPerCode, n, 2)
	return g.linear("detokenizer.proj_out", x, turboWidth, acousticWidth, true)
}

func (g *turboGraph) time(name string, x *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	p := "decoder." + name
	y := g.linear(p+".linear_1", x, 256, turboWidth, true)
	y = g.linear(p+".linear_2", g.BF16Round(g.SiLUNative(y)), turboWidth, turboWidth, true)
	z := g.linear(p+".time_proj", g.BF16Round(g.SiLUNative(y)), turboWidth, 6*turboWidth, true)
	return y, g.Reshape(z, turboWidth, 6)
}

// The two timestep embeddings use t and t-r. Turbo evaluates the velocity
// at r=t, so the second branch always receives the embedding of zero.
func (g *turboGraph) velocity(patches, condition, clock *tensor.Tensor, n, keys uint64) *tensor.Tensor {
	x := g.linear("decoder.proj_in.1", patches, patchFrames*3*acousticWidth, turboWidth, true)
	context := g.linear("decoder.condition_embedder", condition, turboWidth, turboWidth, true)
	t, a := g.time("time_embed", clock)
	r, b := g.time("time_embed_r", g.input("zeroTime", timeFeatures(0), 256, 1))
	last := g.BF16Round(g.Add(t, r))
	mod := g.BF16Round(g.Add(a, b))
	one := g.input("one", []float32{1}, 1)
	table := func(prefix string, base *tensor.Tensor, count uint64) *tensor.Tensor {
		w := g.bind.Input(prefix+".scale_shift_table", turboWidth, count, 1)
		return g.BF16Round(g.Add(g.Reshape(w, turboWidth, count), base))
	}
	col := func(x *tensor.Tensor, i uint64) *tensor.Tensor { return g.FlatSlice(x, i*turboWidth, turboWidth) }
	affine := func(norm string, parts *tensor.Tensor, i uint64) *tensor.Tensor {
		y := g.norm(norm, x, turboWidth)
		scale := g.BF16Round(g.Add(col(parts, i+1), one))
		return g.BF16Round(g.Add(g.BF16Round(g.Multiply(y, scale)), col(parts, i)))
	}
	residual := func(y, gate *tensor.Tensor) *tensor.Tensor {
		return g.BF16Round(g.Add(x, g.BF16Round(g.Multiply(y, gate))))
	}
	for i := range 24 {
		p := fmt.Sprintf("decoder.layers.%d", i)
		parts := table(p, mod, 6)
		y := affine(p+".self_attn_norm", parts, 0)
		x = residual(g.attention(p, y, nil, n, n, 1, i%2 == 0), col(parts, 2))
		y = g.norm(p+".cross_attn_norm", x, turboWidth)
		x = g.BF16Round(g.Add(x, g.attention(p, y, context, n, keys, 1, false)))
		x = residual(g.mlp(p, affine(p+".mlp_norm", parts, 3)), col(parts, 5))
	}
	y := affine("decoder.norm_out", table("decoder", last, 2), 0)
	return g.linear("decoder.proj_out.1", y, turboWidth, patchFrames*acousticWidth, false)
}

// A stride equal to the kernel width makes each input or output patch a
// single projection. Permute BF16 pairs directly, preserving weight bits.
func patchWeight(t safetensors.Tensor, transposed bool) ([]byte, error) {
	channels := 3 * acousticWidth
	if transposed {
		channels = acousticWidth
	}
	if t.DType != "BF16" || !slices.Equal(t.Shape, []uint64{turboWidth, uint64(channels), patchFrames}) {
		return nil, errors.New("invalid Turbo patch kernel")
	}
	src := make([]byte, t.Size())
	if err := t.ReadPayload(src, 0); err != nil {
		return nil, err
	}
	out := make([]byte, len(src))
	for d := range turboWidth {
		for c := range channels {
			for p := range patchFrames {
				at := 2 * ((d*channels+c)*patchFrames + p)
				row := p*channels + c
				dst := d*channels*patchFrames + row
				if transposed {
					dst = row*turboWidth + d
				}
				copy(out[dst*2:dst*2+2], src[at:at+2])
			}
		}
	}
	return out, nil
}

func (g *turboGraph) compile(ctx context.Context, s *graphruntime.ResidentSession, src *safetensors.Source, dir string, outputs ...*tensor.Tensor) (*graphruntime.ResidentProgram, error) {
	if err := g.Err(); err != nil {
		return nil, err
	}
	p, err := s.Compile(ctx, "ACE-Step Turbo", nil, outputs...)
	if err != nil {
		return nil, err
	}
	var scratch []byte
	for _, w := range g.weights {
		t := src.Tensors[w.Name]
		err = s.Bind(ctx, p, dir, w.Name, w, func() ([]byte, error) {
			switch w.Name {
			case "decoder.proj_in.1.weight", "decoder.proj_out.1.weight":
				return patchWeight(t, w.Name == "decoder.proj_out.1.weight")
			}
			return aceWeight(w, t, &scratch)
		})
		if err != nil {
			return nil, errors.Join(err, s.Release(p))
		}
	}
	return p, nil
}
