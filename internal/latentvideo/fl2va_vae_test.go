package latentvideo

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"testing/synctest"

	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestFL2VAVAEGraph(t *testing.T) {
	profile := FL2VA(true, true, true)
	p := testcheck.Must(profile.decoderGraph(16, 16))(t)
	if len(p.weights) != 441 || p.input.Shape != tensor.MustShape(24, 1792) || p.output.Shape != tensor.MustShape(3072, 1792) {
		t.Fatalf("graph has %d weights, input %v, output %v", len(p.weights), p.input.Shape, p.output.Shape)
	}
	program := testcheck.Must(graphruntime.CompileResidentProgram("FL2VA video VAE", nil, []*tensor.Tensor{p.output}))(t)
	source := &safetensors.Source{Tensors: map[string]safetensors.Tensor{}}
	for _, node := range p.weights {
		if _, ok := program.Graph.InputSlot(node); !ok {
			t.Fatalf("unbound %s", node.Name)
		}
		shape := node.Shape.Slice()
		slices.Reverse(shape)
		source.Tensors[node.Name] = safetensors.Tensor{DType: "F16", Shape: shape}
	}
	source.Tensors["post_quant_conv.weight"] = safetensors.Tensor{DType: "F16", Shape: []uint64{24, 24, 1, 1, 1}}
	// Installed decoder with promoted vectors and projection, RoPE and the tile upload.
	if got := testcheck.Must(p.pendingBytes(source))(t); got != 4862794240 {
		t.Fatalf("device inputs use %d bytes", got)
	}
	// Even the smallest spatial tile must carry the entire decoder.
	_, _, err := profile.prepareFL2VAVAE(t.Context(), nil, source, 4, 4, 4<<30)
	var capacity *executor.MemoryCapacityError
	if !errors.As(err, &capacity) || capacity.Required != 4862225920 || capacity.Available != 4<<30 {
		t.Fatalf("unexpected budget admission: %v", err)
	}
	// An untiled 864x480 control must reserve the full spatial plane,
	// even when a smaller tile would fit.
	profile.TiledVAE, profile.FlashAttention = false, false
	full := testcheck.Must(profile.decoderGraph(54, 30))(t)
	required := testcheck.Must(full.pendingBytes(source))(t)
	_, _, err = profile.prepareFL2VAVAE(t.Context(), nil, source, 54, 30, 4<<30)
	if !errors.As(err, &capacity) || capacity.Required != required || required <= 4862794240 {
		t.Fatalf("untiled admission %v, want %d", err, required)
	}
	for _, node := range testcheck.Must(tensor.Topological(full.output))(t) {
		if node.Op == tensor.OpAttention && node.Attrs.(tensor.AttentionAttributes).NonCausalFlash {
			t.Fatal("untiled F32 control still uses flash attention")
		}
	}
	source.Tensors["decoder.proj_out.weight"] = safetensors.Tensor{DType: "F16", Shape: []uint64{768, 1024}}
	if _, err := p.pendingBytes(source); err == nil {
		t.Fatal("accepted image VAE projection")
	}
	count := 0
	for _, node := range testcheck.Must(tensor.Topological(p.output))(t) {
		if node.Op == tensor.OpAttention {
			a := node.Attrs.(tensor.AttentionAttributes)
			if a.Causal || !a.NonCausalFlash || !a.TensorCores || a.Scale != 0.125 || node.Shape != tensor.MustShape(64, 32, 1797) {
				t.Fatalf("attention %v %v", node.Shape, a)
			}
			count++
		}
	}
	if count != 36 {
		t.Fatalf("attention count = %d", count)
	}
}

func TestFL2VAVAEQKV(t *testing.T) {
	const rows = 7*2*4 + 5
	b := tensor.NewBuilder()
	input := b.Input("qkv", dtype.F32, tensor.MustShape(6144, rows))
	sin := b.Input("sin", dtype.F32, tensor.MustShape(24, 1, rows))
	cos := b.Input("cos", dtype.F32, sin.Shape)
	q, k, v := fl2vaVAEQKV(b, input, sin, cos)
	testcheck.NoError(t, b.Err())
	data := make([]float32, rows*6144)
	for i := range rows {
		head := data[i*6144+192:]
		head[0], head[8], head[16], head[48] = 4, 4, 4, 4
		head[64+24], head[128+63] = 8, 9
	}
	s, c := fl2vaVAERope(4, 2)
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{q, k, v}, map[*tensor.Tensor]reference.Value{
		input: {Shape: input.Shape, Data: data}, sin: {Shape: sin.Shape, Data: s}, cos: {Shape: cos.Shape, Data: c},
	}))(t)
	// At the first patch the three angles are -12π/7, -π and -3π/2.
	// Each register and the trailing zero must leave every pair unturned.
	r := 1 / math.Sqrt(1+1e-5)
	for _, row := range []int{0, 56, 57, 58, 59, 60} {
		at := row*2048 + 64
		qh, kh := out[q].Data[at:], out[k].Data[at:]
		got := []float32{qh[0], qh[8], qh[16], qh[24], qh[40], qh[48], kh[0], kh[24], out[v].Data[at+63]}
		want := []float64{4 * r, 4 * r, 4 * r, 0, 0, 4 * r, 0, 8 * r, 9}
		if row == 0 {
			s, c := math.Sincos(-12 * math.Pi / 7)
			want = []float64{4 * r * c, -4 * r, 0, 4 * r * s, 4 * r, 4 * r, -8 * r * s, 8 * r * c, 9}
		}
		for i, n := range got {
			if math.Abs(float64(n)-want[i]) > 8*4*roundoff.F32Epsilon {
				t.Fatalf("row %d: %v, want %v", row, got, want)
			}
		}
	}
}

func TestFL2VAVAESpatialSeams(t *testing.T) {
	for size, want := range map[int][]int{54: {0, 12, 25, 38}, 30: {0, 14}, 84: {0, 11, 22, 34, 45, 56, 68}, 48: {0, 10, 21, 32}} {
		var starts []int
		sums := make([]float32, size*16)
		for _, span := range fl2vaAxis(size, 16) {
			starts = append(starts, span.start)
			for i, w := range span.weight {
				sums[span.start*16+i] += w
			}
		}
		if !slices.Equal(starts, want) {
			t.Fatalf("%d: starts %v, want %v", size, starts, want)
		}
		for i, sum := range sums {
			if math.Abs(float64(sum)-1) > 16*roundoff.F32Epsilon {
				t.Fatalf("coverage %d: pixel %d has weight %g", size, i, sum)
			}
		}
	}
	// Four 64x64 tiles overlap by 32 pixels on both axes. Only the last
	// tile is white, so the seam's unit value is S(1/4)*S(1/2).
	p := fl2vaVAEGraph{w: 4, h: 4}
	n := 0
	err := p.stream(t.Context(), make([]float32, 24*2*6*6), 96, 96, 5, func([]float32) ([]float32, error) {
		patches := make([]float32, 7*16*3072)
		n++
		for i := range patches {
			patches[i] = -10
			if n == 4 {
				patches[i] = 10
			}
		}
		return patches, nil
	}, func(i int, frame []float32, h, w int) error {
		if frame[0] != -1 || frame[48*w+40] != 0.103515625-1 || frame[len(frame)-1] != 1 {
			t.Fatalf("frame %d, corner/seam/end %g %g %g", i, frame[0], frame[48*w+40], frame[len(frame)-1])
		}
		return nil
	})
	testcheck.NoError(t, err)
}

func TestFL2VAVAETemporalWindows(t *testing.T) {
	p := fl2vaVAEGraph{w: 2, h: 2}
	for _, tc := range []struct {
		frames, tokens, chunks int
		last                   float32
	}{{5, 2, 1, 7}, {22, 7, 1, 27}, {56, 17, 3, 35}, {124, 37, 7, 51}} {
		latent := make([]float32, 24*tc.tokens*4)
		for i := range latent {
			latent[i] = float32(i)
		}
		chunk, emitted := 0, 0
		err := p.stream(t.Context(), latent, 32, 32, tc.frames, func(input []float32) ([]float32, error) {
			// The short five-frame case extends token one to the full window.
			for j := range 7 {
				z := float32((23*tc.tokens+min(5*chunk+j, tc.tokens-1))*4 + 3)
				if got := input[(j*4+3)*24+23]; got != z*float32(2.612784385681153)+float32(0.705603182315826) {
					t.Fatalf("chunk %d, token %d: latent %g", chunk, j, got)
				}
			}
			patches := make([]float32, 7*4*3072)
			for raw := range 28 {
				// Mark one blue pixel in the lower right patch with the raw
				// frame index, offset by four per window to expose crossfades.
				at := ((raw/4*4 + 3) * 3072) + (8+raw%4)*256 + 5*16 + 7
				patches[at] = (float32(raw+4*chunk)/64 - 0.406) / 0.225
			}
			chunk++
			return patches, nil
		}, func(i int, frame []float32, h, w int) error {
			if i != emitted || h != 32 || w != 32 || len(frame) != 3072 || frame[0] != 2*float32(0.485)-1 {
				t.Fatalf("bad frame %d", i)
			}
			emitted++
			want, check := map[int]float32{0: 3, 16: 19, 17: 23, 18: 20.8, 19: 18.6, 20: 16.4, 21: 14.2, 22: 12, 34: 27}[i]
			if tc.frames == 22 && i >= 17 {
				want, check = float32(i+6), true
			}
			if i == tc.frames-1 {
				want, check = tc.last, true
			}
			if check {
				got := frame[2*w*h+21*w+23]
				if math.Abs(float64(got-(want/32-1))) > 4*roundoff.F32Epsilon {
					t.Fatalf("%d frames: marker %d = %g, want %g", tc.frames, i, got, want/32-1)
				}
			}
			return nil
		})
		testcheck.NoError(t, err)
		if emitted != tc.frames || chunk != tc.chunks {
			t.Fatalf("got %d frames from %d chunks, want %+v", emitted, chunk, tc)
		}
	}
}

func TestFL2VAVAEStopsAtSink(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	p := fl2vaVAEGraph{w: 2, h: 2}
	err := p.stream(ctx, make([]float32, 24*7*4), 32, 32, 22, func([]float32) ([]float32, error) {
		return make([]float32, 7*4*3072), nil
	}, func(i int, frame []float32, h, w int) error {
		if i != 0 {
			t.Fatal("delivered after cancellation")
		}
		cancel()
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want cancellation", err)
	}
}

func TestFL2VADecodeAhead(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := fl2vaVAEGraph{w: 2, h: 2}
		stop := errors.New("sink stopped")
		calls := 0
		err := p.stream(t.Context(), make([]float32, 24*17*4), 32, 32, 56, func([]float32) ([]float32, error) {
			calls++
			return make([]float32, 7*4*3072), nil
		}, func(i int, _ []float32, _, _ int) error {
			synctest.Wait()
			if i != 0 || calls != 2 {
				t.Fatalf("frame %d, decoded %d windows, want current and next", i, calls)
			}
			return stop
		})
		if !errors.Is(err, stop) || calls != 2 {
			t.Fatalf("decoded %d windows after sink exit: %v", calls, err)
		}
	})
}
