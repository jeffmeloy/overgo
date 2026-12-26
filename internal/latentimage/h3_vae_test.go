package latentimage

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestH3VAETiles(t *testing.T) {
	if starts := h3TileStarts(47, h3VAETile); !slices.Equal(starts, []int{0, 10, 20, 31}) {
		t.Fatalf("tile starts %v", starts)
	}
	for _, encode := range []bool{false, true} {
		scale, channels, want := 16, 3, float32(4)
		if encode {
			scale, channels, want = 1, 48, 5.5
		}
		// Four constant tiles (0, 2 above 6, 8) meet at half of each blend.
		// The encoder's left input remains 6, the decoder's is (1+6)/2.
		pixels := testcheck.Must(h3VAETiles(28, 28, h3VAETile, encode, func(x, y int) ([]float32, error) {
			tile := make([]float32, channels*16*16*scale*scale)
			for i := range tile {
				tile[i] = float32((x + 3*y) / 6)
			}
			return tile, nil
		}))(t)
		width := 28 * scale
		if got := pixels[(channels-1)*width*width+14*scale*(width+1)]; got != want || pixels[len(pixels)-1] != 8 {
			t.Fatalf("encode %t: crossing %g, want %g, last pixel %g", encode, got, want, pixels[len(pixels)-1])
		}
	}
}

func TestH3VAEReflection(t *testing.T) {
	if !slices.Equal(h3ReflectRows(3, 2, 1), []uint32{4, 3, 4, 5, 4, 1, 0, 1, 2, 1, 4, 3, 4, 5, 4, 1, 0, 1, 2, 1}) ||
		!slices.Equal(h3ReflectRows(3, 2, 2), []uint32{0, 1, 2, 1, 3, 4, 5, 4, 0, 1, 2, 1}) {
		t.Fatal("unexpected reflection padding")
	}
}

// TestH3KeyframeNoise isolates the small noise term from VAE rounding.
func TestH3KeyframeNoise(t *testing.T) {
	// The 532d2c15 Philox draw at planar offsets 0, 7, 8, 16, 127.
	// Channels precede corners inside each of the four 2x2 patches.
	for _, tc := range []struct {
		seed  uint64
		noise [5]float32
	}{
		{42, [5]float32{0.194018871, -0.817524731, 0.527964652, -0.714518964, -0.678426385}},
		{43, [5]float32{1.99826455, -2.18809223, -0.135730788, 1.65115035, 0.799780905}},
	} {
		moments := make([]float32, 2*24*16)
		for i := range 24 * 16 {
			moments[i] = h3VAEMean[i/16]
			moments[i+24*16] = 20
		}
		got := testcheck.Must(h3Keyframe(moments, 64, 64, tc.seed))(t)
		for i, at := range []int{0, 99, 192, 4, 319} {
			if want := tc.noise[i] * (1 - float32(0.999)); got[at] != want {
				t.Errorf("seed %d, value %d = %g, want %g", tc.seed, at, got[at], want)
			}
		}
	}
}

func TestH3VAEQKV(t *testing.T) {
	b := tensor.NewBuilder()
	rope := rotaryGraph{b: b, headWidth: 32, sequence: 13, storage: dtype.F32}
	table := rope.rotaryInput("rope")
	input := b.Input("qkv", dtype.F32, tensor.MustShape(3072, 13))
	q, k, v := h3VAEQKV(&rope, input)
	testcheck.NoError(t, b.Err())
	// Head one of each token has unit RMS for both Q and K. The top
	// left patch in a 4x2 grid rotates the first height and width pairs
	// by -pi and -3pi/2. The last five tokens leave both unchanged.
	data := make([]float32, 13*3072)
	for i := range 13 {
		head := data[i*3072+192:]
		head[0], head[8], head[16], head[32] = 4, 4, 4, 4
		head[64+24], head[128+63] = 8, 9
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{q, k, v}, map[*tensor.Tensor]reference.Value{
		input: {Shape: input.Shape, Data: data}, table: {Shape: table.Shape, Data: h3VAERope(4, 2)},
	}))(t)
	r := float32(1 / math.Sqrt(1+1e-5))
	limit := float64(slices.Max(data)) * roundoff.F32Epsilon
	for _, i := range []int{0, 8, 9, 10, 11, 12} {
		at := i*1024 + 64
		a, c := out[q].Data[at:], out[k].Data[at:]
		got := []float32{a[0], a[8], a[16], a[24], a[32], c[8], c[24], out[v].Data[at+63]}
		want := []float32{4 * r, 4 * r, 4 * r, 0, 4 * r, 0, 8 * r, 9}
		if i == 0 {
			want = []float32{-4 * r, 0, -4 * r, 4 * r, 4 * r, -8 * r, 0, 9}
		}
		// Rotation and normalization round to float32 on the scale of the largest input.
		for j, x := range got {
			if math.Abs(float64(x-want[j])) > limit {
				t.Fatalf("token %d: got %v, want %v", i, got, want)
			}
		}
	}
}

func TestH3VAEPosterior(t *testing.T) {
	moments := make([]float32, 2*24*2)
	moments[48+2], moments[48+3] = -35, 25
	got := testcheck.Must(h3Posterior(moments, false))(t)
	// PyTorch CPU generator seeded with 42. Both positions of a channel
	// precede the next channel, even when the picture spans several tiles.
	for i, noise := range []float32{1.9269153, 1.4872841, 0.9007172, -2.105521} {
		sigma := []float32{1, 1, float32(math.Exp(-15)), float32(math.Exp(10))}[i]
		want := (noise*sigma - h3VAEMean[i/2]) / h3VAEStd[i/2]
		if got[i] != want {
			t.Fatalf("sample %d = %g, want %g", i, got[i], want)
		}
	}
}
