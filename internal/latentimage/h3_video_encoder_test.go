package latentimage

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestH3VideoCausalConvolution(t *testing.T) {
	// Only the bottom right spatial tap of each temporal slice is live.
	// At a stride of two, the last sample reflects back from (4,4) to
	// (2,2), the same pixel as the first. Frame 1 only enters output 1.
	kernel := make([]float32, 27)
	kernel[8], kernel[17], kernel[26] = 100, 10, 1
	e := h3VideoEncoder{ctx: t.Context(), weights: map[string][]float32{"c.weight": kernel, "c.bias": {1}}}
	x := h3Volume{make([]float32, 5*4*4), 1, 5, 4, 4}
	for frame := range 5 {
		x.data[frame*16+10] = float32(frame + 1)
	}
	y := e.conv("c", x, 1, 3, 2, 2)
	testcheck.NoError(t, e.err)
	if y.t != 3 || y.h != 2 || y.w != 2 || !slices.Equal(y.data, []float32{2, 2, 2, 2, 124, 124, 124, 124, 346, 346, 346, 346}) {
		t.Fatalf("causal stride and reflection gave %+v", y)
	}
}

func TestH3VideoNormIsolatesFrames(t *testing.T) {
	x := h3Volume{make([]float32, 64*2*4), 64, 2, 2, 2}
	weight := make([]float32, x.c)
	for c := range x.c {
		weight[c] = 1
		for i := range 4 {
			x.data[c*8+i] = float32(c)
			x.data[c*8+4+i] = float32(c + 100)
		}
	}
	e := h3VideoEncoder{ctx: t.Context(), weights: map[string][]float32{"n.weight": weight, "n.bias": make([]float32, x.c)}}
	y := e.norm("n", x)
	testcheck.NoError(t, e.err)
	for i, v := range y.data {
		a := float64(float32(float64(i/8%2*2-1) / math.Sqrt(1+4*h3EncoderEps)))
		if v != float32(a/(1+math.Exp(-a))) {
			t.Fatalf("group %d frame %d gave %g", i/16, i/4%2, v)
		}
	}
}

func TestH3VideoChunksAndTiles(t *testing.T) {
	// Two horizontal tiles, one full temporal chunk and one short tail.
	const frames, h, w = 19, 2, 28
	const height, width = h * 16, w * 16
	pixels := make([]float32, 3*frames*height*width)
	for i := range pixels {
		pixels[i] = float32(i/(height*width)+i%width/16) / 100
	}
	calls := 0
	got := testcheck.Must(h3VideoChunks(pixels, frames, h, w, func(x h3Volume) ([]float32, error) {
		chunk, tile := calls/2, calls%2
		calls++
		if x.t != []int{17, 5}[chunk] || x.w != 256 || x.h != 32 {
			t.Fatalf("tile %d extent %d %d %d", calls, x.t, x.w, x.h)
		}
		for c := range 3 {
			for frame := range x.t {
				src := c*frames + min(17*chunk+frame, 18) + tile*12
				// The reference receives signed F32 before pixel normalization.
				signed := float32(src)/50 - 1
				want := ((signed+1)/2 - h3VAEImageMean[c]) / h3VAEImageStd[c]
				if v := x.data[(c*x.t+frame)*x.h*x.w]; v != want {
					t.Fatalf("chunk %d tile %d channel %d frame %d got %g want %g", chunk, tile, c, frame, v, want)
				}
			}
		}
		n := []int{5, 2}[chunk]
		out := make([]float32, 24*n*h*16)
		for i := range out {
			out[i] = float32((i/(h*16*n)*7+chunk*5+i/(h*16)%n)*2 + tile*2)
		}
		return out, nil
	}))(t)
	if calls != 4 || len(got) != 24*7*h*w {
		t.Fatalf("got %d calls and %d values", calls, len(got))
	}
	for plane := range 24 * 7 {
		// At x=14 the two tiles have equal weights.
		if v := got[(plane*h+1)*w+14]; v != float32(plane*2+1) {
			t.Fatalf("plane %d, blended value %g", plane, v)
		}
	}
}
