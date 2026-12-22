//go:build modeltest

package latentimage

import (
	"errors"
	"image"
	"image/color"
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestBoundedImageVAETiles(t *testing.T) {
	path := testcheck.Must(dataroot.Resolve())(t).References("bookstudio", "vae", "minimax_h3_image_vae_fp16.safetensors")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af" {
		t.Fatal("unexpected BookStudio H3 image VAE")
	}
	for _, direction := range []string{"encode", "decode"} {
		t.Run(direction, func(t *testing.T) {
			encode := direction == "encode"
			run := func(codec H3VAEOptions, width, height int, refuse bool) ([]float32, uint64) {
				t.Helper()
				start := driver.ProcessCurrentBytes()
				driver.ResetStagePeakBytes()
				out, err := h3ImageControl(t, path, codec, width, height, encode)
				peak := driver.StagePeakBytes() - start
				t.Logf("%dx%d tiled=%t flash=%t peak=%d budget=%d", width, height, codec.Tiled, codec.FlashAttention, peak, codec.BudgetBytes)
				if driver.ProcessCurrentBytes() != start || peak > codec.BudgetBytes {
					t.Fatal("codec leaked memory or exceeded its budget")
				}
				if refuse {
					var refused *executor.MemoryCapacityError
					if !errors.As(err, &refused) || refused.Required <= refused.Available || refused.Available != codec.BudgetBytes || out != nil {
						t.Fatalf("expected capacity refusal, got %v", err)
					}
					return nil, peak
				}
				testcheck.NoError(t, err)
				size := 3 * width * height
				if encode {
					size = 48 * (width / 16) * (height / 16)
				}
				if peak == 0 || len(out) != size || !checked.AllFinite32(out) {
					t.Fatalf("invalid output of length %d, want %d finite values", len(out), size)
				}
				return out, peak
			}

			if _, peak := run(H3VAEOptions{Tiled: true, BudgetBytes: 1}, 64, 64, true); peak != 0 {
				t.Fatal("allocated device memory despite insufficient space for the weights")
			}
			// Each direction alone must fit the first whole GiB above
			// the size of its resident weights.
			plain := H3VAEOptions{BudgetBytes: 1 << 30}
			window, peak := run(plain, 256, 256, false)
			tiled := plain
			tiled.Tiled = true
			if !encode {
				tiled.FlashAttention = true
				flash, flashPeak := run(tiled, 256, 256, false)
				if flashPeak >= peak {
					t.Fatal("flash did not eliminate the F32 attention score buffer")
				}
				var sum float64
				for i, v := range flash {
					d := float64(v) - float64(window[i])
					sum += d * d
				}
				// Same one RGB code RMS as the H3 video control, here
				// in unit RGB before clipping or 8-bit quantization.
				rms := math.Sqrt(sum / float64(len(flash)))
				t.Logf("flash vs F32 unit RGB RMS %g", rms)
				if !(rms <= 1.0/math.MaxUint8) {
					t.Fatal("flash changed the decode by more than one RGB level RMS")
				}
				window, peak = flash, flashPeak
			}
			// Seven by four overlapping crops, each identical to the
			// one-window control. Increasing area cannot grow device use.
			const width, height = 1408, 832
			large, largePeak := run(tiled, width, height, false)
			if largePeak > peak {
				t.Fatalf("large canvas peak %d exceeds one tile %d", largePeak, peak)
			}
			checkH3ImageSeams(t, window, large, width, height, encode)

			// The normal window no longer fits. Tiling must choose a
			// smaller graph and still cover the entire non-square canvas.
			tiled.BudgetBytes = peak - 1
			control := tiled
			control.Tiled = false
			run(control, 288, 256, true)
			run(tiled, 288, 256, false)
		})
	}
}

// A 192-pixel period repeats at all full-size tile origins. The network
// still sees distinct boundaries because reflection and RoPE restart.
func h3ImageControl(t *testing.T, path string, codec H3VAEOptions, width, height int, encode bool) ([]float32, error) {
	if encode {
		pic := image.NewNRGBA(image.Rect(0, 0, width, height))
		for y := range height {
			for x := range width {
				u, v := x%192, y%192
				pic.SetNRGBA(x, y, color.NRGBA{uint8(u + v), uint8(3*u - v), uint8(v), 255})
			}
		}
		moments, err := codec.moments(t.Context(), path, []image.Image{pic}, nil)
		if err != nil {
			return nil, err
		}
		return moments[0], nil
	}
	w, h := width/16, height/16
	z := make([]float32, 24*w*h)
	for i := range z {
		c, y, x := i/(w*h), i/w%h, i%w
		j := (c*12+y%12)*12 + x%12
		z[i] = float32(2*((405*j+17)%1024)-1023) / 1024
	}
	return codec.decode(t.Context(), path, z, width, height)
}

// Reconstruct each sample from the single-window output in float64,
// independently of the tiler's traversal, row buffers and blend code.
func checkH3ImageSeams(t *testing.T, window, large []float32, width, height int, encode bool) {
	t.Helper()
	side, stride := 256, 192
	if encode {
		side, stride, width, height = 16, 12, width/16, height/16
	}
	axis := func(i, n int) (int, int, float64) {
		origin := min(i/stride*stride, n-side)
		local := i - origin
		if origin == 0 || local >= side-stride {
			return local, local, 1
		}
		return local + stride, local, float64(local) / float64(side-stride)
	}
	var worst, scale, contrast float64
	for i, value := range large {
		c, y, x := i/(width*height), i/width%height, i%width
		x0, x1, u := axis(x, width)
		y0, y1, v := axis(y, height)
		at := func(x, y int) float64 { return float64(window[(c*side+y)*side+x]) }
		// Encoding blends the raw left neighbor with the vertical mix.
		// Decoding reads a row in which the top seam already spans x.
		left, right := at(x0, y1), at(x1, y1)
		want := (1-u)*left + u*((1-v)*at(x1, y0)+v*right)
		if !encode {
			top := (1-u)*at(x0, y0) + u*at(x1, y0)
			want = (1-v)*top + v*((1-u)*left+u*right)
		}
		scale = max(scale, math.Abs(right))
		contrast = max(contrast, math.Abs(want-right))
		worst = max(worst, math.Abs(float64(value)-want))
	}
	// Three linear mixes and the decoder's affine RGB conversion,
	// allowing a float32 rounding at every multiply and add.
	bound := 16 * roundoff.F32Epsilon * max(1, scale)
	t.Logf("max absolute seam error %g, bound %g, unblended error %g", worst, bound, contrast)
	if !(worst <= bound && contrast > bound) {
		t.Fatal("incorrect or indistinguishable seam blend")
	}
}
