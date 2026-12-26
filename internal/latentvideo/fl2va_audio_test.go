package latentvideo

import (
	"bytes"
	"encoding/binary"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestFL2VAAudioConvolutionStaysPlanar(t *testing.T) {
	// The last dilated residual block of a 56-frame clip.
	const channels, kernel, dilation = 8, 11, 5
	n := audioTicks(56, 24) * audioHop
	values := func(size int) []float32 {
		x := make([]float32, size)
		for i := range x {
			x[i] = float32(i*37%127-63) / 13
		}
		return x
	}
	d := audioDecoder{ctx: t.Context(), streams: audioStreams, source: &safetensors.Source{Tensors: map[string]safetensors.Tensor{}}}
	bind := func(name string, x []float32, shape ...uint64) {
		var data bytes.Buffer
		testcheck.NoError(t, binary.Write(&data, binary.LittleEndian, x))
		d.source.Tensors[name] = testcheck.Must(safetensors.NewTensor(name, "F32", shape, bytes.NewReader(data.Bytes()), 0, int64(data.Len())))(t)
	}
	// Each phase of a stride shares its tap rows across output times.
	// Compare both ears and both padded ends to the original scalar order.
	for _, stride := range []int{2, 4, 5} {
		const out = 2 * channels
		taps, pad := 2*stride, (stride+1)/2
		weights, bias := values(out*channels*taps), values(out)
		bind("down.weight", weights, out, channels, uint64(taps))
		bind("down.bias", bias, out)
		const samples = 113
		wave := values(audioStreams * channels * samples)
		actual := d.down(wave, "down", channels, stride)
		testcheck.NoError(t, d.err)
		count := (samples+2*pad-taps)/stride + 1
		for row := range audioStreams * out {
			for at := range count {
				want := float64(bias[row%out])
				for k := range taps {
					if i := at*stride - pad + k; i >= 0 && i < samples {
						for c := range channels {
							want += float64(weights[(row%out*channels+c)*taps+k]) * float64(wave[(row/out*channels+c)*samples+i])
						}
					}
				}
				if got := actual[row*count+at]; got != float32(want) {
					t.Fatalf("stride %d row %d sample %d got %g want %g", stride, row, at, got, float32(want))
				}
			}
		}
	}
	// A clipped tap can start at any alignment and end anywhere in
	// the last vector. Guard both margins, including a sub-vector span.
	for length := 0; length <= 2*16; length++ {
		dst, src := values(length+2), values(length+1)
		want := values(len(dst))
		for i := range length {
			want[i+1] += float32(src[i] * src[length])
		}
		hostmath.AccumulateScaled(dst[1:1+length], src[:length], src[length])
		for i := range dst {
			if dst[i] != want[i] {
				t.Fatalf("tap length %d changed sample %d: %g want %g", length, i, dst[i], want[i])
			}
		}
	}
	// Taps taken together give what they give one after another, over any length and count.
	for _, length := range []int{0, 1, 63, 64, 65, 200} {
		for _, taps := range []int{1, 7, 8, 9, 17} {
			offsets, scales, src := make([]int, taps), values(taps), values(length+3*taps)
			got, want := values(length), values(length)
			for tap := range taps {
				offsets[tap] = 3 * (taps - 1 - tap)
				hostmath.AccumulateScaled(want, src[offsets[tap]:][:length], scales[tap])
			}
			hostmath.AccumulateTaps(got, src, offsets, scales)
			if !slices.Equal(got, want) {
				t.Fatalf("%d taps over %d samples: %v, one after another %v", taps, length, got, want)
			}
		}
	}
	w, b := values(channels*channels*kernel), values(channels)
	bind("conv.weight", w, channels, channels, kernel)
	bind("conv.bias", b, channels)
	x := values(audioStreams * channels * n)
	// Calibrate host dispatch before measuring the layer's allocation.
	d.conv(x[:audioStreams*channels*audioHop], "conv", channels, channels, kernel, dilation)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	got := d.conv(x, "conv", channels, channels, kernel, dilation)
	runtime.ReadMemStats(&after)
	testcheck.NoError(t, d.err)
	if len(got) != len(x) {
		t.Fatalf("got %d samples, want %d", len(got), len(x))
	}
	// Allow the result and one extra plane set, never a copy per tap.
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > uint64(2*len(x)*4) {
		t.Fatalf("allocated %d bytes for %d bytes of output", allocated, len(x)*4)
	}
	for row := range audioStreams * channels {
		for _, at := range []int{0, 1, 15, 16, 17, n / 2, n - 17, n - 16, n - 15, n - 2, n - 1} {
			var sum float32
			for c := range channels {
				for tap := range kernel {
					i := at + (tap-kernel/2)*dilation
					if i >= 0 && i < n {
						sum += x[(row/channels*channels+c)*n+i] * w[(row%channels*channels+c)*kernel+tap]
					}
				}
			}
			if want := sum + b[row%channels]; got[row*n+at] != want {
				t.Fatalf("row %d sample %d: got %g, want %g", row, at, got[row*n+at], want)
			}
		}
	}
}

func TestFL2VATrackDecode(t *testing.T) {
	output := FL2VAOutput{profile: FL2VA(true, false, false), audioPath: filepath.Join(t.TempDir(), "missing.safetensors")}
	clip := FL2VAClip{
		Video:       SourceVideo{Frames: 5, Height: 32, Width: 64, Channels: 3, Pixels: make([]float32, 5*32*64*3)},
		AudioLatent: make([]float32, 8*64),
	}
	// Integration only produces latents. Both decoders run in the mux stage.
	_, err := output.integrate(t.Context(), fl2vaPrepared{clip: clip})
	if err != nil {
		t.Fatalf("integration waited for the audio VAE: %v", err)
	}
}

func TestPerformanceGridCoversBothChannels(t *testing.T) {
	t.Parallel()
	var line media.DecodedAudio
	line.Format.SampleRate, line.Format.Channels = 48000, 2
	for _, c := range []struct{ samples, visible, padded int }{
		{1, 1, 5}, {10000, 5, 5}, {10001, 6, 22}, {112000, 56, 56}, {112001, 57, 73},
	} {
		line.Samples = make([]float32, 2*c.samples)
		visible, padded, err := performanceGrid(line)
		if err != nil || visible != c.visible || padded != c.padded {
			t.Fatalf("%d stereo samples gave %d visible, %d padded, %v", c.samples, visible, padded, err)
		}
	}
	line.Samples = line.Samples[:1]
	if _, _, err := performanceGrid(line); err == nil {
		t.Fatal("accepted a partial stereo sample")
	}
}
