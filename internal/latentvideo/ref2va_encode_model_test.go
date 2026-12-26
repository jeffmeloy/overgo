//go:build modeltest

package latentvideo

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7, comfy.ldm.minimax.vae.MiniMaxH3VideoVAE(decoder=False),
// CPU float32 PyTorch 2.14.1. The recording in causal-encoder uses the
// first 22 frames of avatar-ines, with the checkpoint's latent statistics.
// All seven latent frames are compared, including the new chunk at frame 17.
func TestRef2VAVideoEncoderAgainstComfy(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("bookstudio")
	for path, id := range map[string]string{FL2VAVideoPath(root): ref2vaVideoVAE, FL2VAAudioPath(root): ref2vaAudioVAE} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).String() != id {
			t.Fatalf("unexpected H3 weights at %s", path)
		}
	}
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "causal-encoder")
	read := func(name, digest string) []byte {
		t.Helper()
		raw := testcheck.Must(os.ReadFile(filepath.Join(dir, name)))(t)
		if artifact.SHA256Hex(raw) != digest {
			t.Fatalf("unexpected %s", name)
		}
		return raw
	}
	raw := read("input.rgb", "d91d2a6de82ce27fa181c7c4b71a71046df227c57d03ea352d45aa03994c7d69")
	want := testcheck.Must(media.DecodeFloat32LE(read("encoded.f32", "b512c77ac8832748bd1fa51d8833654cbbb8fe9c23cbd42be70dbc08cb2bb5d4")))(t)
	input := make([]float32, len(raw))
	for i, v := range raw {
		input[i] = media.U8ToUnitF32(v)
	}
	v := SourceVideo{Channels: 3, Frames: 22, Height: 64, Width: 64, Pixels: testcheck.Must(media.InterleavedToPlanarRows(input, 1, 3))(t)}
	s := Ref2VASample{Width: v.Width, Height: v.Height, Frames: v.Frames, Source: &Ref2VASource{Root: root, Video: v}}
	r := latentimage.H3AVRequest{Width: 4, Height: 4, Frames: 7, Ticks: 37}
	// A mono impulse on the source clock should reach both audio streams.
	s.Source.Audio.Format.SampleRate, s.Source.Audio.Format.Channels = audioRate, 1
	s.Source.Audio.Samples = make([]float32, v.Frames*audioRate/refFPS)
	s.Source.Audio.Samples[0] = 1
	carrier := make([]float32, len(want)+r.Ticks*audioStreams*audioChannels)
	testcheck.NoError(t, s.startClip(t.Context(), r, carrier))
	sound := carrier[len(want):]
	if slices.Max(sound) == slices.Min(sound) {
		t.Fatal("missing source audio")
	}
	for c := range audioChannels {
		pair := sound[c*audioStreams*r.Ticks:][:audioStreams*r.Ticks]
		if !slices.Equal(pair[:r.Ticks], pair[r.Ticks:]) {
			t.Fatalf("mono audio differed across streams in channel %d", c)
		}
	}
	var peak, scale, sum float64
	for i, v := range want {
		scale = max(scale, math.Abs(float64(v)))
		diff := float64(carrier[i]) - float64(v)
		peak = max(peak, math.Abs(diff))
		sum += diff * diff
	}
	rms := math.Sqrt(sum / float64(len(want)))
	t.Logf("%d values, RMS %g, peak %g", len(want), rms, peak)
	// Regression budget, not a forward error bound on the nonlinear network.
	// Allow one F32 rounding per convolution on the main path, at unit
	// scale for normalized RMS and at the recorded maximum for the peak.
	const stages = 1 + 6*2*2 + 4 + 2 // input, residual pairs, strides, output and quant
	if !(rms < testcheck.MixedRoundingBound(stages, 0, 1) && peak < testcheck.MixedRoundingBound(stages, 0, scale)) {
		t.Fatal("video encoder diverged from ComfyUI")
	}
}
