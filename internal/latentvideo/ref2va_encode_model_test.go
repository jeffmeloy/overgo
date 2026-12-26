//go:build modeltest

package latentvideo

import (
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7, comfy.ldm.minimax.vae.MiniMaxH3VideoVAE(decoder=False),
// CPU float32 PyTorch 2.14.1. The recording in causal-encoder uses the
// first 22 frames of avatar-ines, with the checkpoint's latent statistics.
// All seven latent frames are compared, including the new chunk at frame 17.
func recordedH3Video(t *testing.T) (string, []byte, []float32) {
	t.Helper()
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
	return root, raw, want
}

func TestRef2VAVideoEncoderAgainstComfy(t *testing.T) {
	root, raw, want := recordedH3Video(t)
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
	checkH3VideoMeans(t, carrier[:len(want)], want)
}

func checkH3VideoMeans(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("encoded %d means, want %d", len(got), len(want))
	}
	var peak, scale, sum float64
	for i, v := range want {
		scale = max(scale, math.Abs(float64(v)))
		diff := float64(got[i]) - float64(v)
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

// The token sequence is MiniMaxH3Tokenizer on this clip's first and
// thirteenth pictures, from tokens.py beside the CPU VAE recording.
func TestRef2VAJointReference(t *testing.T) {
	root, raw, want := recordedH3Video(t)
	canvas := image.Pt(64, 64)
	frames := make([]image.Image, 22)
	for i := range frames {
		pic := image.NewRGBA(image.Rectangle{Max: canvas})
		for j := range 64 * 64 {
			k := (i*64*64 + j) * 3
			copy(pic.Pix[j*4:], raw[k:k+3])
			pic.Pix[j*4+3] = 255
		}
		frames[i] = pic
	}
	var line media.DecodedAudio
	line.Format.SampleRate, line.Format.Channels = audioRate, 1
	line.Samples = make([]float32, 36*audioHop)
	line.Samples[0] = 1
	p := Ref2VAPrompt{Prompt: "Repeat the movement in <Video 1>.", Videos: []Ref2VAReferenceClip{{Frames: frames, Sound: &line}}, Labels: 1, Sounds: []media.DecodedAudio{line}}
	p.Sounds[0].Samples = make([]float32, 8*audioHop)
	pack := testcheck.Must(p.pack(t.Context(), root, []image.Point{canvas}, ref2vaSources{}))(t)
	c := pack.conditions[canvas]
	ids := []int32{65406, 220, 16, 26818, 220, 27, 10724, 220, 16, 26818, 220, 27, 15, 13, 17, 6486, 29, 151652, 151655, 151655, 151655, 151655, 151653, 65406, 220, 17, 26818, 220, 38718, 279, 7203, 304, 366, 10724, 220, 16, 14276}
	if !slices.Equal(c.tokens, ids) || len(c.tags) != len(ids) {
		t.Fatalf("unexpected reference tokens %v", c.tokens)
	}
	for i, tag := range c.tags {
		if (tag == 0) != (i >= 17 && i < 23) {
			t.Fatalf("unexpected modality at %d", i)
		}
	}
	files, _ := Ref2VAFiles(root)
	dir := t.TempDir()
	s := Ref2VASample{Condition: filepath.Join(dir, "condition.safetensors"), Width: 64, Height: 64, Frames: 22, Steps: 1, Denoise: 1, Seed: 42, Sigmas: []float32{1, 0}}
	draw := func(name string) []float32 {
		t.Helper()
		testcheck.NoError(t, pack.write(s.Condition, canvas))
		path := filepath.Join(dir, name+".safetensors")
		testcheck.NoError(t, SampleRef2VA(t.Context(), files.Transformer, path, s))
		video, _, _, _, err := readRef2VALatents(path)
		testcheck.NoError(t, err)
		return video
	}
	with := draw("paired")
	var r latentimage.H3AVRequest
	testcheck.NoError(t, readRef2VACondition(s.Condition, &r))
	if len(r.Videos) != 1 || len(r.Videos[0].Audio) != 36*64 || len(r.Sounds) != 1 || len(r.Sounds[0]) != 8*64 {
		t.Fatal("wrong paired and standalone audio clocks")
	}
	checkH3VideoMeans(t, r.Videos[0].Latent, want)
	// Hold text states, soundtrack and noise fixed. The sampled motion
	// must depend on the video latent, independently of its Qwen frames.
	clear(pack.videos[0].Latent)
	s.Condition = filepath.Join(dir, "zero.safetensors")
	if slices.Equal(with, draw("ablated")) {
		t.Fatal("sample ignored the reference video")
	}
}

// ComfyUI 892d255e7 MiniMaxH3VideoVAE.encode, PyTorch 2.14.1 CPU F32,
// avatar-ines frames 0..21. Frame 17 starts a new causal chunk.
func TestH3VideoDeviceEncoder(t *testing.T) {
	root, raw, want := recordedH3Video(t)
	input := make([]float32, len(raw))
	for i, v := range raw {
		input[i] = media.U8ToUnitF32(v)
	}
	pixels := testcheck.Must(media.InterleavedToPlanarRows(input, 1, 3))(t)
	start := driver.ProcessCurrentBytes()
	up, down := driver.ProcessTransferBytes()
	driver.ResetStagePeakBytes()
	begin := time.Now()
	got, shape, err := latentimage.H3Ref2VAVideoDevice(t.Context(), FL2VAVideoPath(root), pixels, 22, 64, 64)
	elapsed := time.Since(begin)
	peak := driver.StagePeakBytes() - start
	uploaded, downloaded := driver.ProcessTransferBytes()
	uploaded, downloaded = uploaded-up, downloaded-down
	t.Logf("encoder %s, peak device %d bytes, uploaded %d, downloaded %d", elapsed, peak, uploaded, downloaded)
	if end := driver.ProcessCurrentBytes(); end != start {
		t.Fatalf("device bytes before %d, after %d", start, end)
	}
	testcheck.NoError(t, err)
	// As for the still encoder, stay within the first GiB above the
	// resident weights even with two graphs. Only means return to the host.
	if peak == 0 || peak > 1<<30 || uploaded > 1<<30 || downloaded != uint64(len(want))*4 {
		t.Error("expected one resident encoder and only the posterior mean read back")
	}
	if !slices.Equal(shape, []int{24, 7, 4, 4}) || len(got) != len(want) {
		t.Fatalf("got %v (%d values), want [24 7 4 4] (%d values)", shape, len(got), len(want))
	}
	checkH3VideoMeans(t, got, want)
}
