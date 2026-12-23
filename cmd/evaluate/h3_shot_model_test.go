//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's recording of BookStudio's two-pass Ref2VA graph on PRISM (golden.py beside the fixtures): a
// 960x544 pass of 22 frames from seed 42, the latent upscaler to 1344x768, four refinement steps at 0.45 from seed
// 819, and the refined video saved with the first pass's audio. The int8 projections quantize what they read, so a
// difference below one BF16 rounding grows through the fifty blocks and ComfyUI's own draw moves when torch attends
// with its memory-efficient kernel in place of its flash kernel: that sibling draw is the scale a native value is
// held to. What a draw keeps from one kernel to the other is the energy of its neighbouring differences and its
// colours averaged over blocks of 32 pixels, so the refinement is held to the first and the saved frames to both;
// the frames' own pixels tell nothing apart at this scale.
// Measured when this was written, as multiples of the sibling's distance: both passes' latents at up to 1.6, a
// reference picture on the video clock at 9.7, an audio stream at the video shift at 18, a refinement from the first
// pass's seed at 9.7, the saved waveform at 1.3 and the refined clip's own audio saved in its place at 2.9. The
// refined latent's energy sat 0.4% from ComfyUI's, the sibling's 0.3%, three refinement steps 6.5% and no refinement
// 34%; the saved frames' 3.3%, 1.0% and, unrefined, 40%, and against their pixels unrefined frames sat at 1.1
// siblings and frames one late at 1.1, beside the native clip's 0.9. Averaged over blocks the sibling sits 2.5% from
// the recording (SQA-996): the native clip at 0.9 of that, red and blue exchanged at 9.9, a clip upside down at 22,
// mirrored at 5.3, played backwards at 4.1 and 30 levels brighter at 8.1, while an unrefined clip (1.3) and one a
// frame late (1.2) stay inside it, which the energy and the decoder's own test hold.
func TestMiniMaxH3Ref2VAParity(t *testing.T) {
	const drawReach, soundReach, frameReach, latentDetail, frameDetail = 4, 2, 3, 0.03, 0.15
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	sample, recorded := filepath.Join(experiments, "h3-video", "ref2va-sample"), filepath.Join(experiments, "h3-video", "ref2va-two-pass")
	pictures := []string{filepath.Join(experiments, "h3-still", "red", "output.png"), filepath.Join(experiments, "h3-still", "separate-seed", "output.png")}
	for path, digest := range map[string]string{
		pictures[0]:                       "fa55ce4ab82386be44557f42dec440596f28dcc4a047cda81e0b32305d82e684",
		pictures[1]:                       "a2d9a13bc944dbf6c25f93cf414eb1c8db647edc028a58850663af26cc1350ba",
		filepath.Join(sample, "bell.wav"): "2183f7dfd7ef3ab59a986fed7a77780b86265eb21932b696e7351d0728d20720",
		filepath.Join(sample, "golden.safetensors"):            "80b04af2c9d59d48b24ce99f20e8f58682b698bb885b2f5f2d2d7fb30d85a516",
		filepath.Join(sample, "sibling.safetensors"):           "54f626559f8cef859ff43e03b1ef6cfd85d2cc794e371940a1ca2355d8d649ed",
		filepath.Join(recorded, "refined.safetensors"):         "9da821a8bb80ea76baf4717c6ab00d0285ba90371b86b5f2135e02305bc1ad2c",
		filepath.Join(recorded, "sibling-refined.safetensors"): "dcf5432eb9721b97238d86335aaa3407e94912e83a52de1631eae41069d56f9f",
		filepath.Join(recorded, "recording.mp4"):               "b2d37e5662129fa87c7bb9d1ccd097462af9a7c1a463e5b7a04befd9e9370b90",
		filepath.Join(recorded, "sibling.mp4"):                 "74e4cf1efff6afec99a1d5d5d17fa854aba1d229480ff9e43b2783f54ed5cd36",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
	// The verb remembers what it identified in the store, so it runs against one of the test's own.
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	out := filepath.Join(t.TempDir(), "shot")
	testcheck.NoError(t, runEvaluationCommand("-render-ref2va", "The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",
		"-model-path", roots.References("bookstudio"), "-media-out", out, "-ref-image", pictures[0], "-ref-image", pictures[1], "-ref-audio", filepath.Join(sample, "bell.wav"),
		"-seed", "42", "-render-set", "width=960,height=544,frames=22,refine_width=1344,refine_height=768"))

	apart := func(what string, got, want, own []float32, reach float64) {
		t.Helper()
		var native, comfy, size float64
		for i, v := range want[:min(len(got), len(want), len(own))] {
			d, s := float64(got[i])-float64(v), float64(own[i])-float64(v)
			native, comfy, size = native+d*d, comfy+s*s, size+float64(v)*float64(v)
		}
		t.Logf("%s: native %.4f of the recording, ComfyUI's other kernel %.4f", what, math.Sqrt(native/size), math.Sqrt(comfy/size))
		if !(native <= reach*reach*comfy) {
			t.Fatalf("%s diverged from ComfyUI's recording", what)
		}
	}
	// detail sums the squared differences between neighbours along each row and column of a stack of pictures whose
	// rows hold row values, a pixel's step apart.
	detail := func(at func(int) float64, values, rows, row, step int) (energy float64) {
		for i := range values {
			if i%row+step < row {
				d := at(i+step) - at(i)
				energy += d * d
			}
			if i/row%rows+1 < rows {
				d := at(i+row) - at(i)
				energy += d * d
			}
		}
		return energy
	}
	detailed := func(what string, native, comfy, reach float64) {
		t.Helper()
		t.Logf("%s: native detail %.4f of the recording's", what, native/comfy)
		if !(math.Abs(native/comfy-1) <= reach) {
			t.Fatalf("%s holds other detail than ComfyUI's recording", what)
		}
	}
	read := func(path string, height, width uint64) (video, audio []float32) {
		source := testcheck.Must(safetensors.OpenFile(path))(t)
		defer func() { testcheck.NoError(t, source.Close()) }()
		v, a := source.Tensors["video"], source.Tensors["audio"]
		if len(source.Tensors) != 2 || v.DType != "F32" || a.DType != "F32" || !slices.Equal(v.Shape, []uint64{1, 24, 7, height, width}) || !slices.Equal(a.Shape, []uint64{1, 32, 2, 37}) {
			t.Fatalf("%s changed shape or precision", path)
		}
		return testcheck.Must(safetensors.ReadF32(v))(t), testcheck.Must(safetensors.ReadF32(a))(t)
	}
	for _, pass := range []struct {
		name, native, comfy, sibling string
		height, width                uint64
	}{
		{"first pass", filepath.Join(out, "pass-one", "clip.safetensors"), filepath.Join(sample, "golden.safetensors"), filepath.Join(sample, "sibling.safetensors"), 34, 60},
		{"refinement", filepath.Join(out, "refine", "clip.safetensors"), filepath.Join(recorded, "refined.safetensors"), filepath.Join(recorded, "sibling-refined.safetensors"), 48, 84},
	} {
		video, audio := read(pass.native, pass.height, pass.width)
		wantVideo, wantAudio := read(pass.comfy, pass.height, pass.width)
		ownVideo, ownAudio := read(pass.sibling, pass.height, pass.width)
		apart(pass.name+" video", video, wantVideo, ownVideo, drawReach)
		apart(pass.name+" audio", audio, wantAudio, ownAudio, drawReach)
		if pass.height == 48 {
			energy := func(clip []float32) float64 {
				return detail(func(i int) float64 { return float64(clip[i]) }, len(clip), int(pass.height), int(pass.width), 1)
			}
			detailed("refined latent", energy(video), energy(wantVideo), latentDetail)
		}
	}

	tool := testcheck.Must(media.FFmpeg())(t)
	decode := func(path string, stream ...string) []byte {
		arguments := append([]string{"-nostdin", "-v", "error", "-threads", "1", "-i", path}, stream...)
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append(arguments, "pipe:1")}))(t)
	}
	const width, height, frames, colours, block = 1344, 768, 22, 3, 32
	video := func(path string) []byte {
		pixels := decode(path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24")
		if len(pixels) != frames*height*width*colours {
			t.Fatalf("%s decodes to %d bytes, not %d frames of %dx%d", path, len(pixels), frames, width, height)
		}
		return pixels
	}
	energy := func(pixels []byte) float64 {
		return detail(func(i int) float64 { return float64(pixels[i]) }, len(pixels), height, width*colours, colours)
	}
	// pooled sums each colour over the blocks of every frame.
	pooled := func(pixels []byte) []float32 {
		sums := make([]float32, frames*(height/block)*(width/block)*colours)
		for i, level := range pixels {
			pixel := i / colours
			x, y, frame := pixel%width, pixel/width%height, pixel/(width*height)
			sums[((frame*(height/block)+y/block)*(width/block)+x/block)*colours+i%colours] += float32(level)
		}
		return sums
	}
	native, comfy := video(filepath.Join(out, "clip.mp4")), video(filepath.Join(recorded, "recording.mp4"))
	detailed("saved frames", energy(native), energy(comfy), frameDetail)
	apart("saved frames", pooled(native), pooled(comfy), pooled(video(filepath.Join(recorded, "sibling.mp4"))), frameReach)
	sound := func(path string) []float32 {
		return testcheck.Must(media.DecodeFloat32LE(decode(path, "-map", "0:a:0", "-ac", "2", "-ar", "32000", "-f", "f32le")))(t)
	}
	apart("saved waveform", sound(filepath.Join(out, "clip.mp4")), sound(filepath.Join(recorded, "recording.mp4")), sound(filepath.Join(recorded, "sibling.mp4")), soundReach)
}
