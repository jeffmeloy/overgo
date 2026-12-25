//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's recording of BookStudio v14's two-pass Ref2VA graph on PRISM (golden.py beside the fixtures):
// a 960x544 pass of 22 frames from seed 42 down SGUN's five levels, the latent upscaler to 1344x768, three refinement
// steps at 0.45 from seed 819, each stepped by er_sde, and the refined video saved with the first pass's audio. The
// graph attends with comfy_kitchen's int8 kernel, and ComfyUI's own draw moves when torch attends in its place: that
// sibling draw is the scale a native value is held to. What a draw keeps from one kernel to the other is the energy
// of its neighbouring differences, its colours averaged over blocks of 32 pixels and its sound's level over each
// audio latent tick, so the refinement is held to the first, the saved frames to the first two and the saved sound
// to the last; the frames' own pixels and the waveform's own samples tell nothing apart at this scale.
// Measured when this was written, as multiples of the sibling's distance: both passes' latents at up to 0.9, a first
// pass from another seed at 7.2, a refinement from the first pass's seed at 4.4, no refinement at 4.6, the saved
// sound at 0.6 and the refined clip's own audio saved in its place at 4.6, where its samples sat at 1.6 beside the
// native clip's 1.0. The refined latent's energy sat within 0.01% of ComfyUI's, two refinement steps 9% under it,
// four 9% over and no refinement 26% under; the saved frames' 3.8%, the sibling's 1.6%, two steps 22% and, unrefined,
// 37%. Averaged over blocks the sibling sits 2.5% from the recording: the native clip at 0.6 of that, red and blue
// exchanged at 9.9, a clip upside down at 22, mirrored at 6.6, played backwards at 3.7 and 30 levels brighter at
// 7.7, while a clip one frame late (0.6) stays inside it, which the decoder's own test holds. The recording's own
// sound a tick late sits at 3.4 of its sibling's distance and with its channels exchanged at 2.5, past the sound's 2.
// The shot's receipt names what each of its six parts took in time and card memory, and the test reads it back.
// A shot this short stays under the 12,288 rows the transformer routes its attention from, so the routed steps are
// held on a 90-frame clip of 16,242: the pass's last three steps from ComfyUI's own clip noised to 0.9234 as a
// refinement's is, where the clip pins the answer and ComfyUI's two dense kernels sit 0.06 apart. comfy_kitchen's
// routing is recorded with the node's extra tokens, as v14 sets them, and without, as Overgo routes
// (internal/latentimage's h3RoutedRows): the native tail must sit nearer the second than the first does. Measured
// as multiples of that distance, video and audio: the native tail at 0.67 and 0.70, attention left dense at 1.39 and
// 0.96, a threshold of 1.6 at 1.06 and 0.80, no sink keys at 1.18 and 2.40, no sink rows for the audio at 0.67 and
// 1.41, and the sampler's noise from another seed at 1.62 and 2.27. A threshold of 1.0 (0.94, 0.78) and ER-SDE at
// its first order (0.67, 0.69) stay inside it: the kernel's and the solver's own tests hold those
// (TestExecutorFlashAttentionMatchesReference, TestERSDEDrawsNoiseAsTorchDoes).
// A pinned shot is 294 frames, and its refinement canvas at 1344x768 is 92,840 rows, which the card refused before a
// block's feed-forward half took its rows in runs. It is held the same way, by the pass's last step from ComfyUI's
// refined clip (ref2va-long's step.py): its video alone, at 0.58 of that distance, since the shot keeps the first
// pass's audio and one step's audio moves less with the extra tokens (0.011) than the two kernels differ. A run reading
// another run's rows puts the 90-frame tail, two runs long, at 6.9. The long step's distance is 0.030 of its clip, and
// comfy_kitchen's own step damaged beyond the 27 latent frames the tail reaches lies far outside it (ref2va-long's
// reach.py): its last 20 of 87 latent frames frozen at 7.6, the last 9 repeating the 9 before at 5.3, the last 6 empty
// at 8.9, and all after the 30th shifted 32 pixels at 14.2 or mirrored at 15.5, where the clip left as it was before
// the step sits at 3.0. A whole 294-frame draw from the prompt, held to ComfyUI's recording of that length, refuses
// none of those five: over 47,522 and 92,840 rows a draw's own spread, not its kernel, sets how far it lands. At a
// reach of 2.5 times the distance between ComfyUI's two draws, 0.62 of the refined latent, the native refinement (1.2)
// passes with each of them (1.4, 1.3, 1.6, 1.8 and 1.8), and its saved frames (1.3) with the last 68 frozen (1.5),
// mirrored from frame 100 (1.6) or shifted (1.8). So that draw is not repeated here, and this test draws no first pass
// and decodes no clip of that length: what one draw measured is kept in the data root under
// experiments/h3-video/ref2va-long/native (shot/shot.json's receipt and measured.log), and the host's peak moved with
// the collector's pace, 6.0, 7.1, 7.3 and 10.6 GiB over four runs of the one shot.
func TestMiniMaxH3Ref2VAParity(t *testing.T) {
	const drawReach, soundReach, frameReach, latentDetail, frameDetail = 4, 2, 3, 0.03, 0.15
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	sample, recorded := filepath.Join(experiments, "h3-video", "ref2va-sample"), filepath.Join(experiments, "h3-video", "ref2va-v14")
	long, wide := filepath.Join(experiments, "h3-video", "ref2va-long"), filepath.Join(experiments, "h3-video", "ref2va-two-pass", "wide.safetensors")
	pictures := []string{filepath.Join(experiments, "h3-still", "red", "output.png"), filepath.Join(experiments, "h3-still", "separate-seed", "output.png")}
	for path, digest := range map[string]string{
		pictures[0]:                       "fa55ce4ab82386be44557f42dec440596f28dcc4a047cda81e0b32305d82e684",
		pictures[1]:                       "a2d9a13bc944dbf6c25f93cf414eb1c8db647edc028a58850663af26cc1350ba",
		filepath.Join(sample, "bell.wav"): "2183f7dfd7ef3ab59a986fed7a77780b86265eb21932b696e7351d0728d20720",
		filepath.Join(sample, "condition.safetensors"):           "d3eacdc2cbd7faff095a8f13ea5afa93eb31b091f45eca89c8cc2f8ae848a36d",
		filepath.Join(recorded, "golden.safetensors"):            "b76c34ba048ef3260d920e8361275186c62033858f867bc465e4f33b15deb8d1",
		filepath.Join(recorded, "sibling.safetensors"):           "1ad5aedebe937fb7e267f3b9555fb5792776c28d086d204e9f02862af5980e9d",
		filepath.Join(recorded, "golden-refined.safetensors"):    "cd26a314aa1ced3ecf7068f6119d2998f4dc8d9864b2636c62628326e352417f",
		filepath.Join(recorded, "sibling-refined.safetensors"):   "643bed51373971e3c8eadfd4177b626344d9513f108d822c0130284ebad85bbe",
		filepath.Join(recorded, "recording.mp4"):                 "fdefcfaf5729b718feb924a74f8a214167055c36d0b33a926d487dbb24643ef1",
		filepath.Join(recorded, "sibling.mp4"):                   "506fda24829f3ebeeeaf5c774d114d27b15483e8a7186aaadd58746544d46827",
		filepath.Join(recorded, "long-routed.safetensors"):       "2324a6c97a410670bed9938e0bfe82ac28ea51785cc8dea5a7529a74d558292c",
		filepath.Join(recorded, "tail-routed.safetensors"):       "af290a33d305964e6656715baa95a079ef7d2ff5c156fd2cd263ed12619b654c",
		filepath.Join(recorded, "tail-routed-plain.safetensors"): "905927620168b1ff4ae3bd620b014879e859dc0cc00214e6d3bd9bffc86bb76f",
		wide: "bd9c66916713018f5424328460c7516a7b30cbafcdb2368480aa3438f126b8d0",
		filepath.Join(long, "refined.safetensors"):           "2cc36522d46885e21edc6ab37370890d8830e37a1b7d7c1370cba6a117cc0f9b",
		filepath.Join(long, "step-routed.safetensors"):       "3951684115039f1fbb36108496a28c16ef422e3fa3caef58e2ce9adb3840bd1d",
		filepath.Join(long, "step-routed-plain.safetensors"): "88039c043beddab883330b891f8db509a26d46b293d1dcfc4d407ff8914fa6ea",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
	// The verb remembers what it identified in the store, so it runs against one of the test's own.
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))

	// distances are a native value's and ComfyUI's other value's squared distances from a recording.
	distances := func(what string, got, want, own []float32) (native, comfy float64) {
		if len(got) != len(want) || len(own) != len(want) {
			t.Fatalf("%s: %d native values and %d of ComfyUI's other against the recording's %d", what, len(got), len(own), len(want))
		}
		var size float64
		for i, v := range want {
			d, s := float64(got[i])-float64(v), float64(own[i])-float64(v)
			native, comfy, size = native+d*d, comfy+s*s, size+float64(v)*float64(v)
		}
		t.Logf("%s: native %.4f of the recording, ComfyUI's other %.4f", what, math.Sqrt(native/size), math.Sqrt(comfy/size))
		return native, comfy
	}
	apart := func(what string, got, want, own []float32, reach float64) {
		t.Helper()
		if native, comfy := distances(what, got, want, own); !(native <= reach*reach*comfy) {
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
	read := func(path string, frames, height, width, ticks uint64) (video, audio []float32) {
		source := testcheck.Must(safetensors.OpenFile(path))(t)
		defer func() { testcheck.NoError(t, source.Close()) }()
		v, a := source.Tensors["video"], source.Tensors["audio"]
		if len(source.Tensors) != 2 || v.DType != "F32" || a.DType != "F32" || !slices.Equal(v.Shape, []uint64{1, 24, frames, height, width}) || !slices.Equal(a.Shape, []uint64{1, 32, 2, ticks}) {
			t.Fatalf("%s changed shape or precision", path)
		}
		return testcheck.Must(safetensors.ReadF32(v))(t), testcheck.Must(safetensors.ReadF32(a))(t)
	}
	tool := testcheck.Must(media.FFmpeg())(t)
	decode := func(path string, stream ...string) []byte {
		arguments := append([]string{"-nostdin", "-v", "error", "-threads", "1", "-i", path}, stream...)
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append(arguments, "pipe:1")}))(t)
	}
	const width, height, frames, colours, block, tick = 1344, 768, 22, 3, 32, 800
	video := func(path string) []byte {
		pixels := decode(path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24")
		if len(pixels) != frames*height*width*colours {
			t.Fatalf("%s decodes to %d bytes, not %d frames of %dx%d", path, len(pixels), frames, width, height)
		}
		return pixels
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
	energy := func(pixels []byte) float64 {
		return detail(func(i int) float64 { return float64(pixels[i]) }, len(pixels), height, width*colours, colours)
	}
	// level is a waveform's energy in each audio latent tick of each channel, 800 samples at 32 kHz, as its root.
	level := func(path string) []float32 {
		wave := testcheck.Must(media.DecodeFloat32LE(decode(path, "-map", "0:a:0", "-ac", "2", "-ar", "32000", "-f", "f32le")))(t)
		levels := make([]float32, (len(wave)/2+tick-1)/tick*2)
		for i, v := range wave {
			levels[i/2/tick*2+i%2] += v * v
		}
		for i, v := range levels {
			levels[i] = float32(math.Sqrt(float64(v)))
		}
		return levels
	}
	// The routed steps, each from a clip of ComfyUI's own noised again as a refinement's is: the pass's last three over
	// 90 frames, and its last over a pinned shot's refinement canvas, whose audio the shot does not keep. They come
	// first, so a routing fault does not wait on the shot.
	profile := latentvideo.Ref2VA()
	for _, clip := range []struct {
		name, condition, start, plain, tokens string
		width, height, frames                 int
		sigmas                                []float32
		shape                                 [4]uint64
		// kept counts the streams the shot keeps from this canvas: the video, and the first canvas's audio.
		kept int
	}{
		{"routed tail", filepath.Join(sample, "condition.safetensors"), filepath.Join(recorded, "long-routed.safetensors"),
			filepath.Join(recorded, "tail-routed-plain.safetensors"), filepath.Join(recorded, "tail-routed.safetensors"), 960, 544, 90, profile.Sigmas[2:], [4]uint64{27, 34, 60, 150}, 2},
		{"long step", wide, filepath.Join(long, "refined.safetensors"),
			filepath.Join(long, "step-routed-plain.safetensors"), filepath.Join(long, "step-routed.safetensors"), 1344, 768, 294, profile.Sigmas[4:], [4]uint64{87, 48, 84, 490}, 1},
	} {
		routed := filepath.Join(t.TempDir(), "routed.safetensors")
		testcheck.NoError(t, latentvideo.SampleRef2VA(t.Context(), filepath.Join(roots.References("bookstudio"), "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"), routed, latentvideo.Ref2VASample{
			Condition: clip.condition, Start: clip.start, Width: clip.width, Height: clip.height, Frames: clip.frames,
			Steps: len(clip.sigmas) - 1, Denoise: 1, Seed: 42 + profile.RefineSeed, Sigmas: clip.sigmas}))
		gotVideo, gotAudio := read(routed, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		plainVideo, plainAudio := read(clip.plain, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		extraVideo, extraAudio := read(clip.tokens, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		streams := []struct {
			name               string
			got, plain, tokens []float32
		}{{clip.name + " video", gotVideo, plainVideo, extraVideo}, {clip.name + " audio", gotAudio, plainAudio, extraAudio}}
		for _, stream := range streams[:clip.kept] {
			if native, comfy := distances(stream.name, stream.got, stream.plain, stream.tokens); !(native <= comfy) {
				t.Fatalf("%s sits further from comfy_kitchen's routing than its routing with extra tokens does", stream.name)
			}
		}
	}

	// The shot is drawn from its prompt and held to ComfyUI's recording of its length.
	out := filepath.Join(t.TempDir(), "shot")
	testcheck.NoError(t, runEvaluationCommand("-render-ref2va", "The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",
		"-model-path", roots.References("bookstudio"), "-media-out", out, "-ref-image", pictures[0], "-ref-image", pictures[1], "-ref-audio", filepath.Join(sample, "bell.wav"),
		"-seed", "42", "-render-set", "width=960,height=544,frames=22,refine_width=1344,refine_height=768"))
	var receipt struct {
		Stages   []processmeasure.Part `json:"stages"`
		Resident uint64                `json:"peak_resident_bytes"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(out, "shot.json"), &receipt))
	var parts []string
	for _, part := range receipt.Stages {
		parts = append(parts, part.Name)
		t.Logf("%s: %.1f s, %.2f GiB of the card at most", part.Name, part.Wall.Seconds(), float64(part.PeakDeviceBytes)/(1<<30))
	}
	t.Logf("shot: %.2f GiB of host memory at most", float64(receipt.Resident)/(1<<30))
	if !slices.Equal(parts, []string{"pass-one condition", "pass-one sample", "upscale", "refine condition", "refine sample", "decode"}) || receipt.Resident == 0 ||
		slices.ContainsFunc(receipt.Stages, func(part processmeasure.Part) bool { return part.Wall <= 0 || part.PeakDeviceBytes == 0 }) {
		t.Fatal("shot's receipt does not name what each of its parts took")
	}
	for _, pass := range []struct {
		name, native, comfy, sibling string
		height, width                uint64
	}{
		{"first pass", filepath.Join(out, "pass-one", "clip.safetensors"), filepath.Join(recorded, "golden.safetensors"), filepath.Join(recorded, "sibling.safetensors"), 34, 60},
		{"refinement", filepath.Join(out, "refine", "clip.safetensors"), filepath.Join(recorded, "golden-refined.safetensors"), filepath.Join(recorded, "sibling-refined.safetensors"), 48, 84},
	} {
		video, audio := read(pass.native, 7, pass.height, pass.width, 37)
		wantVideo, wantAudio := read(pass.comfy, 7, pass.height, pass.width, 37)
		ownVideo, ownAudio := read(pass.sibling, 7, pass.height, pass.width, 37)
		apart(pass.name+" video", video, wantVideo, ownVideo, drawReach)
		apart(pass.name+" audio", audio, wantAudio, ownAudio, drawReach)
		if pass.height == 48 {
			energy := func(clip []float32) float64 {
				return detail(func(i int) float64 { return float64(clip[i]) }, len(clip), int(pass.height), int(pass.width), 1)
			}
			detailed("refined latent", energy(video), energy(wantVideo), latentDetail)
		}
	}
	native, comfy := video(filepath.Join(out, "clip.mp4")), video(filepath.Join(recorded, "recording.mp4"))
	detailed("saved frames", energy(native), energy(comfy), frameDetail)
	apart("saved frames", pooled(native), pooled(comfy), pooled(video(filepath.Join(recorded, "sibling.mp4"))), frameReach)
	apart("saved sound", level(filepath.Join(out, "clip.mp4")), level(filepath.Join(recorded, "recording.mp4")), level(filepath.Join(recorded, "sibling.mp4")), soundReach)
}
