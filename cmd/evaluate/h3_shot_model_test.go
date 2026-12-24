//go:build modeltest

package main

import (
	"fmt"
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
// 7.7, while a clip one frame late (0.6) stays inside it, which the decoder's own test holds.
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
// A pinned shot is 294 frames: 47,522 rows in its first pass, 92,840 in its refinement, 17 windows of the video
// decoder and 490 ticks of sound. It is drawn whole from its prompt as the short shot is and held to ComfyUI's
// recording of that length (ref2va-long's golden.py and shot.py), loosely: over that many rows a draw's own spread,
// not its kernel, sets how far it lands. One evaluation there (evals.py) puts the native answer 0.089 from
// comfy_kitchen's at the first level, where torch's sits 0.096, and at the last 0.019 from its routing without the
// extra tokens where the routing with them sits 0.034 (the audio, 0.013 against 0.012, tells nothing apart); no
// single step is held over the refinement's rows, whose routing the tail's 16,242 hold. Whole first passes at seeds
// 42, 43 and 44 (seeds.py) land, from ComfyUI's v14 draw: its sibling's audio at 0.38, 0.34 and 0.48 and a native
// one's from the same condition at 0.48, 0.36 and 0.36; video at 0.22, 0.16, 0.21 and 0.27, 0.12, 0.27; the decoded
// sound's levels at 0.28, 0.40, 0.90 and 0.55, 0.51, 0.44. So the pinned seed's sibling is the nearest of the three
// in its sound, and the native sound, a third quieter than ComfyUI's three at seed 42, is as loud as theirs at the
// other two.
// Measured when this was written, as multiples of the pinned sibling's distance: the native latents at 1.2 and 1.3
// in the first pass and 1.2 and 1.3 refined, the frames' blocks at 1.3 and the sound's levels at 2.0; a first pass
// from another seed at 2.0 and 3.1 and its sound at 4.9, the native refinement's audio saved in the first pass's
// place at 3.1, the sound half as loud at 2.6 and backwards at 3.2, red and blue exchanged at 3.4, a clip upside
// down at 7.9, backwards at 3.2 and 30 levels brighter at 2.9. The long shot's reach is 2.5 of that distance, inside
// what ComfyUI's own sibling takes from seed to seed (3.2 for the sound) and under those faults. It admits a
// mirrored clip (1.7), one a frame late (1.3, its sound 2.3), a sound one tick late or its channels exchanged (2.2),
// another seed's video and an unrefined latent (1.6 and 1.8). The short shot refuses the mirror (6.6) and, of its
// recording so changed, the late tick (3.4) and the exchange (2.5); the decoder's own test refuses the late frame,
// the other seed's audio that seed, and the refined latent's detail the last: unrefined it is 32% under the
// recording's, where the native holds 2% more and ComfyUI's sibling, the bar here, 6% more. The native decoders
// alone, given ComfyUI's latents of this length, put the frames' blocks at 0.06 of the sibling's distance and the
// sound's levels at 0.15.
// The receipt names what each part of a shot took: the long one's two samples 475 s of its 619 s, the card holding
// 43.4 GiB at most in the refinement, where ComfyUI's two passes take 121 s at 28.5 GiB. The host's peak moves with
// the collector's pace: 6.0, 7.1, 7.3 and 10.6 GiB over four runs of the one shot.
func TestMiniMaxH3Ref2VAParity(t *testing.T) {
	const drawReach, soundReach, frameReach, latentDetail, frameDetail, longReach = 4, 2, 3, 0.03, 0.15, 2.5
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	sample, recorded := filepath.Join(experiments, "h3-video", "ref2va-sample"), filepath.Join(experiments, "h3-video", "ref2va-v14")
	long := filepath.Join(experiments, "h3-video", "ref2va-long")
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
		filepath.Join(long, "first.safetensors"):                 "afd9e38bb3eba55c659bb807f42946476ef2e89b2e51aa1ddfa4aae540585081",
		filepath.Join(long, "sibling.safetensors"):               "5aad540e2837e10fedba0a342c3e70ffbf60c912ddbd7507fe2bd0f54a1d89fb",
		filepath.Join(long, "refined.safetensors"):               "2cc36522d46885e21edc6ab37370890d8830e37a1b7d7c1370cba6a117cc0f9b",
		filepath.Join(long, "sibling-refined.safetensors"):       "583bde1984d7479f78b0a52f81313d446885309b57de4482944e272fcd5a235e",
		filepath.Join(long, "recording.mp4"):                     "5c00654dd3361e7acc440e684cc17708c17a3d48dbf3a5ad6767b634443ee656",
		filepath.Join(long, "sibling.mp4"):                       "949a3fb16bf89363bd649ae3533c4a26baaed074ffd819420698e95be54055db",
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
		var size float64
		for i, v := range want[:min(len(got), len(want), len(own))] {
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
	const width, height, colours, block, tick = 1344, 768, 3, 32, 800
	// pooled sums each colour over the blocks of every frame.
	pooled := func(pixels []byte) []float32 {
		sums := make([]float32, len(pixels)/(height*width*colours)*(height/block)*(width/block)*colours)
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
	// The routed steps, from a 90-frame clip of ComfyUI's own noised again as a refinement's is: the pass's last three.
	// They come first, so a routing fault does not wait on the shots.
	routed := filepath.Join(t.TempDir(), "routed.safetensors")
	profile := latentvideo.Ref2VA()
	sigmas := profile.Sigmas[2:]
	testcheck.NoError(t, latentvideo.SampleRef2VA(t.Context(), filepath.Join(roots.References("bookstudio"), "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"), routed, latentvideo.Ref2VASample{
		Condition: filepath.Join(sample, "condition.safetensors"), Start: filepath.Join(recorded, "long-routed.safetensors"), Width: 960, Height: 544, Frames: 90,
		Steps: len(sigmas) - 1, Denoise: 1, Seed: 42 + profile.RefineSeed, Sigmas: sigmas}))
	gotVideo, gotAudio := read(routed, 27, 34, 60, 150)
	plainVideo, plainAudio := read(filepath.Join(recorded, "tail-routed-plain.safetensors"), 27, 34, 60, 150)
	extraVideo, extraAudio := read(filepath.Join(recorded, "tail-routed.safetensors"), 27, 34, 60, 150)
	for _, stream := range []struct {
		name               string
		got, plain, tokens []float32
	}{{"routed tail video", gotVideo, plainVideo, extraVideo}, {"routed tail audio", gotAudio, plainAudio, extraAudio}} {
		if native, comfy := distances(stream.name, stream.got, stream.plain, stream.tokens); !(native <= comfy) {
			t.Fatalf("%s sits further from comfy_kitchen's routing than its routing with extra tokens does", stream.name)
		}
	}

	// Each shot is drawn from its prompt and held to ComfyUI's recording of its length: the short one by its own
	// reaches and its detail, the long one by its reach and its refined latent's detail within the sibling's.
	for _, shot := range []struct {
		name, recorded, first, refined    string
		frames                            int
		latents, ticks                    uint64
		drawReach, frameReach, soundReach float64
		detailed                          bool
	}{
		{"", recorded, "golden.safetensors", "golden-refined.safetensors", 22, 7, 37, drawReach, frameReach, soundReach, true},
		{"long ", long, "first.safetensors", "refined.safetensors", 294, 87, 490, longReach, longReach, longReach, false},
	} {
		out := filepath.Join(t.TempDir(), "shot")
		testcheck.NoError(t, runEvaluationCommand("-render-ref2va", "The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",
			"-model-path", roots.References("bookstudio"), "-media-out", out, "-ref-image", pictures[0], "-ref-image", pictures[1], "-ref-audio", filepath.Join(sample, "bell.wav"),
			"-seed", "42", "-render-set", fmt.Sprintf("width=960,height=544,frames=%d,refine_width=1344,refine_height=768", shot.frames)))
		var receipt struct {
			Stages   []processmeasure.Part `json:"stages"`
			Resident uint64                `json:"peak_resident_bytes"`
		}
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(out, "shot.json"), &receipt))
		var parts []string
		for _, part := range receipt.Stages {
			parts = append(parts, part.Name)
			t.Logf("%s%s: %.1f s, %.2f GiB of the card at most", shot.name, part.Name, part.Wall.Seconds(), float64(part.PeakDeviceBytes)/(1<<30))
		}
		t.Logf("%sshot: %.2f GiB of host memory at most", shot.name, float64(receipt.Resident)/(1<<30))
		if !slices.Equal(parts, []string{"pass-one condition", "pass-one sample", "upscale", "refine condition", "refine sample", "decode"}) || receipt.Resident == 0 ||
			slices.ContainsFunc(receipt.Stages, func(part processmeasure.Part) bool { return part.Wall <= 0 || part.PeakDeviceBytes == 0 }) {
			t.Fatalf("%sshot's receipt does not name what each of its parts took", shot.name)
		}
		for _, pass := range []struct {
			name, native, comfy, sibling string
			height, width                uint64
		}{
			{"first pass", filepath.Join(out, "pass-one", "clip.safetensors"), filepath.Join(shot.recorded, shot.first), filepath.Join(shot.recorded, "sibling.safetensors"), 34, 60},
			{"refinement", filepath.Join(out, "refine", "clip.safetensors"), filepath.Join(shot.recorded, shot.refined), filepath.Join(shot.recorded, "sibling-refined.safetensors"), 48, 84},
		} {
			video, audio := read(pass.native, shot.latents, pass.height, pass.width, shot.ticks)
			wantVideo, wantAudio := read(pass.comfy, shot.latents, pass.height, pass.width, shot.ticks)
			ownVideo, ownAudio := read(pass.sibling, shot.latents, pass.height, pass.width, shot.ticks)
			apart(shot.name+pass.name+" video", video, wantVideo, ownVideo, shot.drawReach)
			apart(shot.name+pass.name+" audio", audio, wantAudio, ownAudio, shot.drawReach)
			if pass.height == 48 {
				energy := func(clip []float32) float64 {
					return detail(func(i int) float64 { return float64(clip[i]) }, len(clip), int(pass.height), int(pass.width), 1)
				}
				reach := latentDetail
				if !shot.detailed {
					reach = math.Abs(energy(ownVideo)/energy(wantVideo) - 1)
				}
				detailed(shot.name+"refined latent", energy(video), energy(wantVideo), reach)
			}
		}
		// frames are a clip's pooled blocks and, for a shot held by it, its detail: one clip's pixels are held at a time.
		frames := func(path string) (sums []float32, detail float64) {
			pixels := decode(path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24")
			if len(pixels) != shot.frames*height*width*colours {
				t.Fatalf("%s decodes to %d bytes, not %d frames of %dx%d", path, len(pixels), shot.frames, width, height)
			}
			if shot.detailed {
				detail = energy(pixels)
			}
			return pooled(pixels), detail
		}
		native, nativeDetail := frames(filepath.Join(out, "clip.mp4"))
		comfy, comfyDetail := frames(filepath.Join(shot.recorded, "recording.mp4"))
		own, _ := frames(filepath.Join(shot.recorded, "sibling.mp4"))
		if shot.detailed {
			detailed("saved frames", nativeDetail, comfyDetail, frameDetail)
		}
		apart(shot.name+"saved frames", native, comfy, own, shot.frameReach)
		apart(shot.name+"saved sound", level(filepath.Join(out, "clip.mp4")), level(filepath.Join(shot.recorded, "recording.mp4")), level(filepath.Join(shot.recorded, "sibling.mp4")), shot.soundReach)
	}

}
