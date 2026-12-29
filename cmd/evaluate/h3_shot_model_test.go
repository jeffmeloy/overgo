//go:build modeltest

package main

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediatest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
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
	const soundReach, frameReach, latentDetail, frameDetail = 2, 3, 0.03, 0.15
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	sample, recorded := filepath.Join(experiments, "h3-video", "ref2va-sample"), filepath.Join(experiments, "h3-video", "ref2va-v14")
	long, wide := filepath.Join(experiments, "h3-video", "ref2va-long"), filepath.Join(experiments, "h3-video", "ref2va-two-pass", "wide.safetensors")
	pinShotFixtures(t, map[string]string{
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
	})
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
		gotVideo, gotAudio := readShotClip(t, routed, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		plainVideo, plainAudio := readShotClip(t, clip.plain, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		extraVideo, extraAudio := readShotClip(t, clip.tokens, clip.shape[0], clip.shape[1], clip.shape[2], clip.shape[3])
		streams := []struct {
			name               string
			got, plain, tokens []float32
		}{{clip.name + " video", gotVideo, plainVideo, extraVideo}, {clip.name + " audio", gotAudio, plainAudio, extraAudio}}
		for _, stream := range streams[:clip.kept] {
			if native, comfy, _ := shotDistances(t, stream.name, stream.got, stream.plain, stream.tokens); !(native <= comfy) {
				t.Fatalf("%s sits further from comfy_kitchen's routing than its routing with extra tokens does", stream.name)
			}
		}
	}

	// The shot is drawn from its prompt and held to ComfyUI's recording of its length.
	out, receipt := drawRef2VASample(t, roots, "-seed", "42", "-render-set", "width=960,height=544,frames=22,refine_width=1344,refine_height=768")
	// The first pass encodes both canvases. Refinement writes the cached
	// condition on the host after the upscaler has released the card.
	names := []string{"pass-one condition", "pass-one sample", "upscale", "refine condition", "refine sample", "decode"}
	if len(receipt.Stages) != len(names) || receipt.Resident == 0 {
		t.Fatalf("incomplete shot receipt %+v", receipt)
	}
	for i, part := range receipt.Stages {
		device := names[i] != "refine condition"
		if part.Name != names[i] || part.Times != 1 || part.Wall <= 0 || (part.PeakDeviceBytes > 0) != device {
			t.Fatalf("want a single timed %q stage with device use %t, got %+v", names[i], device, part)
		}
	}
	for _, pass := range []struct {
		name, native, comfy, sibling string
		height, width                uint64
	}{
		{"first pass", filepath.Join(out, "pass-one", "clip.safetensors"), filepath.Join(recorded, "golden.safetensors"), filepath.Join(recorded, "sibling.safetensors"), 34, 60},
		{"refinement", filepath.Join(out, "refine", "clip.safetensors"), filepath.Join(recorded, "golden-refined.safetensors"), filepath.Join(recorded, "sibling-refined.safetensors"), 48, 84},
	} {
		video, audio := readShotClip(t, pass.native, 7, pass.height, pass.width, 37)
		wantVideo, wantAudio := readShotClip(t, pass.comfy, 7, pass.height, pass.width, 37)
		ownVideo, ownAudio := readShotClip(t, pass.sibling, 7, pass.height, pass.width, 37)
		shotApart(t, pass.name+" video", video, wantVideo, ownVideo, shotDrawReach)
		shotApart(t, pass.name+" audio", audio, wantAudio, ownAudio, shotDrawReach)
		if pass.height == 48 {
			energy := func(clip []float32) float64 {
				return detail(func(i int) float64 { return float64(clip[i]) }, len(clip), int(pass.height), int(pass.width), 1)
			}
			detailed("refined latent", energy(video), energy(wantVideo), latentDetail)
		}
	}
	native, comfy := video(filepath.Join(out, "clip.mp4")), video(filepath.Join(recorded, "recording.mp4"))
	detailed("saved frames", energy(native), energy(comfy), frameDetail)
	shotApart(t, "saved frames", pooled(native), pooled(comfy), pooled(video(filepath.Join(recorded, "sibling.mp4"))), frameReach)
	shotApart(t, "saved sound", level(filepath.Join(out, "clip.mp4")), level(filepath.Join(recorded, "recording.mp4")), level(filepath.Join(recorded, "sibling.mp4")), soundReach)
}

// ComfyUI 892d255e7's recording of a continued hop as BookStudio v14 chains them (experiments/h3-video/ref2va-guide's
// golden.py): ref2va-sample's condition, SGUN b4330fd's continuation guide of a staged hop's tail (tail-sh01) with
// 22 frames of context, a 39-frame first pass from seed 7034, the drift correction toward that hop's numbers
// (drift-sh01.json), the saved tail, and the refinement with no guide, each attending through comfy_kitchen's int8
// kernel and again through torch's (the sibling). The guide enters the network as rows ahead of the references, which
// one model call at the first level shows: the native velocity at ComfyUI's first input against its recording. The
// continued shot through the verb then lands within its sibling's spread on both passes, and the tail it saves holds
// the first pass's last 12 latents and 65 ticks with SGUN's metadata. A 12-latent clip leaves a drift body shorter
// than three latents, so the correction keeps the clip as it is, as ComfyUI's did; TestRef2VADriftAndTailAgainstComfy
// holds the correction itself. The refinement's sibling attends densely where the refinement is routed and lies 0.36 of
// the recording from it, so four times that is a bar zeros meet; the refinement is held to root two of it, two
// independent arithmetics' distance. Measured as multiples of the sibling's distance, video and audio: the native
// refinement at 0.78 and 0.82, no refinement at 1.55 and 3.67, a refinement from the first pass's seed at 1.63 and
// 4.19. Limits: a draw is chaotic, so landing in the spread says nothing of the seam's quality; and the 362-frame hop,
// routed with the guide rows among the sinks, is not recorded.
func TestMiniMaxH3GuidedShot(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "ref2va-guide")
	in := func(name string) string { return filepath.Join(dir, name) }
	pinShotFixtures(t, map[string]string{
		in("condition.safetensors"):       "d3eacdc2cbd7faff095a8f13ea5afa93eb31b091f45eca89c8cc2f8ae848a36d",
		in("tail-sh01.h3latent"):          "70be47cb0cba09de777ee53a1db48984f15d719fc6fc170faaac65052a710a3a",
		in("drift-sh01.json"):             "7d83f28acc9ccfb45915cd4d2d35ebce601dd171759cc27bdf875237adc9202b",
		in("velocity.safetensors"):        "3eaf8554db91218ad00a39ebda2338e89dd21c43e0fe97456a8339f167b32d77",
		in("golden.safetensors"):          "f902496bb004679df03d7807c5e694dc52e8c959e9dcfe120bd5fbd247c316a2",
		in("sibling.safetensors"):         "501b4c7ccb79aeafd8fb8fc89cce1b7a9eed688193c432d856c876175a36f3da",
		in("golden-refined.safetensors"):  "57283dac278ac69705ed7765a1beb23e63fe9bc7db80c7965c65d9e8120ccc28",
		in("sibling-refined.safetensors"): "e3b54197337685c9651119185fb939da11048cd45f8f6a9ece048ccd5501f3c7",
		in("shot-tail.h3latent"):          "06c8770f46bccd27c47b67f2c32f4ddb1ade91fffe1c1d55fc61ff8befa602fc",
	})
	const seed, frames, latents, height, width, ticks = 7034, 39, 12, 34, 60, 65

	// One step from full strength to none returns the latent less its level times the velocity, so the velocity is
	// what the step took away over the level; ComfyUI's timestep is that level over its 1000 levels. The audio the
	// pass carries is the stream's own scaled by H3VideoShift/H3AudioShift, which at this level rounds the model's
	// own carry and the audio's level to one: the carried velocity is (1-k)x+kv of the stream's own latent x and
	// velocity v that ComfyUI's hook records, with k that ratio, and taking it back leaves BF16 roundings of those
	// terms far inside the bar.
	step := filepath.Join(t.TempDir(), "step.safetensors")
	testcheck.NoError(t, latentvideo.SampleRef2VA(t.Context(), filepath.Join(roots.References("bookstudio"), "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"), step, latentvideo.Ref2VASample{
		Condition: in("condition.safetensors"), Continuation: in("tail-sh01.h3latent"), Width: 960, Height: 544, Frames: frames,
		Steps: 1, Denoise: 1, Seed: seed, Sigmas: []float32{1, 0}}))
	video, audio := readShotClip(t, step, latents, height, width, ticks)
	recorded := testcheck.Must(safetensors.OpenFile(in("velocity.safetensors")))(t)
	defer func() { testcheck.NoError(t, recorded.Close()) }()
	tensor := func(name string) []float32 { return testcheck.Must(safetensors.ReadF32(recorded.Tensors[name]))(t) }
	noise := testcheck.Must(torchrng.CPUNormal(seed, len(video)+len(audio)))(t)
	level, carry, own := float64(tensor("timestep")[0])/1000, float64(latentimage.H3VideoShift)/latentimage.H3AudioShift, tensor("audio")
	for i, x := range video {
		video[i] = float32((float64(noise[i]) - float64(x)) / level)
	}
	for i, x := range audio {
		carried := (float64(noise[len(video)+i]) - float64(x)*carry) / level
		audio[i] = float32((carried + (carry-1)*float64(own[i])) / carry)
	}
	shotApart(t, "first velocity video", video, tensor("video_velocity"), tensor("sibling_video_velocity"), shotDrawReach)
	shotApart(t, "first velocity audio", audio, tensor("audio_velocity"), tensor("sibling_audio_velocity"), shotDrawReach)

	out, _ := drawRef2VASample(t, roots, "-seed", "7034", "-render-set", "width=960,height=544,frames=39,refine_width=1344,refine_height=768",
		"-continue-tail", in("tail-sh01.h3latent"), "-drift", in("drift-sh01.json"), "-save-tail")
	first := filepath.Join(out, "pass-one", "clip.safetensors")
	for _, pass := range []struct {
		name, native, comfy, sibling string
		height, width                uint64
		reach                        float64
	}{
		{"first pass", first, in("golden.safetensors"), in("sibling.safetensors"), height, width, shotDrawReach},
		{"refinement", filepath.Join(out, "refine", "clip.safetensors"), in("golden-refined.safetensors"), in("sibling-refined.safetensors"), 48, 84, math.Sqrt2},
	} {
		video, audio := readShotClip(t, pass.native, latents, pass.height, pass.width, ticks)
		wantVideo, wantAudio := readShotClip(t, pass.comfy, latents, pass.height, pass.width, ticks)
		ownVideo, ownAudio := readShotClip(t, pass.sibling, latents, pass.height, pass.width, ticks)
		shotApart(t, pass.name+" video", video, wantVideo, ownVideo, pass.reach)
		shotApart(t, pass.name+" audio", audio, wantAudio, ownAudio, pass.reach)
	}

	// The first pass is the tail's length, so its saved tail is the whole pass.
	tail := filepath.Join(out, "tail.h3latent")
	firstVideo, firstAudio := readShotClip(t, first, latents, height, width, ticks)
	tailVideo, tailAudio := readShotClip(t, tail, latents, height, width, ticks)
	saved, want := testcheck.Must(safetensors.OpenFile(tail))(t), testcheck.Must(safetensors.OpenFile(in("shot-tail.h3latent")))(t)
	defer func() { testcheck.NoError(t, errors.Join(saved.Close(), want.Close())) }()
	if !slices.Equal(tailVideo, firstVideo) || !slices.Equal(tailAudio, firstAudio) || !maps.Equal(saved.Metadata["tail.h3latent"], want.Metadata["shot-tail.h3latent"]) {
		t.Fatalf("the saved tail is not the first pass with SGUN's metadata %v: %v", want.Metadata["shot-tail.h3latent"], saved.Metadata["tail.h3latent"])
	}
}

// shotDrawReach is how many times its sibling's distance from ComfyUI's recording a native draw may sit at, as
// TestMiniMaxH3Ref2VAParity's measurements set it.
const shotDrawReach = 4

// pinShotFixtures refuses a fixture other than the pinned one.
func pinShotFixtures(t *testing.T, digests map[string]string) {
	t.Helper()
	for path, digest := range digests {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
}

// shotDistances are a native value's and ComfyUI's other value's squared distances from a recording, and its squared size.
func shotDistances(t *testing.T, what string, got, want, own []float32) (native, comfy, size float64) {
	t.Helper()
	if len(got) != len(want) || len(own) != len(want) {
		t.Fatalf("%s: %d native values and %d of ComfyUI's other against the recording's %d", what, len(got), len(own), len(want))
	}
	for i, v := range want {
		d, s := float64(got[i])-float64(v), float64(own[i])-float64(v)
		native, comfy, size = native+d*d, comfy+s*s, size+float64(v)*float64(v)
	}
	t.Logf("%s: native %.4f of the recording, ComfyUI's other %.4f", what, math.Sqrt(native/size), math.Sqrt(comfy/size))
	return native, comfy, size
}

// shotApart refuses a native value further from the recording than reach times ComfyUI's other value, and a bar as far
// as the recording's own size, which an empty value meets.
func shotApart(t *testing.T, what string, got, want, own []float32, reach float64) {
	t.Helper()
	native, comfy, size := shotDistances(t, what, got, want, own)
	if !(reach*reach*comfy < size) {
		t.Fatalf("%s: %g times ComfyUI's other value is a bar that zeros meet", what, reach)
	}
	if !(native <= reach*reach*comfy) {
		t.Fatalf("%s diverged from ComfyUI's recording", what)
	}
}

// readShotClip reads a clip's F32 video [1,24,frames,height,width] and audio [1,32,2,ticks].
func readShotClip(t *testing.T, path string, frames, height, width, ticks uint64) (video, audio []float32) {
	t.Helper()
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer func() { testcheck.NoError(t, source.Close()) }()
	v, a := source.Tensors["video"], source.Tensors["audio"]
	if v.DType != "F32" || a.DType != "F32" || !slices.Equal(v.Shape, []uint64{1, 24, frames, height, width}) || !slices.Equal(a.Shape, []uint64{1, 32, 2, ticks}) {
		t.Fatalf("%s changed shape or precision", path)
	}
	return testcheck.Must(safetensors.ReadF32(v))(t), testcheck.Must(safetensors.ReadF32(a))(t)
}

// shotReceipt is what a shot's shot.json says each of its parts took.
type shotReceipt struct {
	Stages   []processmeasure.Part `json:"stages"`
	Resident uint64                `json:"peak_resident_bytes"`
}

// drawRef2VASample draws the shot of ref2va-sample's condition, its prompt and its references, through the verb with
// the given options, and logs what each part of it took. The verb remembers what it identified in the store, so it
// runs against one of the test's own.
func drawRef2VASample(t *testing.T, roots dataroot.Roots, options ...string) (string, shotReceipt) {
	t.Helper()
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	pictures := []string{filepath.Join(experiments, "h3-still", "red", "output.png"), filepath.Join(experiments, "h3-still", "separate-seed", "output.png")}
	bell := filepath.Join(experiments, "h3-video", "ref2va-sample", "bell.wav")
	pinShotFixtures(t, map[string]string{
		pictures[0]: "fa55ce4ab82386be44557f42dec440596f28dcc4a047cda81e0b32305d82e684",
		pictures[1]: "a2d9a13bc944dbf6c25f93cf414eb1c8db647edc028a58850663af26cc1350ba",
		bell:        "2183f7dfd7ef3ab59a986fed7a77780b86265eb21932b696e7351d0728d20720",
	})
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	out := filepath.Join(t.TempDir(), "shot")
	testcheck.NoError(t, runEvaluationCommand(append([]string{"-render-ref2va", "The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",
		"-model-path", roots.References("bookstudio"), "-media-out", out, "-ref-image", pictures[0], "-ref-image", pictures[1], "-ref-audio", bell}, options...)...))
	var receipt shotReceipt
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(out, "shot.json"), &receipt))
	for _, part := range receipt.Stages {
		t.Logf("%s: %.1f s, %.2f GiB of the card at most", part.Name, part.Wall.Seconds(), float64(part.PeakDeviceBytes)/(1<<30))
	}
	t.Logf("shot: %.2f GiB of host memory at most", float64(receipt.Resident)/(1<<30))
	return out, receipt
}

func inesFixtures(t *testing.T, dir string) (portrait, line, early, control string) {
	t.Helper()
	portrait, line = filepath.Join(dir, "ines.png"), filepath.Join(dir, "late.wav")
	early, control = filepath.Join(dir, "first", "clip.mp4"), filepath.Join(dir, "control", "clip.mp4")
	pinShotFixtures(t, map[string]string{
		portrait: "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c",
		line:     "3f761f5546c5a1b1782374ecda1f6e27b3c7e78eab8fb4d7ed0ce53280e0481c",
		early:    "a635b63a0a076ed75463130e2c32522ad3bbca2de6e690a0bf37ac57c7a01a37",
		control:  "b3847907163890f5f5b7285530ab83724cc789aaf1c7a8478004132eb30653a8",
	})
	return portrait, line, early, control
}

// TestH3DrivenSpeech moves the same spoken phrase thirty frames later under the same prompt,
// seed and portrait. The two earlier draws (free audio and the phrase at the start) are pinned
// so only the delayed clip needs the card. Ines is the generated character from the jetty film.
// This tests a pause in a frontal shot, not phoneme alignment or arbitrary poses.
func TestH3DrivenSpeech(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	portrait, line, early, control := inesFixtures(t, filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines"))
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	out := filepath.Join(t.TempDir(), "shot")
	testcheck.NoError(t, runEvaluationCommand("-render-ref2va", "A steady frontal close-up of the woman in <Picture 1>. She speaks clearly to camera, pausing silently with her lips closed. Her head remains still. Static camera.",
		"-model-path", roots.References("bookstudio"), "-ref-image", portrait, "-driving-audio", line, "-text-encoder", "platos-key-4b", "-seed", "42", "-render-set", "width=320,height=384,frames=56,refine_width=480,refine_height=576", "-media-out", out))
	late := filepath.Join(out, "clip.mp4")
	tool := testcheck.Must(media.FFmpeg())(t)
	decode := func(path string, args ...string) []byte {
		args = append([]string{"-v", "error", "-i", path}, args...)
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append(args, "pipe:1")}))(t)
	}
	// At the 144 by 172 thumbnail scale, register the eyes and nose across adjacent
	// frames before judging the mouth. The search covers the head motion of the free draw.
	for _, pair := range []struct {
		clip     string
		speaking [2]bool
	}{
		{control, [2]bool{true, true}}, {early, [2]bool{true, false}}, {late, [2]bool{false, true}},
	} {
		pixels := decode(pair.clip, "-an", "-vf", "scale=144:172", "-pix_fmt", "gray", "-f", "rawvideo")
		mediatest.InesSpeech(t, pair.clip, pixels, pair.speaking)
	}
	wave := func(path string) []float32 {
		return testcheck.Must(media.DecodeFloat32LE(decode(path, "-vn", "-f", "f32le")))(t)
	}
	requireSourceAudio(t, wave, late, line)
}

func requireSourceAudio(t *testing.T, wave func(string) []float32, clip, line string) []float32 {
	t.Helper()
	got, want := wave(clip), wave(line)
	if len(got) < len(want) || len(got)-len(want) >= 44100/24 {
		t.Fatalf("decoded samples %d, want %d within one frame", len(got), len(want))
	}
	var signal, noise float64
	for i, x := range want {
		d := float64(x - got[i])
		noise += d * d
		signal += float64(x * x)
	}
	// The AAC error must be smaller than replacing the performance with silence.
	if !(noise < signal) {
		t.Fatalf("source audio lost: error %g, signal %g", noise, signal)
	}
	return got
}

func inesAudio(t *testing.T, dir string) (string, func(string) []float32) {
	t.Helper()
	early := filepath.Join(dir, "early.wav")
	pinShotFixtures(t, map[string]string{early: "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85"})
	return early, func(path string) []float32 {
		return testcheck.Must(media.DecodeFloat32LE(chainDecode(t, path, "-vn", "-f", "f32le")))(t)
	}
}

// TestStudioSpeechTimingControls calibrates only the pinned frontal
// Ines crops. A mouth held open can pass the adjacent-motion check.
// A delayed phrase has to move its closure AND keep the added pause.
func TestStudioSpeechTimingControls(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	_, lateWave, first, _ := inesFixtures(t, dir)
	earlyWave, wave := inesAudio(t, dir)
	late := filepath.Join(dir, "late", "clip.mp4")
	pinShotFixtures(t, map[string]string{
		late: "f6e4c89914d113bac30d20a62e66ed4316a4cf4a70bd89fb039324879d892302",
	})
	const shift, frames = 30, 56
	const samples = shift * inesRate / inesFPS
	a, b := wave(earlyWave), wave(lateWave)
	if len(a) != frames*inesRate/inesFPS || len(b) != len(a) || !slices.Equal(a[:len(a)-samples], b[samples:]) ||
		!slices.Equal(b[:samples], make([]float32, samples)) || !slices.Equal(a[len(a)-samples:], b[:samples]) {
		t.Fatal("expected the same phrase moved by 30 frames into silence")
	}
	requireSourceAudio(t, wave, first, earlyWave)
	requireSourceAudio(t, wave, late, lateWave)
	// On these fixed crops the dark oral cavity is visible
	// below the nose. Use the fourth percentile:
	// the closed lip line also contains isolated black pixels.
	aperture := func(path, region string, plane int) []byte {
		crop := chainDecode(t, path, "-an", "-vf", "crop="+region, "-pix_fmt", "gray", "-f", "rawvideo")
		if len(crop) != frames*plane {
			t.Fatal("short mouth trace", path)
		}
		trace := make([]byte, 0, frames)
		for f := range slices.Chunk(crop, plane) {
			slices.Sort(f)
			trace = append(trace, f[plane/25])
		}
		return trace
	}
	const refined = "128:84:172:272"
	early, delayed := aperture(first, refined, 128*84), aperture(late, refined, 128*84)
	// Frame-by-frame annotations of the early clip: first vowel 0–7,
	// closure 9–11, lips at rest 28–55. Fit only on this clip.
	open, closed := slices.Max(early[:8]), slices.Min(early[28:])
	if open >= closed || slices.Min(early[9:12]) < closed {
		t.Fatal("early annotations no longer separate")
	}
	cut := open + (closed-open)/2
	closure := func(trace []byte) int { return slices.Index(trace, slices.Max(trace)) }
	from, to := closure(early), closure(delayed)
	if from < 9 || from > 11 || to-from < shift-1 || to-from > shift+1 {
		t.Fatalf("closure at frames %d and %d, expected a %d frame shift within one frame", from, to, shift)
	}
	// The delayed control is an observed failure. It gets the closure
	// right but opens in digital silence. A quiet pose must not pass
	// just because consecutive open-mouth frames hardly change.
	openings := func(trace []byte, threshold byte) int {
		n := 0
		for _, v := range trace {
			if v <= threshold {
				n++
			}
		}
		return n
	}
	falseOpen := openings(delayed[:shift], cut)
	t.Logf("closure %d to %d, mouth open in %d of %d added silent frames", from, to, falseOpen, shift)
	if falseOpen != 24 || slices.Min(delayed[:6]) <= cut || slices.Max(delayed[6:shift]) > cut {
		t.Fatal("the control must detect the annotated early opening on frames 6–29")
	}

	// Realita at 320×384, seed 42, same portrait and directions as
	// TestCausalAvatarWindows. Only the audio changes. Silence alone
	// catches speech-like motion that a relative shift cannot exclude.
	stream := filepath.Join(filepath.Dir(dir), "studio-realita-77aa7a697")
	take := func(name, digest string) (string, []byte) {
		path := filepath.Join(stream, name, "clip.mp4")
		pinShotFixtures(t, map[string]string{path: digest})
		return path, aperture(path, "84:40:118:152", 84*40)
	}
	immediate, lead := take("early", "aab482d2ec960746403bfdcb0e1f1e94eb30b12fe6bc3e3be91f317cf43c4064")
	shifted, lag := take("late", "8d775652838507508c313c25dae969bc73744244eaf396b3e5ea72911331e038")
	silent, rest := take("silent", "a5fe1bd476e1c781f62fae25d3ed6d902554718b2517901b4eb6c4614aa049ae")
	requireSourceAudio(t, wave, immediate, earlyWave)
	requireSourceAudio(t, wave, shifted, lateWave)
	if !slices.Equal(wave(silent), make([]float32, len(a))) {
		t.Fatal("silent recording changed length or gained sound")
	}
	// Fit only on the early vowels and trailing rest. The brightest
	// mouth sample in the phrase estimates closure to within a frame.
	open, closed = max(slices.Max(lead[5:9]), slices.Max(lead[12:18])), slices.Min(lead[28:])
	if open >= closed {
		t.Fatal("streaming vowels no longer separate from rest")
	}
	cut = open + (closed-open)/2
	from, to = closure(lead[:18]), shift+closure(lag[shift:shift+18])
	if from != 10 || to-from < shift-1 || to-from > shift+1 {
		t.Fatalf("streaming closure moved from %d to %d, expected 10 to 40 within one frame", from, to)
	}
	for i, trace := range [][]byte{lead, lag[shift:]} {
		if slices.Max(trace[9:12]) <= cut ||
			slices.Min(trace[5:9]) > cut || slices.Min(trace[12:18]) > cut {
			t.Fatalf("streaming take %d lost the two vowels around the closure: %v", i, trace)
		}
	}
	before, quiet := openings(lag[:shift], cut), openings(rest, cut)
	t.Logf("streaming closure %d to %d, apparent openings in %d/%d leading and %d/%d silent frames",
		from, to, before, shift, quiet, frames)
	if before != 7 || quiet != 37 {
		t.Fatal("the fixed controls must expose both early opening and movement without speech")
	}
}

// TestStudioPortraitSyncAcrossWindows replays the development recordings.
// A passing replay includes known timing failures. It cannot qualify held speech.
func TestStudioPortraitSyncAcrossWindows(t *testing.T) {
	const shift, frames = 30, 56
	const samples = shift * inesRate / inesFPS
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video")
	dir := filepath.Join(base, "avatar-ines")
	_, lateWave, _, _ := inesFixtures(t, dir)
	earlyWave, wave := inesAudio(t, dir)
	span, count := inesMouthControls(t, base)
	const neutral = "studio-neutral-5b8dbf9ac/"
	requireSourceAudio(t, wave, filepath.Join(base, neutral, "early/clip.mp4"), earlyWave)
	requireSourceAudio(t, wave, filepath.Join(base, neutral, "late/clip.mp4"), lateWave)
	if !slices.Equal(wave(filepath.Join(base, neutral, "silent/clip.mp4")), make([]float32, frames*inesRate/inesFPS)) {
		t.Fatal("neutral direction changed silent audio")
	}
	contact := func(values []float64) int {
		if count(values[4:8]) == 0 || count(values[12:18]) == 0 || count(values[9:12]) == 3 {
			t.Fatalf("expected contact between two vowels, got %v", values)
		}
		return 8 + slices.Index(values[8:13], slices.Min(values[8:13]))
	}
	for _, pair := range []struct {
		prefix, early, late string
		leading             int
	}{
		{"avatar-ines/", "first", "late", 24},
		{"studio-cue-e4ee4e5d5/plain-", "early", "late", 21},
		{"studio-cue-e4ee4e5d5/cue-", "early", "late", 10},
		{"studio-realita-77aa7a697/", "early", "late", 8},
		{neutral, "early", "late", 0},
	} {
		left := span[pair.prefix+pair.early+"/clip.mp4"]
		right := span[pair.prefix+pair.late+"/clip.mp4"]
		if len(left) != frames || len(right) != frames {
			t.Fatal("missing performance pair", pair.prefix)
		}
		f, g := contact(left), shift+contact(right[shift:])
		gaps := count(right[:shift])
		t.Logf("%s lip contact %d to %d, visible opening in %d/%d leading and %d/%d trailing frames", pair.prefix, f, g, gaps, shift, count(left[28:]), frames-28)
		if f < 9 || f > 11 || g-f < shift-1 || g-f > shift+1 || gaps != pair.leading || count(left[28:]) != 0 {
			t.Fatal("unexpected shifted speech or pause", pair.prefix)
		}
	}
	if count(span["studio-realita-77aa7a697/silent/clip.mp4"]) != 30 || count(span["avatar-ines/control/clip.mp4"]) != 40 {
		t.Fatal("failed to identify open lips during silence or free speech")
	}
	if quiet := span[neutral+"silent/clip.mp4"]; len(quiet) != frames || count(quiet) != 0 {
		t.Fatal("expected a closed mouth throughout the neutral silent take")
	}

	// Use the same calibration on final BookStudio exports. These takes
	// were drawn from the selected audio, without the leading pause.
	// Both short draws include an unwanted hand, even with a gesture cue.
	// Mouth timing alone says nothing about framing or gesture fidelity.
	const onset = "studio-onset-e71f5d3ff"
	pinShotFixtures(t, map[string]string{
		filepath.Join(base, onset, "short/shot.json"):        "e170ffffbf877a9e2da46e743b72df8ae76444eff66e509686f1c2a095a2c977",
		filepath.Join(base, onset, "short-framed/shot.json"): "4e0a64be226c849fddb7321a3f74a21c020ef337d9c296ceda66732d4d8793f5",
		filepath.Join(base, onset, "whisper/shot.json"):      "5e5b3b17226359e8c8cb6c39781f8078397a9b94a0ac21795abef5e8291d882a",
	})
	exports, _ := inesFaceTraces(t, base, onset+"/landmarks.json", "c217ee6148b6bcdf9966a3badd761effa2e160b839ab44cd9ecde053140045f8", frames, 8*inesFPS)
	// Final exports deliver the mix in stereo even for mono sources.
	stereo := func(path string) []float32 {
		return testcheck.Must(media.DecodeFloat32LE(chainDecode(t, path, "-vn", "-ac", "2", "-f", "f32le")))(t)
	}
	opening := func(name, mix string, length int) []float64 {
		clip := onset + "/" + name + "-bt709.mp4"
		trace := exports[clip]
		if len(trace) != length || count(trace[:shift]) != 0 {
			t.Fatal("missing or open mouth during the held opening", name)
		}
		full := wave(mix)
		if len(full) != length*inesRate/inesFPS || !slices.Equal(wave(filepath.Join(base, onset, name+".wav")), full[samples:]) {
			t.Fatal("the selected guide must start at frame 30", name)
		}
		requireSourceAudio(t, stereo, filepath.Join(base, clip), mix)
		return trace
	}
	for _, name := range []string{"short", "short-framed"} {
		got := shift + contact(opening(name, lateWave, frames)[shift:])
		if delta := got - contact(span[neutral+"early/clip.mp4"]); delta < shift-1 || delta > shift+1 {
			t.Fatalf("%s contact shifted by %d frames", name, delta)
		}
	}
	checkShiftedWhisper(t, base, wave, stereo, count, opening("whisper", filepath.Join(base, "studio-whisper-30f98825e", "late.wav"), 8*inesFPS))
}

// Fit only on the first annotated H3 performance. The darkest pixels
// fail when the face zooms. Keep this calibration fixed on new takes.
func inesMouthControls(t *testing.T, base string) (map[string][]float64, func([]float64) int) {
	t.Helper()
	span, _ := inesFaceTraces(t, base, "studio-neutral-5b8dbf9ac/landmarks.json", "a8320fa15108aecbb5c01f12ca0f78e8f94a9d85fb1b6259ac3a73fdd9a696d1", 56)
	ref := span["avatar-ines/first/clip.mp4"]
	if len(ref) != 56 {
		t.Fatal("missing annotated calibration take")
	}
	low := slices.Min(ref[:8])
	high := max(slices.Max(ref[9:12]), slices.Max(ref[28:]))
	if high >= low {
		t.Fatal("inner lips no longer separate the annotated vowels and rest")
	}
	boundary := (high + low) / 2
	return span, func(values []float64) int {
		n := 0
		for _, v := range values {
			if v > boundary {
				n++
			}
		}
		return n
	}
}

type landmarkPair [2][2]float64

type facePosition struct{ eyes, corners landmarkPair }

// Maximum displacement of either point in pixels on equal-size exports.
func (p landmarkPair) step(q landmarkPair) float64 {
	var d float64
	for i, a := range p {
		d = max(d, math.Hypot(a[0]-q[i][0], a[1]-q[i][1]))
	}
	return d
}

// MediaPipe Face Landmarker float16 v1, 0.10.32 CPU IMAGE mode.
// The offline recorder reads each frame independently, without audio.
// Normalize inner lip separation by outer eye width on these frontal
// views so a change of scale or roll does not move the measuring region.
func inesFaceTraces(t *testing.T, base, file, digest string, frames ...int) (lips map[string][]float64, positions map[string][]facePosition) {
	t.Helper()
	path := filepath.Join(base, file)
	pinShotFixtures(t, map[string]string{path: digest})
	var marks struct {
		Indices []int
		Clips   []struct {
			File, SHA256 string
			Frames       [][][2]float64
		}
	}
	testcheck.NoError(t, jsonfile.Decode(path, &marks))
	if !slices.Equal(marks.Indices, []int{13, 14, 61, 291, 33, 263}) {
		t.Fatal("unexpected landmark order")
	}
	lips, positions = make(map[string][]float64), make(map[string][]facePosition)
	for _, c := range marks.Clips {
		pinShotFixtures(t, map[string]string{filepath.Join(base, c.File): c.SHA256})
		if !slices.Contains(frames, len(c.Frames)) || lips[c.File] != nil {
			t.Fatal("incomplete or duplicate take", c.File)
		}
		lips[c.File], positions[c.File] = make([]float64, len(c.Frames)), make([]facePosition, len(c.Frames))
		for i, p := range c.Frames {
			if len(p) != len(marks.Indices) || p[2] == p[3] || p[4] == p[5] {
				t.Fatalf("%s frame %d has no unique measurable face", c.File, i)
			}
			dist := func(a, b int) float64 { return math.Hypot(p[a][0]-p[b][0], p[a][1]-p[b][1]) }
			lips[c.File][i] = dist(0, 1) / dist(4, 5)
			positions[c.File][i] = facePosition{eyes: landmarkPair{p[4], p[5]}, corners: landmarkPair{p[2], p[3]}}
		}
	}
	return lips, positions
}

// Estimate the movement of each half of the upper face in both
// directions. Match the same number of pixels at every displacement.
// Leave a quarter of the crop height for search on either side.
func upperFaceStep(a, b []byte, width int) float64 {
	height := len(a) / width
	r := height / 4
	var worst float64
	for _, side := range []int{0, width / 2} {
		for _, pair := range [][2][]byte{{a, b}, {b, a}} {
			errorAt := func(dx, dy int) int64 {
				var sum int64
				for y := r; y < height-r; y++ {
					start := y*width + side + r
					other := start + dy*width + dx
					for x := range width/2 - 2*r {
						d := int64(pair[0][start+x]) - int64(pair[1][other+x])
						sum += d * d
					}
				}
				return sum
			}
			best := int64(math.MaxInt64)
			var x, y int
			var tied bool
			for dy := -r; dy <= r; dy++ {
				for dx := -r; dx <= r; dx++ {
					err := errorAt(dx, dy)
					if err < best {
						x, y, best, tied = dx, dy, err, false
					} else if err == best {
						tied = true
					}
				}
			}
			if tied || x == -r || x == r || y == -r || y == r {
				return math.Inf(1)
			}
			// Use the vertex of the parabola through three adjacent
			// errors to resolve shifts smaller than a downsampled pixel.
			offset := func(dx, dy int) float64 {
				left, right := errorAt(x-dx, y-dy)-best, errorAt(x+dx, y+dy)-best
				return float64(left-right) / float64(2*(left+right))
			}
			worst = max(worst, math.Hypot(float64(x)+offset(1, 0), float64(y)+offset(0, 1)))
		}
	}
	return worst
}

// In a known pause [lo,hi), replace the span from first through last
// false opening. Keep consecutive frames so the face can still move.
// Rank by the worse cut in picture space, reserving the eye traces for
// independent scoring. Never borrow speech or cross the window boundary.
func pauseCut(distance func(int, int) float64, lips []float64, count func([]float64) int, lo, hi int, flexible bool) (start, end, donor int) {
	start, end = lo, hi
	for start < end && count(lips[start:start+1]) == 0 {
		start++
	}
	for end > start && count(lips[end-1:end]) == 0 {
		end--
	}
	donor = -1
	if start == end {
		return start, end, donor
	}
	first, limit := start, end
	longest := limit - first
	if flexible {
		// The donor must fit entirely before or after the cut.
		longest = min((hi-lo)/2, max(first-lo, hi-limit))
	}
	best := math.Inf(1)
	// Keep the shortest cut on ties, then earliest cut and donor.
	for n := limit - first; n <= longest; n++ {
		for left := max(lo, limit-n, 1); left <= first && left+n <= hi && left+n < len(lips); left++ {
			right := left + n
			for i := lo; i+n <= hi; i++ {
				if i < right && i+n > left || count(lips[i:i+n]) != 0 {
					continue
				}
				score := max(distance(left-1, i), distance(i+n-1, right))
				if score < best {
					best, start, end, donor = score, left, right, i
				}
			}
		}
	}
	return start, end, donor
}

// Same portrait, neutral headshot, seed 43, two eight-second draws.
// Compare the full phrase at every shift that fits without padding.
func checkShiftedWhisper(t *testing.T, base string, wave, stereo func(string) []float32, count func([]float64) int, edited []float64) {
	const dir = "studio-whisper-30f98825e"
	const frames, shift = 8 * inesFPS, 30
	source := filepath.Join(filepath.Dir(base), "drama3", "after-card.wav")
	pinShotFixtures(t, map[string]string{
		source: "e561e8b5cd695fbe9b5078f4ddb9430d6293461818498f458b3a8f810a3c424c",
		filepath.Join(base, dir, "early/shot.json"): "8d92920b6ccc676ccba3320442486b38b47576fce1af855424554c1b590a5d21",
		filepath.Join(base, dir, "late/shot.json"):  "c1860393bb3df69b65f10ad0dc59bc216730eb83644dc23c8558f4bfbd9f8cac",
	})
	spoken := wave(source)
	n := (len(spoken)*inesFPS + inesRate - 1) / inesRate
	if n != 139 {
		t.Fatal("unexpected whisper length", n)
	}
	var mix []float32
	for i, name := range []string{"early", "late"} {
		guide := filepath.Join(base, dir, name+".wav")
		want := make([]float32, 8*inesRate)
		copy(want[i*shift*inesRate/inesFPS:], spoken)
		if !slices.Equal(wave(guide), want) {
			t.Fatal("shifted guide changed the recording", name)
		}
		requireSourceAudio(t, wave, filepath.Join(base, dir, name, "clip.mp4"), guide)
		mix = append(mix, want...)
	}
	traces, _ := inesFaceTraces(t, base, dir+"/landmarks.json", "496255a667625cf7c5dbaf033585292bd97ab7681fee0afdbc12552d8b8516c9", frames)
	a, late := traces[dir+"/early/clip.mp4"], traces[dir+"/late/clip.mp4"]
	// A single best lag can conceal drift. Search the same offsets on
	// both halves separately, with no padding or extra freedom at the ends.
	alignment := func(a, b []float64) (lags [3]int, aligned, unshifted float64) {
		cost := make([]float64, frames-n+1)
		for part, span := range [3][2]int{{0, n}, {0, n / 2}, {n / 2, n}} {
			clear(cost)
			for lag := range cost {
				for i := span[0]; i < span[1]; i++ {
					cost[lag] += math.Abs(a[i] - b[i+lag])
				}
			}
			lags[part] = slices.Index(cost, slices.Min(cost))
			if part == 0 {
				aligned, unshifted = cost[shift]/float64(n), cost[0]/float64(n)
			}
		}
		return lags, aligned, unshifted
	}
	withinFrame := func(lags [3]int) bool {
		return slices.Min(lags[:]) >= shift-1 && slices.Max(lags[:]) <= shift+1
	}
	check := func(name string, a, b []float64, wantLead, wantTail int) int {
		t.Helper()
		if len(a) != frames || len(b) != frames {
			t.Fatal("incomplete whisper", name)
		}
		lags, aligned, unshifted := alignment(a, b)
		onTime := withinFrame(lags) && aligned < unshifted
		for _, speech := range [][]float64{a[:n], b[shift : shift+n]} {
			if count(speech[:n/2]) == 0 || count(speech[n/2:]) == 0 {
				t.Fatal("missing visible speech in one half of the whisper")
			}
		}
		lead, tail, delayedTail := count(b[:shift]), count(a[n:]), count(b[shift+n:])
		timed := onTime && lead+tail+delayedTail == 0
		t.Logf("%s timing=%t, lag [whole first second] %v frames, mean separation error aligned %.5f vs unshifted %.5f, openings before %d/%d and after %d/%d, %d/%d",
			name, timed, lags, aligned, unshifted, lead, shift, tail, frames-n, delayedTail, frames-shift-n)
		if lead != wantLead || delayedTail != wantTail || tail != 0 || !onTime {
			t.Fatal("unexpected timing or silent interval", name)
		}
		return lags[0]
	}
	// The phrase tracks the delay but the mouth opens half a second early.
	if check("full", a, late, 12, 0) != 29 || count(late[:18]) != 0 {
		t.Fatal("expected the saved whisper to fail on leading silence alone")
	}
	check("selected", a, edited, 0, 0)

	// Force the cut after eight seconds. The second draw repeats the last
	// 22 frames of the first. Only the original mix reaches the final MP4.
	const join = "studio-join-9cce403f5/"
	const overlap = 22
	joined, motion := inesFaceTraces(t, base, join+"paired/landmarks.json", "537256e0094d6803825db2e15098d2adc86f1ac39656dfe795eadef48fb8df89", 2*frames, frames+overlap, frames+overlap-shift)
	pinShotFixtures(t, map[string]string{
		filepath.Join(base, join, "late/shot.json"): "51831cac93899c46e0e46fd0e45869aa5ba9d80c273fd255a7e88b11c2fcc3b3",
		filepath.Join(base, join, "trim/shot.json"): "356d2f5d83bc3addefb555d392a9ccd5c0a3ec5cf7fdd1d67043c90c1b9cbabc",
	})
	mixFile := filepath.Join(base, join, "mix.wav")
	if !slices.Equal(wave(mixFile), mix) {
		t.Fatal("joined performance changed the original samples")
	}
	for i, name := range []string{"late", "trim"} {
		guide := filepath.Join(base, join, name+".wav")
		clip := join + name + "/clip.mp4"
		if !slices.Equal(wave(guide), mix[(frames-overlap+i*shift)*inesRate/inesFPS:]) || len(joined[clip]) != frames+overlap-i*shift {
			t.Fatal("continued guide moved off its source clock", name)
		}
		requireSourceAudio(t, wave, filepath.Join(base, clip), guide)
	}
	check("continued", a, joined[join+"late/clip.mp4"][overlap:], 4, 0)
	if count(joined[join+"trim/clip.mp4"][overlap+n:]) != 14 {
		t.Fatal("expected the shorter draw to miss the closing pause")
	}
	sound := requireSourceAudio(t, stereo, filepath.Join(base, join, "original-bt709.mp4"), mixFile)
	region, movement := inesFaceTraces(t, base, join+"region-export-marks.json", "bebb479aca262c1fd7549be4660fd58f62a2b8293b91c0bf7597715e9e7a02a5", 2*frames)
	maps.Copy(joined, region)
	maps.Copy(motion, movement)
	var peak, matchedEntry, matchedExit float64
	for i, name := range []string{"original", "held-frame", "matched-frame", "region"} {
		clip := join + name + "-bt709.mp4"
		span, pose := joined[clip], motion[clip]
		if len(span) != 2*frames {
			t.Fatal("missing paired export", name)
		}
		jumps := make([]float64, len(pose))
		for k := 1; k < len(pose); k++ {
			jumps[k] = pose[k-1].eyes.step(pose[k].eyes)
		}
		if i == 0 {
			// Repeat two frames at the midpoint of the delayed phrase.
			// The global lag still passes despite a two-frame late ending.
			slipped := slices.Clone(span[frames:])
			mid := shift + n/2
			copy(slipped[mid:], slipped[mid-2:])
			lags, _, _ := alignment(span[:frames], slipped)
			if withinFrame(lags) || lags != [3]int{shift, shift, shift + 2} {
				t.Fatal("did not detect second-half drift", lags)
			}
			peak = slices.Max(jumps)
			check(name, span[:frames], span[frames:], 4, 1)
		} else {
			if !slices.Equal(sound, stereo(filepath.Join(base, clip))) {
				t.Fatal("picture edit changed the mix", name)
			}
			if name == "region" {
				// Frame 220 looks closed on inspection but crosses the same
				// landmark cutoff. Keep that disagreement and the trailing hit.
				check(name, span[:frames], span[frames:], 1, 1)
			} else {
				check(name, span[:frames], span[frames:], 0, 0)
			}
		}
		// The held picture hides the early opening but shifts the head
		// farther at release than any step of the unedited performance.
		entry, exit := jumps[frames+shift-6], jumps[frames+shift] // six-frame insert
		if name == "matched-frame" {
			matchedEntry, matchedExit = entry, exit
		}
		t.Logf("%s eye movement at join %.2f px, at hold %.2f px, at release %.2f px, original peak %.2f px", name, jumps[frames], entry, exit, peak)
		if jumps[frames] >= peak || entry >= peak || (exit > peak) != (name == "held-frame") {
			t.Fatal("join control changed", name)
		}
	}

	// Replay only frame indices. Decode quarter-size luma for the second
	// window plus its predecessor, keeping the original audio clock.
	original := join + "original-bt709.mp4"
	const width, height = 1344 / 4, 768 / 4
	const plane = width * height
	raw := chainDecode(t, filepath.Join(base, original), "-an", "-vf", fmt.Sprintf("trim=start_frame=%d,setpts=PTS-STARTPTS,scale=iw/4:ih/4:flags=area", frames-1), "-pix_fmt", "gray", "-f", "rawvideo")
	if len(raw) != (frames+1)*plane {
		t.Fatal("incomplete second window")
	}
	full := make([]chainFrame, frames+1)
	upper := make([]chainFrame, len(full))
	for i := range full {
		p := raw[i*plane : (i+1)*plane]
		full[i].y = p
		// On the locked frontal shot, leave out the speaking mouth and
		// the sides of the set. Use the same crop for every candidate.
		crop := make([]byte, 0, plane/8)
		for y := height / 4; y < height/2; y++ {
			crop = append(crop, p[y*width+width/4:y*width+3*width/4]...)
		}
		upper[i].y = crop
	}
	// A known translation must be measured to the nearest pixel. A flat
	// patch or a match on the search boundary cannot establish motion.
	const stride = width / 2
	patch := upper[0].y
	shifted := make([]byte, len(patch))
	if !math.IsInf(upperFaceStep(shifted, shifted, stride), 1) {
		t.Fatal("ambiguous motion on a uniform patch")
	}
	copy(shifted[4*stride+3:], patch)
	if got := upperFaceStep(patch, shifted, stride); math.Round(got) != 5 {
		t.Fatalf("3 by 4 translation measured %.2f pixels", got)
	}
	copy(shifted[(height/4/4)*stride:], patch)
	if !math.IsInf(upperFaceStep(patch, shifted, stride), 1) {
		t.Fatal("accepted a match at the search boundary")
	}
	// A single open frame at 5. Only extending left to 4 makes
	// both cuts exact with the two-frame donor at 1.
	twoFrames := func(i, j int) float64 {
		if i == 3 && j == 1 || i == 2 && j == 6 {
			return 0
		}
		return 1
	}
	if a, b, d := pauseCut(twoFrames, []float64{0, 0, 0, 0, 0, 1, 0}, count, 1, 6, true); a != 4 || b != 6 || d != 1 {
		t.Fatalf("missed the only exact extended cut, got [%d,%d) from %d", a, b, d)
	}
	replay := func(name string, distance func(int, int) float64, flexible bool) {
		t.Helper()
		lips := slices.Clone(joined[original][frames-1:])
		pose := slices.Clone(motion[original][frames-1:])
		for i, pause := range [][2]int{{1, 1 + shift}, {1 + shift + n, len(lips)}} {
			lo, hi := pause[0], pause[1]
			start, end, donor := pauseCut(distance, lips, count, lo, hi, flexible)
			if start < lo || end > hi || donor < lo || donor+end-start > hi || start == end || end >= len(pose) || donor < end && donor+end-start > start {
				t.Fatal("no closed run in pause", pause)
			}
			if _, _, bad := pauseCut(distance, lips, count, start, end, false); bad >= 0 {
				t.Fatal("borrowed from outside the pause or reused the opening")
			}
			copy(lips[start:end], lips[donor:donor+end-start])
			copy(pose[start:end], pose[donor:donor+end-start])
			entry := pose[start-1].eyes.step(pose[start].eyes)
			release := pose[end-1].eyes.step(pose[end].eyes)
			t.Logf("%s cut [%d,%d) from %d, entry %.2f px, release %.2f px, original peak %.2f px", name, frames-1+start, frames-1+end, frames-1+donor, entry, release, peak)
			// The picture scores overshoot the original peak even with
			// flexible boundaries. The corner score uses neither eye.
			want := [][3]int{{218, 222, 192}, {361, 362, 362}}
			if name == "corners" {
				want[0][2], want[1][2] = 202, 366
				if i == 0 {
					t.Logf("moving replacement minus matched hold, entry %+.2f px, release %+.2f px", entry-matchedEntry, release-matchedExit)
				}
			}
			if [3]int{frames - 1 + start, frames - 1 + end, frames - 1 + donor} != want[i] || entry > peak || (release > peak) != (i == 0 && name != "corners") {
				t.Fatal("unexpected moving replacement seam")
			}
			if a, b, _ := pauseCut(distance, lips, count, lo, hi, flexible); a != b {
				t.Fatal("clean pause still requires an edit")
			}
		}
		if !slices.Equal(lips[1+shift:1+shift+n], joined[original][frames+shift:frames+shift+n]) ||
			!slices.Equal(pose[1+shift:1+shift+n], motion[original][frames+shift:frames+shift+n]) {
			t.Fatal("pause edit touched spoken frames")
		}
		check(name, joined[original][:frames], lips[1:], 0, 0)
	}
	luma := func(pictures []chainFrame) func(int, int) float64 {
		return func(i, j int) float64 {
			diff, _ := chainDifference(pictures[i], pictures[j])
			return diff
		}
	}
	replay("whole", luma(full), false)
	replay("upper face", luma(upper), false)
	replay("motion", func(i, j int) float64 { return upperFaceStep(upper[i].y, upper[j].y, stride) }, false)
	replay("flexible", luma(full), true)
	marks := motion[original][frames-1:]
	replay("corners", func(i, j int) float64 { return marks[i].corners.step(marks[j].corners) }, false)
}
