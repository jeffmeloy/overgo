package latentvideo

import (
	"encoding/json"
	"image"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// A shot's decode takes its refined clip for the video and its first pass for the sound, as BookStudio's graph saves
// them (LTXVSeparateAVLatent). The evaluate verb and the served route both decode what Saved names. The clip says what
// it was made at, the steps of both passes counted.
func TestAShotSavesItsRefinedVideoWithItsFirstPassesSound(t *testing.T) {
	t.Parallel()
	clip, sound := Ref2VAClips{First: "first", Upscaled: "upscaled", Refined: "refined"}.Saved()
	if clip != "refined" || sound != "first" {
		t.Fatalf("a shot's decode takes %s for its video and %s for its sound, want the refined clip and the first pass", clip, sound)
	}
	if ran := Ref2VA().ran(EncodedVideo{Width: 1344, Height: 768, Frames: 294}, false).String(); ran != "1344 x 768, 294 frames, 8 steps, two-pass ER-SDE, shift 12" {
		t.Errorf("a clip says it ran %s", ran)
	}
}

func TestOnlyAnExplicitDraftDecodesTheFirstPass(t *testing.T) {
	t.Parallel()
	for _, preset := range []string{"", "final", "draft"} {
		shot := Ref2VAShot{Prompt: "a still portrait", Preset: preset}
		testcheck.NoError(t, shot.Validate())
		var runtime Ref2VARuntime
		draw := testcheck.Must(runtime.prepare(t.Context(), shot))(t)
		testcheck.NoError(t, runtime.Close())
		if draw.Draft != (preset == "draft") {
			t.Fatalf("preset %q prepared draft=%t", preset, draw.Draft)
		}
		// A lost refinement must fail the final decode, even when the first pass still exists.
		clips := Ref2VAClips{First: "first"}
		if draw.Draft {
			clips.preview = draw.Canvases[1]
		}
		video, sound := clips.Saved()
		if draw.Draft && (video != "first" || sound != "") || !draw.Draft && video != "" {
			t.Fatalf("preset %q selected video %q and sound %q", preset, video, sound)
		}
		shot.Width, shot.Height = 256, 320
		shot.RefineWidth, shot.RefineHeight = shot.Width, shot.Height
		if err := shot.Validate(); (err == nil) != draw.Draft {
			t.Fatalf("native size with preset %q: %v", preset, err)
		}
		for _, target := range []image.Point{image.Pt(256, 352), image.Pt(288, 320), image.Pt(224, 288)} {
			shot.RefineWidth, shot.RefineHeight = target.X, target.Y
			if shot.Validate() == nil {
				t.Fatalf("preset %q accepted partial resize or downscale %v", preset, target)
			}
		}
	}
}

// A shot's tail keeps the end of both of its passes, and the shot that goes on from it opens each pass with the last 22
// frames of that pass's own; one of another canvas is refused. A tail as SGUN writes it keeps the first pass's alone
// and opens neither.
func TestATailKeepsTheEndOfBothPasses(t *testing.T) {
	t.Parallel()
	const latents, held = 17, 7 // of 56 frames and of 22
	dir := t.TempDir()
	canvases := [2]image.Point{{X: 2 * fl2vaStride, Y: fl2vaStride}, {X: 3 * fl2vaStride, Y: 2 * fl2vaStride}}
	clips := Ref2VAClips{First: filepath.Join(dir, "first"), Refined: filepath.Join(dir, "refined")}
	var drawn [2][]float32
	for i, path := range []string{clips.First, clips.Refined} {
		height, width, ticks := canvases[i].Y/fl2vaStride, canvases[i].X/fl2vaStride, audioTicks(56, refFPS)
		drawn[i] = make([]float32, fl2vaChannels*latents*height*width)
		for j := range drawn[i] {
			drawn[i][j] = float32(j + i)
		}
		audio := make([]float32, audioChannels*audioStreams*ticks)
		for j := range audio {
			audio[j] = float32(j + 1 + i)
		}
		testcheck.NoError(t, safetensors.Save(path, map[string][]float32{"video": drawn[i], "audio": audio},
			map[string][]int{"video": {1, fl2vaChannels, latents, height, width}, "audio": {1, audioChannels, audioStreams, ticks}}, nil))
	}
	saved := testcheck.Must(clips.saveTail(dir, false))(t)
	openings := testcheck.Must(ref2vaOpenings(saved.Tail, canvases, 56))(t)
	// 56 frames end at tick 93, a third of a tick early. The last 22 frames therefore carry 36 ticks.
	const ticks, kept = 93, 36
	if len(openings.sound) != audioChannels*audioStreams*kept {
		t.Fatalf("held %d audio values", len(openings.sound))
	}
	predicted := make([]float32, audioChannels*audioStreams*ticks)
	openings.sound.Hold(predicted, refCarry)
	for j, got := range predicted {
		var want float32
		if j%ticks < kept {
			want = float32(j+ticks-kept+1) * refCarry
		}
		if got != want {
			t.Fatalf("sound %d = %g, want %g", j, got, want)
		}
	}
	for i, video := range drawn {
		cells := canvases[i].X * canvases[i].Y / (fl2vaStride * fl2vaStride)
		next := make([]float32, len(video))
		ref2vaOpen(next, openings.video[i])
		for j, got := range next {
			want := float32(0)
			if frame := j / cells % latents; frame < held {
				want = video[j+(latents-held)*cells]
			}
			if got != want {
				t.Fatalf("pass %d: value %d of the next shot opens as %g, want %g", i+1, j, got, want)
			}
		}
	}
	if _, err := ref2vaOpenings(saved.Tail, [2]image.Point{canvases[0], canvases[0]}, 56); err == nil {
		t.Error("a refined end of another canvas opens a pass")
	}
	video, audio, grid, _, err := readRef2VALatents(saved.Tail)
	testcheck.NoError(t, err)
	plain := filepath.Join(dir, "plain")
	testcheck.NoError(t, writeRef2VATail(plain, video, audio, grid, 0, nil, [2]int{}))
	if openings := testcheck.Must(ref2vaOpenings(plain, canvases, 56))(t); openings.sound != nil || openings.video[0] != nil || openings.video[1] != nil {
		t.Error("a tail without a refined end opens a pass")
	}
}

// A served shot is conditioned through the encoder it asks for: the Plato's Key where platos_key is true, and the 32B
// where the field is left out.
func TestAServedShotNamesItsEncoder(t *testing.T) {
	t.Parallel()
	for body, key := range map[string]bool{`{"prompt":"a teapot","platos_key":true}`: true, `{"prompt":"a teapot"}`: false} {
		var shot Ref2VAShot
		testcheck.NoError(t, json.Unmarshal([]byte(body), &shot))
		var runtime Ref2VARuntime
		draw := testcheck.Must(runtime.prepare(t.Context(), shot))(t)
		testcheck.NoError(t, runtime.Close())
		if draw.PlatosKey != key {
			t.Errorf("%s: drawn with the Plato's Key %t", body, draw.PlatosKey)
		}
	}
	// The key, its sink and its donor shards are read through boundFiles, which refuses other bytes.
	if boundFiles(map[string]string{"ref2va_shot.go": "another file's digest"}) == nil {
		t.Error("a file with other bytes than its digest names is read")
	}
}

func TestStoredRef2VAMotion(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	r := Ref2VARuntime{store: store}
	attach := func(kind string, data []byte) artifact.ID {
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: "test.motion.v1"}.OwnedContentBytes(data))(t)
		id := content.Descriptor.ID
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "motion/" + id.DigestHex(), Contents: []artifact.Content{content}}))(t)
		return id
	}
	wave := func(first float32, rate int) artifact.ID {
		pcm := make([]float32, 8000)
		pcm[0] = first
		return attach("audio/wav", testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t))
	}
	frames := make([][]float32, 4)
	for i := range frames {
		frames[i] = make([]float32, 3*64*64)
	}
	video := writeTestClip(t, mp4Clip, 12, frames, 64, 64)
	id := attach(video.MediaType, video.Data)
	paired := wave(0.5, 32000)
	shot := Ref2VAShot{Prompt: "Repeat <Video 1>.", Frames: 5, Video: id, VideoAudio: paired, Sound1: wave(-0.5, 32000)}
	testcheck.NoError(t, shot.Validate())
	draw := testcheck.Must(r.prepare(t.Context(), shot))(t)
	testcheck.NoError(t, r.Close())
	if draw.Prompt != shot.Prompt || len(draw.Videos) != 1 || len(draw.Videos[0].Frames) != 5 ||
		draw.Videos[0].Sound == nil || draw.Videos[0].Sound.Samples[0] != 0.5 ||
		draw.Labels != 1 || len(draw.Sounds) != 1 || draw.Sounds[0].Samples[0] != -0.5 || draw.DrivingAudio != nil {
		t.Fatal("changed motion reference, duration or sound pairing")
	}
	shot.VideoAudio, shot.Sound1, shot.Frames = artifact.ID{}, artifact.ID{}, 22
	draw = testcheck.Must(r.prepare(t.Context(), shot))(t)
	testcheck.NoError(t, r.Close())
	if len(draw.Videos) != 1 || len(draw.Videos[0].Frames) != 8 || draw.Videos[0].Sound != nil || draw.Labels != 0 {
		t.Fatal("silent reference lost its clock or inherited a sound")
	}
	shot.VideoAudio = wave(0.25, 48000)
	if _, err := r.prepare(t.Context(), shot); err == nil {
		t.Fatal("accepted paired sound at the wrong sample rate")
	}
	location := Ref2VAShot{Prompt: "Back in the room.", PlatosKey: true, Location: id}
	testcheck.NoError(t, location.Validate())
	draw = testcheck.Must(r.prepare(t.Context(), location))(t)
	testcheck.NoError(t, r.Close())
	if !slices.Equal(draw.Location, video.Data) || len(draw.Videos) != 0 || draw.Labels != 0 {
		t.Fatal("changed the location clip or counted it as a numbered reference")
	}
	for _, bad := range []Ref2VAShot{
		{Location: id}, {Location: id, PlatosKey: true, Silent: true}, {Location: id, PlatosKey: true, Continuation: id},
		{VideoAudio: paired}, {Video: id, VideoAudio: paired, Silent: true}, {Video: id, PlatosKey: true},
		{Video: id, DrivingAudio: paired, Picture1: id}, {Video: id, Continuation: id},
	} {
		bad.Prompt = shot.Prompt
		if bad.Validate() == nil {
			t.Fatal("accepted incompatible motion inputs", bad)
		}
	}
}

// A held window spans the difference of two absolute 40 Hz
// boundaries. 22 frames do not always contain the same tick count.
func TestH3HeldSoundPhase(t *testing.T) {
	t.Parallel()
	for frames := 39; frames <= 362; frames += 17 {
		grid := [4]int{fl2vaLatentFrames(frames), 1, 1, audioTicks(frames, refFPS)}
		tail := latentimage.H3AVTail{Frames: 12, Context: 22, Overhang: ref2vaOverhang(grid), Video: make([]float32, 24*12), Audio: make([]float32, 32*2*65)}
		for i := range tail.Audio {
			tail.Audio[i] = float32(i + 1)
		}
		_, sound, _, err := tail.Opening(latentimage.H3AVRequest{Height: 1, Width: 1, Frames: 17})
		testcheck.NoError(t, err)
		first, last := ((frames-22)*5+1)/3, (frames*5+1)/3
		phase := ref2vaSoundPhase(tail.Overhang, len(sound)/(audioChannels*audioStreams))
		if phase != first*audioHop+ref2vaContext*audioRate/refFPS-frames*audioRate/refFPS {
			t.Fatalf("%d frames shifted by %d", frames, phase)
		}
		if grid[3] != last || len(sound) != 64*(last-first) {
			t.Fatalf("%d frames: wanted ticks [%d,%d), got %d ending at %d", frames, first, last, len(sound)/64, grid[3])
		}
		for row := range 64 {
			end := (row + 1) * 65
			if !slices.Equal(sound[row*(last-first):(row+1)*(last-first)], tail.Audio[end-(last-first):end]) {
				t.Fatalf("%d frames: displaced audio row %d", frames, row)
			}
		}
	}
}
