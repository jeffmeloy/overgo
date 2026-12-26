package latentvideo

import (
	"encoding/json"
	"image"
	"path/filepath"
	"testing"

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
