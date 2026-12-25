package latentvideo

import (
	"encoding/json"
	"testing"

	"overgo/internal/testcheck"
)

// A shot's decode takes its refined clip for the video and its first pass for the sound, as BookStudio's graph saves
// them (LTXVSeparateAVLatent). The evaluate verb and the served route both decode what Saved names.
func TestAShotSavesItsRefinedVideoWithItsFirstPassesSound(t *testing.T) {
	t.Parallel()
	clip, sound := Ref2VAClips{First: "first", Upscaled: "upscaled", Refined: "refined"}.Saved()
	if clip != "refined" || sound != "first" {
		t.Fatalf("a shot's decode takes %s for its video and %s for its sound, want the refined clip and the first pass", clip, sound)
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
