package latentvideo

import "testing"

// A shot's decode takes its refined clip for the video and its first pass for the sound, as BookStudio's graph saves
// them (LTXVSeparateAVLatent). The evaluate verb and the served route both decode what Saved names.
func TestAShotSavesItsRefinedVideoWithItsFirstPassesSound(t *testing.T) {
	t.Parallel()
	clip, sound := Ref2VAClips{First: "first", Upscaled: "upscaled", Refined: "refined"}.Saved()
	if clip != "refined" || sound != "first" {
		t.Fatalf("a shot's decode takes %s for its video and %s for its sound, want the refined clip and the first pass", clip, sound)
	}
}
