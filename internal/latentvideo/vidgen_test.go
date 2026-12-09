package latentvideo

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestListCaptionedClips pins the corpus pairing contract: clips pair
// with their manifest captions in deterministic name order, a clip
// without a caption is skipped rather than fabricated, and the limit
// bounds the selection.
func TestListCaptionedClips(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"clip-b.mp4", "clip-a.mp4", "clip-uncaptioned.mp4"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, name), []byte("x"), 0o600))
	}
	manifest := `[{"vid":"clip-a","caption":"a red flower"},{"vid":"clip-b","caption":"a blue door"},{"vid":"absent-clip","caption":"never on disk"}]`
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, vidGenCaptionFile), []byte(manifest), 0o600))
	clips := testcheck.Must(ListCaptionedClips(root, 8))(t)
	if len(clips) != 2 || clips[0].Name != "clip-a" || clips[0].Caption != "a red flower" ||
		clips[1].Name != "clip-b" || clips[1].Caption != "a blue door" {
		t.Fatalf("clips = %+v, want the two captioned clips in name order", clips)
	}
	limited := testcheck.Must(ListCaptionedClips(root, 1))(t)
	if len(limited) != 1 || limited[0].Name != "clip-a" {
		t.Fatalf("limited = %+v", limited)
	}
}
