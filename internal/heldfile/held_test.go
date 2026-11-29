package heldfile

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestHeldFileHashesOncePerSession holds Set.Own to hashing each owned file once per session without reopening it on
// repeated Identity calls, and re-reading after its owner releases it (cross-platform contract alongside the Windows
// share-delete test in held_windows_test.go).
func TestHeldFileHashesOncePerSession(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	modelFile := filepath.Join(root, "model", "weights.safetensors")
	testutil.WriteTextFile(t, root, "model/weights.safetensors", "first weights", 0o600)
	opens := 0
	set := &Set{Open: func(path string) (*os.File, error) {
		opens++
		return open(path)
	}}
	release := testcheck.Must(set.Own(filepath.Join(root, "model")))(t)
	first := testcheck.Must(set.Identity(modelFile))(t)
	if opens != 1 {
		t.Fatalf("first Identity opened %d times; want 1", opens)
	}
	second := testcheck.Must(set.Identity(modelFile))(t)
	if second != first || opens != 1 {
		t.Fatalf("second Identity while owned returned %v with %d opens; want %v with 1 open", second, opens, first)
	}
	testcheck.NoError(t, release())
	testutil.WriteTextFile(t, root, "model/weights.safetensors", "updated weights", 0o600)
	after := testcheck.Must(set.Identity(modelFile))(t)
	if after == first || opens != 2 {
		t.Fatalf("Identity after release returned %v with %d opens; want new digest with 2 opens", after, opens)
	}
}
