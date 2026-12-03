package heldfile

import (
	"errors"
	"io/fs"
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

// TestHeldFileFollowsContentWhenWritersAreNotRefused holds Set.Identity on hosts without mandatory
// write locks (Linux/macOS): an in-place same-size write, an atomic rename replacement, or a
// deletion during an active Own session invalidates the cached handle so callers never observe a
// stale digest.
func TestHeldFileFollowsContentWhenWritersAreNotRefused(t *testing.T) {
	t.Parallel()
	if RefusesWriters {
		return
	}
	root := t.TempDir()
	modelFile := filepath.Join(root, "model", "adapter.safetensors")
	testutil.WriteTextFile(t, root, "model/adapter.safetensors", "0123456789abcdef", 0o600)
	opens := 0
	set := &Set{Open: func(path string) (*os.File, error) {
		opens++
		return open(path)
	}}
	release := testcheck.Must(set.Own(filepath.Join(root, "model")))(t)
	defer func() { testcheck.NoError(t, release()) }()

	first := testcheck.Must(set.Identity(modelFile))(t)
	if again := testcheck.Must(set.Identity(modelFile))(t); again != first || opens != 1 {
		t.Fatalf("unchanged file returned %v with %d opens; want %v with 1 open", again, opens, first)
	}

	// Same-size in-place byte flip (the exact mutation TestAKeptMergeFollowsItsAdaptersContent performs).
	rw := testcheck.Must(os.OpenFile(modelFile, os.O_RDWR, 0))(t)
	testcheck.Must(rw.WriteAt([]byte{'Z'}, 15))(t)
	testcheck.NoError(t, rw.Close())
	flipped := testcheck.Must(set.Identity(modelFile))(t)
	if flipped == first || opens != 2 {
		t.Fatalf("after in-place byte flip, Identity = %v (%d opens); want new digest (2 opens)", flipped, opens)
	}

	// Atomic rename replacement with same size.
	replacement := filepath.Join(root, "model", "adapter.tmp")
	testcheck.NoError(t, os.WriteFile(replacement, []byte("fedcba9876543210"), 0o600))
	testcheck.NoError(t, os.Rename(replacement, modelFile))
	replaced := testcheck.Must(set.Identity(modelFile))(t)
	if replaced == flipped || replaced == first || opens != 3 {
		t.Fatalf("after atomic rename replacement, Identity = %v (%d opens); want new digest (3 opens)", replaced, opens)
	}

	// Deletion returns fs.ErrNotExist instead of a stale cached digest.
	testcheck.NoError(t, os.Remove(modelFile))
	if _, err := set.Identity(modelFile); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("after deletion, Identity err = %v; want fs.ErrNotExist", err)
	}
}
