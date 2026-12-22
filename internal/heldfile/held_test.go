package heldfile

import (
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestHeldFileHashesOncePerSession checks the held handle and byte count
// on a persisted claim, a changed file and its next cold request.
func TestHeldFileHashesOncePerSession(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	modelFile := filepath.Join(root, "model", "weights.safetensors")
	testcheck.WriteTextFile(t, root, "model/weights.safetensors", "first weights", 0o600)
	opens := 0
	set := &Set{Open: func(path string) (*os.File, error) {
		opens++
		return open(path)
	}}
	// A real persisted tensor digest crosses the same boundary as a model
	// journey. The sidecar must keep the handle without streaming its bytes.
	store := overgodbtest.Open(t, t.TempDir())
	memo := discovery.NewMemo()
	_, _, err := memo.Identify(t.Context(), modelFile, artifact.KindTensorSet)
	testcheck.NoError(t, err)
	testcheck.NoError(t, discovery.PublishMemo(t.Context(), store, memo))
	snapshot := filepath.Join(root, "memo")
	if !testcheck.Must(discovery.WriteMemo(t.Context(), store, snapshot))(t) {
		t.Fatal("missing digest document")
	}
	loaded := discovery.LoadMemo(t.Context(), overgodbtest.OpenReadOnly(t, snapshot))
	testcheck.NoError(t, loaded.Unread())
	set.Use(loaded.IdentifyHeld)
	release := testcheck.Must(set.Own(filepath.Join(root, "model")))(t)
	first := testcheck.Must(set.Identity(modelFile))(t)
	handle := set.files[modelFile].file
	offset := testcheck.Must(handle.Seek(0, io.SeekCurrent))(t)
	if opens != 1 || offset != 0 || first != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("first weights")))(t) {
		t.Fatalf("memo hit returned %v with %d opens and %d bytes streamed", first, opens, offset)
	}
	second := testcheck.Must(set.Identity(modelFile))(t)
	if second != first || opens != 1 {
		t.Fatalf("second Identity while owned returned %v with %d opens; want %v with 1 open", second, opens, first)
	}
	testcheck.NoError(t, release())
	if _, err := handle.Stat(); !errors.Is(err, fs.ErrClosed) {
		t.Fatalf("handle after release: %v", err)
	}
	release = testcheck.Must(set.Own(""))(t)
	testcheck.WriteTextFile(t, root, "model/weights.safetensors", "updated weights", 0o600)
	after := testcheck.Must(set.Identity(modelFile))(t)
	offset = testcheck.Must(set.files[modelFile].file.Seek(0, io.SeekCurrent))(t)
	if after == first || opens != 2 || offset != int64(len("updated weights")) {
		t.Fatalf("memo miss returned %v with %d opens and %d bytes streamed", after, opens, offset)
	}
	testcheck.NoError(t, release())
	release = testcheck.Must(set.Own(""))(t)
	if again := testcheck.Must(set.Identity(modelFile))(t); again != after || testcheck.Must(set.files[modelFile].file.Seek(0, io.SeekCurrent))(t) != 0 {
		t.Fatal("the new digest was not reused across requests")
	}
	testcheck.NoError(t, release())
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
	testcheck.WriteTextFile(t, root, "model/adapter.safetensors", "0123456789abcdef", 0o600)
	opens := 0
	set := &Set{Open: func(path string) (*os.File, error) {
		opens++
		return open(path)
	}}
	set.Use(discovery.NewMemo().IdentifyHeld)
	release := testcheck.Must(set.Own(filepath.Join(root, "model")))(t)
	defer func() { testcheck.NoError(t, release()) }()

	first := testcheck.Must(set.Identity(modelFile))(t)
	if again := testcheck.Must(set.Identity(modelFile))(t); again != first || opens != 1 {
		t.Fatalf("unchanged file returned %v with %d opens; want %v with 1 open", again, opens, first)
	}

	// Same-size in-place byte flip (the exact mutation TestAKeptMergeFollowsItsAdaptersContent performs).
	old := testcheck.Must(os.Stat(modelFile))(t).ModTime()
	rw := testcheck.Must(os.OpenFile(modelFile, os.O_RDWR, 0))(t)
	testcheck.Must(rw.WriteAt([]byte{'Z'}, 15))(t)
	testcheck.NoError(t, rw.Close())
	testcheck.NoError(t, os.Chtimes(modelFile, old, old))
	flipped := testcheck.Must(set.Identity(modelFile))(t)
	if flipped == first || opens != 2 {
		t.Fatalf("after in-place byte flip, Identity = %v (%d opens); want new digest (2 opens)", flipped, opens)
	}

	// Two passes may have recorded the same weights as a sidecar and
	// a tensor set. Neither name may keep a claim on a replaced inode.
	store := overgodbtest.Open(t, t.TempDir())
	for _, kind := range []artifact.Kind{artifact.KindFile, artifact.KindTensorSet} {
		memo := discovery.NewMemo()
		_, _, err := memo.Identify(t.Context(), modelFile, kind)
		testcheck.NoError(t, err)
		testcheck.NoError(t, discovery.PublishMemo(t.Context(), store, memo))
	}
	loaded := discovery.LoadMemo(t.Context(), store)
	testcheck.NoError(t, loaded.Unread())
	set.Use(loaded.IdentifyHeld)
	beforeReplace := discovery.LoadMemo(t.Context(), store)
	if _, _, hit := loaded.Claim(modelFile); !hit {
		t.Fatal("expected a persisted tensor claim")
	}

	// Atomic rename replacement with same size.
	replacement := filepath.Join(root, "model", "adapter.tmp")
	testcheck.NoError(t, os.WriteFile(replacement, []byte("fedcba9876543210"), 0o600))
	stamp := testcheck.Must(os.Stat(modelFile))(t).ModTime()
	testcheck.NoError(t, os.Chtimes(replacement, stamp, stamp))
	testcheck.NoError(t, os.Rename(replacement, modelFile))
	if _, _, hit := beforeReplace.Claim(modelFile); hit {
		t.Fatal("persisted claim transferred to replacement before first lookup")
	}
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
