package discovery

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestMemoReusesOnlyUnchangedFiles pins the memo's claim: a remembered digest
// is served only while size and modification time match the hashing stat, and
// any change invalidates it.
func TestMemoReusesOnlyUnchangedFiles(t *testing.T) {
	memo := NewMemo()
	path := filepath.Join(t.TempDir(), "weights.bin")
	testcheck.NoError(t, os.WriteFile(path, []byte("original bytes"), 0o644))
	info := testcheck.Must(os.Stat(path))(t)
	identity := fileIdentity{size: 14, present: true}
	memo.record("key", info, identity)
	remembered, ok := memo.lookup("key", info)
	if !ok || remembered != identity {
		t.Fatalf("unchanged file not reused: %v %v", remembered, ok)
	}
	testcheck.NoError(t, os.WriteFile(path, []byte("changed content!!"), 0o644))
	future := time.Now().Add(2 * time.Second)
	testcheck.NoError(t, os.Chtimes(path, future, future))
	changed := testcheck.Must(os.Stat(path))(t)
	if _, ok := memo.lookup("key", changed); ok {
		t.Fatal("changed file served a stale digest")
	}
	var absent *Memo
	if _, ok := absent.lookup("key", info); ok {
		t.Fatal("nil memo claimed a digest")
	}
	absent.record("key", info, identity)
}

// TestMemoClaimNamesTheRememberedIdentityWithoutReadingTheFile gives a claim
// for the file as hashed, and none for a changed, absent or unremembered one;
// the memo has no copy of the bytes to give it from.
func TestMemoClaimNamesTheRememberedIdentityWithoutReadingTheFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights.gguf")
	testcheck.NoError(t, os.WriteFile(path, []byte("original bytes"), 0o644))
	info := testcheck.Must(os.Stat(path))(t)
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("original bytes")))(t)
	memo := NewMemo()
	if _, _, ok := memo.Claim(path); ok {
		t.Fatal("an empty memo made a claim")
	}
	memo.record(path+"\x00"+artifact.KindTensorSet.String(), info, fileIdentity{id: id, size: 14, present: true})
	claimed, size, ok := memo.Claim(path)
	if !ok || claimed != id || size != 14 {
		t.Fatalf("claim = (%s, %d, %t), want (%s, 14, true)", claimed, size, ok, id)
	}
	if _, _, ok := memo.Claim(filepath.Dir(path)); ok {
		t.Fatal("a directory was claimed")
	}
	if _, _, ok := (*Memo)(nil).Claim(path); ok {
		t.Fatal("a nil memo made a claim")
	}
	future := time.Now().Add(2 * time.Second)
	testcheck.NoError(t, os.Chtimes(path, future, future))
	if _, _, ok := memo.Claim(path); ok {
		t.Fatal("a file with a new modification time kept its claim")
	}
	testcheck.NoError(t, os.Remove(path))
	if _, _, ok := memo.Claim(path); ok {
		t.Fatal("an absent file kept its claim")
	}
}

// TestResolverProbesAreReads holds the asking after a component's recorded file, before its bytes are looked for under
// the model roots, to the read notes a covered run's credit is carried on (SQA-929): a listing that found the file gone
// notes where it asked, so the file's return to its recorded place moves what the run is held by.
func TestResolverProbesAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	recorded := filepath.Join(base, "models", "kept", "model.gguf")
	search := &bytesSearch{identities: map[string]fileIdentity{}}
	if found, err := moved(recorded, dataroot.ForBase(base), artifact.Descriptor{}, search); err != nil || found != "" {
		t.Fatalf("the bytes recorded at an absent file were found at %q: %v", found, err)
	}
	if noted, want := testcheck.Must(dataroot.ReadNotes(notes, base))(t), "models/kept/model.gguf"; !slices.Contains(noted, want) {
		t.Errorf("the asking after the absent recorded %s is not noted; the notes are %q", want, noted)
	}
}
