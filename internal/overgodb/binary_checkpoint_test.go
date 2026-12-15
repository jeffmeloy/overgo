package overgodb

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// writtenBinaryMagic is the magic a binary checkpoint member opens with, as the writer writes it.
const writtenBinaryMagic = "OVGCKBN1"

// binaryMemberForm says a member's document is a binary one.
func binaryMemberForm(document []byte) bool {
	return bytes.HasPrefix(document, []byte(writtenBinaryMagic))
}

// editBinaryMember rewrites a binary member's version and sequence by edit, its layout read as the writer lays it out:
// the magic, the name as a length and its bytes, then the version and the sequence, each a varint.
func editBinaryMember(t *testing.T, document []byte, edit func(version, sequence *uint64)) []byte {
	t.Helper()
	rest, binaryForm := bytes.CutPrefix(document, []byte(writtenBinaryMagic))
	length, read := binary.Uvarint(rest)
	if !binaryForm || read <= 0 || uint64(len(rest)-read) < length {
		t.Fatal("the member is no binary member")
	}
	name, rest := rest[read:read+int(length)], rest[read+int(length):]
	version, read := binary.Uvarint(rest)
	rest = rest[read:]
	sequence, read := binary.Uvarint(rest)
	rest = rest[read:]
	edit(&version, &sequence)
	edited := binary.AppendUvarint([]byte(writtenBinaryMagic), length)
	edited = append(edited, name...)
	edited = binary.AppendUvarint(binary.AppendUvarint(edited, version), sequence)
	return append(edited, rest...)
}

// trunkRefuses says the reader before binary checkpoints refuses a member: it reads a header line of JSON, then the
// body, so a member whose first line is no such header is refused, and the generation with it.
func trunkRefuses(document []byte) bool {
	line, _, found := bytes.Cut(document, []byte{'\n'})
	var header checkpointHeader
	return !found || strictjson.DecodeBytes(line, &header) != nil
}

// TestABinaryCheckpointOpensWithoutDecodingJSON holds a snapshot to writing its generation as binary members: every
// member opens with the binary magic and holds no JSON header, so an open decodes no JSON, and the open anchored at
// that generation answers every facet as the journal replayed alone does. The checkpoints had been JSON, which every
// open parsed: 199.1 MiB of it at the data root's store, where its binary form is 77.9 MB, and an open spent 1.7 s of
// processor time where it spends 0.6 s (store-checkpoints).
func TestABinaryCheckpointOpensWithoutDecodingJSON(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	copyScaleCorpus(t, root)
	writer := testcheck.Must(Create(root))(t)
	testcheck.Must(writer.Snapshot(t.Context()))(t)
	testcheck.NoError(t, writer.Close())
	generation := newestCheckpoints(t, root)
	for _, registered := range projections(new(catalogState)) {
		document := testcheck.Must(os.ReadFile(filepath.Join(generation, registered.name+checkpointExtension)))(t)
		if !binaryMemberForm(document) || !trunkRefuses(document) {
			t.Errorf("member %s opens with %q, want the binary magic and no JSON header", registered.name, document[:min(len(document), len(writtenBinaryMagic))])
		}
	}
	anchored := testcheck.Must(OpenReadOnly(root))(t)
	defer anchored.Close()
	if replay := anchored.SnapshotReplay(); !replay.Loaded || replay.Fallback != "" {
		t.Fatalf("the open was not anchored at the binary generation: %+v", replay)
	}
	journalOnly := t.TempDir()
	copyCorpusFile(t, filepath.Join(root, storeFilename), filepath.Join(journalOnly, storeFilename))
	copyCorpusTree(t, filepath.Join(root, blobDirectory), filepath.Join(journalOnly, blobDirectory))
	copyCorpusTree(t, filepath.Join(root, segmentDirectory), filepath.Join(journalOnly, segmentDirectory))
	replayed := testcheck.Must(OpenReadOnly(journalOnly))(t)
	defer replayed.Close()
	if catalogDigest(t, anchored.state) != catalogDigest(t, replayed.state) {
		t.Fatal("the binary generation answers otherwise than the journal replayed alone")
	}
}

// writtenJSONTwin names the JSON generation a writer writes beside a binary one at the same anchor.
const writtenJSONTwin = "-json"

// TestATrunkRollbackOpensTheJSONTwinWithNoReplay holds the writer to writing, while a store holds a JSON generation,
// that generation's twin beside each binary one at the same anchor, both from the state in memory: the two decode to
// one projection at one anchor; the trunk before binary checkpoints, which takes the newest name and reads JSON
// members only, takes the twin, loads it at the head with nothing to replay, and answers every facet as the binary
// open does; the older JSON generation goes; and a store made since, which holds none, writes binary only.
func TestATrunkRollbackOpensTheJSONTwinWithNoReplay(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	copyScaleCorpus(t, root)
	state, anchor, loaded, reason := loadProjectionCheckpoints(root)
	if !loaded {
		t.Fatal(reason)
	}
	// The store as one written before binary checkpoints holds it: its generation as JSON.
	testcheck.NoError(t, os.RemoveAll(filepath.Join(root, checkpointDirectory)))
	writeJSONCheckpoints(t, root, checkpointGeneration(anchor.sequence), &state, anchor)
	writer := testcheck.Must(Create(root))(t)
	commitTail(t, writer, "rollback/tail", 3)
	testcheck.Must(writer.Snapshot(t.Context()))(t)
	commitTail(t, writer, "rollback/later", 2)
	testcheck.Must(writer.Snapshot(t.Context()))(t)
	head, sequence := writer.Head()
	testcheck.NoError(t, writer.Close())

	parent := filepath.Join(root, checkpointDirectory)
	binaryGeneration := checkpointGeneration(sequence)
	var names []string
	for _, entry := range testcheck.Must(os.ReadDir(parent))(t) {
		names = append(names, entry.Name())
	}
	if !slices.Equal(names, []string{binaryGeneration, binaryGeneration + writtenJSONTwin}) {
		t.Fatalf("after two snapshots the checkpoints hold %v, want the binary generation at the head and its JSON twin", names)
	}
	binaryState, binaryAnchor, binaryLoaded, reason := loadCheckpointSet(checkpointMembers(root, binaryGeneration))
	jsonState, jsonAnchor, jsonLoaded, jsonReason := loadCheckpointSet(checkpointMembers(root, binaryGeneration+writtenJSONTwin))
	if !binaryLoaded || !jsonLoaded || binaryAnchor != jsonAnchor || catalogDigest(t, binaryState) != catalogDigest(t, jsonState) {
		t.Fatalf("the twins decode to other projections or anchors: %s / %s", reason, jsonReason)
	}

	// The trunk's reader: the newest name first, every member a JSON header line then its body.
	slices.Sort(names)
	trunkGeneration := names[len(names)-1]
	for _, registered := range projections(new(catalogState)) {
		document := testcheck.Must(os.ReadFile(filepath.Join(parent, trunkGeneration, registered.name+checkpointExtension)))(t)
		if trunkRefuses(document) {
			t.Fatalf("the trunk takes %s first and refuses its member %s", trunkGeneration, registered.name)
		}
	}
	trunkState, trunkAnchor, trunkLoaded, trunkReason := loadCheckpointSet(checkpointMembers(root, trunkGeneration))
	binaryOpen := testcheck.Must(OpenReadOnly(root))(t)
	defer binaryOpen.Close()
	if !trunkLoaded || trunkAnchor.sequence != sequence || trunkAnchor.head != head || catalogDigest(t, trunkState) != catalogDigest(t, binaryOpen.state) {
		t.Fatalf("the trunk opens %s at sequence %d of %d (%s), or answers otherwise than the binary open", trunkGeneration, trunkAnchor.sequence, sequence, trunkReason)
	}

	fresh := testcheck.Must(Create(t.TempDir()))(t)
	commitTail(t, fresh, "fresh", 1)
	info := testcheck.Must(fresh.Snapshot(t.Context()))(t)
	defer fresh.Close()
	if left := testcheck.Must(os.ReadDir(filepath.Dir(info.Path)))(t); len(left) != 1 || left[0].Name() != filepath.Base(info.Path) {
		t.Fatalf("a store made since binary checkpoints holds %v after a snapshot, want its binary generation alone", left)
	}
}

// commitTail commits count small batches under key, a tail past the store's newest checkpoint.
func commitTail(t *testing.T, store *Store, key string, count int) {
	t.Helper()
	for ordinal := range count {
		name := fmt.Sprintf("%s/%d", key, ordinal)
		content := retentionContent(t, artifact.KindEvidence, name)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: name, Contents: []artifact.Content{content}}))(t)
	}
}

// TestInterruptedFormatChangeKeepsRollback covers a snapshot at the existing
// head interrupted with a JSON member left. A mixed generation cannot
// serve as a binary checkpoint or turn off compatibility on the next snapshot.
func TestInterruptedFormatChangeKeepsRollback(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	copyScaleCorpus(t, root)
	state, anchor, ok, reason := loadProjectionCheckpoints(root)
	if !ok {
		t.Fatal(reason)
	}
	gen := checkpointGeneration(anchor.sequence)
	twin := gen + writtenJSONTwin
	writeJSONCheckpoints(t, root, twin, &state, anchor)
	parent := filepath.Join(root, checkpointDirectory)
	name := "aliases" + checkpointExtension
	member := testcheck.Must(os.ReadFile(filepath.Join(parent, twin, name)))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(parent, gen, name), member, storeFileMode))
	if _, _, loaded, _ := loadCheckpointSet(checkpointMembers(root, gen)); loaded {
		t.Error("a mix of binary and JSON members was accepted as a generation")
	}
	writer := testcheck.Must(Create(root))(t)
	defer writer.Close()
	// A crash during publication may have left no complete JSON twin.
	testcheck.NoError(t, os.RemoveAll(filepath.Join(parent, twin)))
	testcheck.Must(writer.Snapshot(t.Context()))(t)
	if _, _, loaded, why := loadCheckpointSet(checkpointMembers(root, twin)); !loaded {
		t.Fatalf("a retry lost the old reader's checkpoint: %s", why)
	}
}

// TestAnUnreadableMemberStopsCheckpointReplacement keeps an inspection
// failure from silently retiring a generation that might require rollback.
func TestAnUnreadableMemberStopsCheckpointReplacement(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writer := testcheck.Must(Create(root))(t)
	defer writer.Close()
	commitTail(t, writer, "inspect", 1)
	info := testcheck.Must(writer.Snapshot(t.Context()))(t)
	blocked := filepath.Join(filepath.Dir(info.Path), checkpointGeneration(0), "aliases"+checkpointExtension)
	testcheck.NoError(t, os.MkdirAll(blocked, storeDirectoryMode))
	commitTail(t, writer, "retry", 1)
	if _, err := writer.Snapshot(t.Context()); err == nil {
		t.Fatal("snapshot silently replaced an unreadable checkpoint generation")
	}
	testcheck.Must(os.Stat(info.Path))(t)
	testcheck.NoError(t, os.Remove(blocked))
	testcheck.Must(writer.Snapshot(t.Context()))(t)
}
