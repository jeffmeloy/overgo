package overgodb

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/metrics"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// catalogDigest reduces every facet to one deterministic digest:
// artifacts in sequence order with manifests and content locators,
// sorted aliases, sorted lineage and causality, sorted locations, and the
// ordered commit record. Two states with equal digests answer every
// catalog read identically.
func catalogDigest(t *testing.T, state catalogState) string {
	t.Helper()
	hash := sha256.New()
	write := func(format string, values ...any) { fmt.Fprintf(hash, format, values...) }
	for _, id := range state.artifacts.bySequence {
		record, ok := state.artifacts.record(id)
		if !ok {
			t.Fatalf("sequence index names unknown artifact %s", id)
		}
		write("artifact/%s/%d/%s/%s/%d\n", id, record.descriptor.Size,
			record.descriptor.MediaType, record.descriptor.Schema, record.sequence)
		if record.hasManifest {
			write("manifest/%s/%d\n", record.manifest.ID, len(record.manifest.Components))
		}
		if locator, ok := state.contents.locator(id); ok {
			write("content/%s/%d/%d/%d\n", id, locator.offset, locator.size, locator.sequence)
		}
		for _, key := range state.lineage.parentsOf(id) {
			write("lineage/%s/%s/%s\n", key.child, key.parent, key.relation)
		}
		if link, found := state.causality.records[id]; found {
			write("causality/%s/%s/%s/%s/%v\n", link.Execution, link.Root, link.Trigger, link.Subject, link.Motivation)
		}
		for _, location := range state.locations.of(id) {
			write("location/%s/%s/%s\n", id, location.Kind, location.Value)
		}
	}
	names := make([]string, 0, state.aliases.count())
	state.aliases.each(func(name string, _ artifact.ID) { names = append(names, name) })
	slices.Sort(names)
	for _, name := range names {
		target, _ := state.aliases.resolve(name)
		write("alias/%s/%s\n", name, target)
	}
	for _, commit := range state.commits.all() {
		write("commit/%s/%s/%d\n", commit.key, commit.id, commit.sequence)
	}
	return hex.EncodeToString(hash.Sum(nil))
}

// TestCatalogFacetReplayEquivalence proves the facet-composed catalog
// is path-independent on the deterministic corpus: the state built by
// live commits, the state replayed from the journal alone, and the
// state loaded through the snapshot answer every facet identically. It counts
// the goroutines an open starts to decode (decodesOnEveryProcessor).
func TestCatalogFacetReplayEquivalence(t *testing.T) {
	// Serial: it counts the goroutines the process starts, so no test may start one beside it.
	root := t.TempDir()
	head, _, _ := copyScaleCorpus(t, root)

	live := testcheck.Must(Create(root))(t)
	defer live.Close()
	snapshotReplay := live.SnapshotReplay()
	if !snapshotReplay.Loaded {
		t.Fatalf("snapshot-loaded path unavailable: %+v", snapshotReplay)
	}
	snapshotDigest := catalogDigest(t, live.state)
	liveHead, _ := live.Head()
	if liveHead != head {
		t.Fatalf("snapshot path head %s, corpus %s", liveHead, head)
	}

	logRoot := t.TempDir()
	copyCorpusFile(t, live.log.file.Name(), logRoot+"/"+storeFilename)
	copyCorpusTree(t, filepath.Join(root, blobDirectory), filepath.Join(logRoot, blobDirectory))
	copyCorpusTree(t, filepath.Join(root, segmentDirectory), filepath.Join(logRoot, segmentDirectory))
	logOnly := testcheck.Must(OpenReadOnly(logRoot))(t)
	defer logOnly.Close()
	if logOnly.SnapshotReplay().Loaded {
		t.Fatal("journal-only path unexpectedly loaded a snapshot")
	}
	logDigest := catalogDigest(t, logOnly.state)

	if snapshotDigest != logDigest {
		t.Fatalf("facet state diverges by construction path:\nsnapshot %s\njournal  %s", snapshotDigest, logDigest)
	}

	decodesOnEveryProcessor(t, root, live)
}

// decodesOnEveryProcessor counts, by the goroutines the process starts (/sched/goroutines-created), the decoding an
// open hands to other processors. A restore decodes a member's entries in a part on each processor, and the replay
// decodes each frame past the checkpoint on a goroutine of its own, ahead of the one that applies. Decoding one at a
// time on the goroutine that opens starts none. A count of work, it does not move with the machine's load.
func decodesOnEveryProcessor(t *testing.T, root string, live *Store) {
	t.Helper()
	processors := runtime.GOMAXPROCS(0)
	generation := newestCheckpoints(t, root)
	for _, registered := range projections(new(catalogState)) {
		document := testcheck.Must(os.ReadFile(filepath.Join(generation, registered.name+checkpointExtension)))(t)
		_, body, _ := bytes.Cut(document, []byte{'\n'})
		// entries is what the member decodes in parts: its array, or lineage's identities.
		var entries []json.RawMessage
		if registered.name == "lineage" {
			var lineage struct {
				IDs []json.RawMessage `json:"ids"`
			}
			testcheck.NoError(t, json.Unmarshal(body, &lineage))
			entries = lineage.IDs
		} else {
			testcheck.NoError(t, json.Unmarshal(body, &entries))
		}
		started := goroutinesStarted(t, func() { testcheck.NoError(t, registered.view.restore(body)) })
		// A member with entries searches for them in a part a processor, and decodes them in another.
		if want := min(processors, len(entries)) * 2; len(entries) != 0 && started < uint64(want) {
			t.Errorf("restoring the %s member's %d entries started %d goroutines, want at least %d: a part a processor to find the entries and one to decode them",
				registered.name, len(entries), started, want)
		}
	}

	// Frames past the checkpoint, more than the replay reads ahead of the one that applies.
	for record := range processors + 2 {
		id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("decoded-ahead-%d", record))
		testcheck.Must(live.Commit(t.Context(), artifact.Batch{Key: fmt.Sprintf("decoded-ahead/%d", record), Artifacts: []artifact.Descriptor{{ID: id}}}))(t)
	}
	_, anchor, loaded, reason := loadProjectionCheckpoints(root)
	if !loaded {
		t.Fatal(reason)
	}
	var applied []uint64
	started := goroutinesStarted(t, func() {
		log, _, err := openRecordLog(root, true, anchor, func(record logRecord) error {
			applied = append(applied, record.sequence)
			return nil
		})
		testcheck.NoError(t, err)
		testcheck.NoError(t, log.Close())
	})
	if len(applied) != processors+2 || !slices.IsSorted(applied) || applied[0] != anchor.sequence+1 {
		t.Fatalf("the replay past the checkpoint at %d applied the frames %v, want the %d after it in order", anchor.sequence, applied, processors+2)
	}
	if started < uint64(len(applied)) {
		t.Errorf("replaying %d frames started %d goroutines, want one a frame at least: a frame decodes on the goroutine that applies it", len(applied), started)
	}
}

// goroutinesStarted counts the goroutines the process starts while work runs.
func goroutinesStarted(t *testing.T, work func()) uint64 {
	t.Helper()
	sample := []metrics.Sample{{Name: "/sched/goroutines-created:goroutines"}}
	metrics.Read(sample)
	before := sample[0].Value.Uint64()
	work()
	metrics.Read(sample)
	return sample[0].Value.Uint64() - before
}
