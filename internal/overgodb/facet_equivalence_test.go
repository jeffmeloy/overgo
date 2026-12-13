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
	"strings"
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
// state loaded through the snapshot answer every facet identically.
func TestCatalogFacetReplayEquivalence(t *testing.T) {
	t.Parallel()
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
}

// TestAnOpenDecodesOnAThreadOfEachCore counts, by the goroutines the process starts (/sched/goroutines-created), the
// threads an open's decoding takes. A checkpoint member's entries are found and decoded in parts, each split working a
// part on the goroutine that splits it and the rest on the process's cores (corepool), a thread of each core: no more
// than the cores less one goroutines a split, two splits a member. Splitting into a part on every processor, both
// threads of every core, started two goroutines a processor and spent about 0.6 s more processor time an open than on
// one thread of each, in the same wall time (un0-processor). The frames past the checkpoint still apply in journal
// order. A count of work, it does not move with the machine's load.
func TestAnOpenDecodesOnAThreadOfEachCore(t *testing.T) {
	// Serial: it counts the goroutines the process starts, so no test may start one beside it.
	root := t.TempDir()
	copyScaleCorpus(t, root)
	live := testcheck.Must(Create(root))(t)
	defer live.Close()
	cores := min(machineCores(t), runtime.GOMAXPROCS(0))
	generation := newestCheckpoints(t, root)
	for _, registered := range projections(new(catalogState)) {
		document := testcheck.Must(os.ReadFile(filepath.Join(generation, registered.name+checkpointExtension)))(t)
		_, body, _ := bytes.Cut(document, []byte{'\n'})
		if !bytes.HasPrefix(body, []byte("[")) {
			continue
		}
		var decoded []json.RawMessage
		started := goroutinesStarted(t, func() { decoded = testcheck.Must(decodeCheckpointEntries[json.RawMessage](body))(t) })
		var whole []json.RawMessage
		testcheck.NoError(t, json.Unmarshal(body, &whole))
		if len(decoded) != len(whole) {
			t.Errorf("the %s member decoded %d entries in parts, %d whole", registered.name, len(decoded), len(whole))
		}
		if most := 2 * (cores - 1); started > uint64(most) {
			t.Errorf("decoding the %s member's %d entries started %d goroutines, want at most %d: two splits of %d cores, each working a part on the goroutine that splits it",
				registered.name, len(whole), started, most, cores)
		}
	}

	// Frames past the checkpoint, more than the replay reads ahead of the one that applies.
	frames := runtime.GOMAXPROCS(0) + 2
	for record := range frames {
		id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("decoded-ahead-%d", record))
		testcheck.Must(live.Commit(t.Context(), artifact.Batch{Key: fmt.Sprintf("decoded-ahead/%d", record), Artifacts: []artifact.Descriptor{{ID: id}}}))(t)
	}
	_, anchor, loaded, reason := loadProjectionCheckpoints(root)
	if !loaded {
		t.Fatal(reason)
	}
	var applied []uint64
	log, _, err := openRecordLog(root, true, anchor, func(record logRecord) error {
		applied = append(applied, record.sequence)
		return nil
	})
	testcheck.NoError(t, err)
	testcheck.NoError(t, log.Close())
	if len(applied) != frames || !slices.IsSorted(applied) || applied[0] != anchor.sequence+1 {
		t.Fatalf("the replay past the checkpoint at %d applied the frames %v, want the %d after it in order", anchor.sequence, applied, frames)
	}
}

// machineCores counts the machine's processor cores as its topology names them, read here on its own: a core for each
// set of logical processors that name the same ones as their core's (core_cpus_list, or thread_siblings_list on a
// kernel before it).
func machineCores(t *testing.T) int {
	t.Helper()
	lists := testcheck.Must(filepath.Glob("/sys/devices/system/cpu/cpu[0-9]*/topology/core_cpus_list"))(t)
	if len(lists) == 0 {
		lists = testcheck.Must(filepath.Glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"))(t)
	}
	cores := make(map[string]bool, len(lists))
	for _, list := range lists {
		cores[strings.TrimSpace(string(testcheck.Must(os.ReadFile(list))(t)))] = true
	}
	if len(cores) == 0 {
		t.Fatal("the machine's topology names no processor core")
	}
	return len(cores)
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
