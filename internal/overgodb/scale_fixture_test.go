package overgodb

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

var scaleCorpusBuilds, scaleCorpusCopies atomic.Int64

// scaleFixture is the scale corpus built once a process into the suite's folder (suiteFolder), which every test that
// needs the corpus copies (copyScaleCorpus) and TestStoreScaleContract holds a fresh build to.
var scaleFixture = sync.OnceValues(func() (scaleCorpus, error) {
	folder, err := suiteFolder()
	if err != nil {
		return scaleCorpus{}, err
	}
	root := filepath.Join(folder, "scale-corpus")
	if err := os.Mkdir(root, storeDirectoryMode); err != nil {
		return scaleCorpus{}, err
	}
	return buildScaleCorpus(context.Background(), root)
})

// The process owns one closed source; each test owns a byte copy. A fresh build
// remains in TestStoreScaleContract to measure commits and test determinism.
func copyScaleCorpus(t *testing.T, root string) (artifact.CommitID, string, uint64) {
	t.Helper()
	fixture := testcheck.Must(scaleFixture())(t)
	copyCorpusTree(t, fixture.root, root)
	scaleCorpusCopies.Add(1)
	return fixture.head, filepath.Join(root, checkpointDirectory, filepath.Base(fixture.snapshot)), fixture.contentBytes
}

func TestSharedScaleCorpusIsolation(t *testing.T) {
	t.Parallel()
	first, second := t.TempDir(), t.TempDir()
	head, _, size := copyScaleCorpus(t, first)
	otherHead, _, otherSize := copyScaleCorpus(t, second)
	source := testcheck.Must(scaleFixture())(t).root
	before := drillTreeHash(t, source)
	if head != otherHead || size != otherSize || drillTreeHash(t, first) != before || drillTreeHash(t, second) != before {
		t.Fatal("fixture copies changed the deterministic corpus")
	}
	checkpoint := filepath.Join(newestCheckpoints(t, first), "aliases"+checkpointExtension)
	data := testcheck.Must(os.ReadFile(checkpoint))(t)
	data[len(data)/2] ^= 0xff
	testcheck.NoError(t, os.WriteFile(checkpoint, data, storeFileMode))
	writer := testcheck.Must(Create(first))(t)
	t.Cleanup(func() { _ = writer.Close() })
	if writer.SnapshotReplay().Fallback == "" {
		t.Fatal("damaged private checkpoint did not exercise recovery")
	}
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindRun, []byte("private fixture mutation")))(t)
	if _, err := writer.Commit(t.Context(), artifact.Batch{Key: "fixture/private", Artifacts: []artifact.Descriptor{{ID: id}}}); err != nil {
		t.Fatal(err)
	}
	if current, _ := writer.Head(); current == head {
		t.Fatal("private write did not change its own head")
	}
	reader := testcheck.Must(OpenReadOnly(second))(t)
	t.Cleanup(func() { _ = reader.Close() })
	if current, _ := reader.Head(); current != head || !reader.SnapshotReplay().Loaded {
		t.Fatal("private corruption or write reached a sibling")
	}
	if drillTreeHash(t, source) != before || drillTreeHash(t, second) != before {
		t.Fatal("private mutation changed the source or sibling bytes")
	}
}
