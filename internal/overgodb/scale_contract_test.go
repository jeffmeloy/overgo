package overgodb

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// Scale fixture extents. The corpus is exact and re-derivable: content
// bytes come from a hash of the commit ordinal, so two builds of the
// corpus are bitwise-identical stores. The extents bound the fixture's
// wall time; the measurements they produce are reported, never
// asserted, so a measured value can never become a hidden threshold.
const (
	// scaleCorpusCommits is the fixture's transaction extent: large
	// enough that replay, snapshot, and journal measurements dominate
	// per-call noise, small enough for the fast-correctness lane.
	scaleCorpusCommits = 512
	// scaleContentBytes is each artifact's content extent; with the
	// commit count it fixes the corpus's exact content volume.
	scaleContentBytes = 4096
	// scaleAliasStride binds an alias on every stride-th commit so the
	// corpus exercises alias state without alias count dominating.
	scaleAliasStride = 8
)

type scaleCorpus struct {
	root, snapshot string
	head           artifact.CommitID
	latencies      []time.Duration
	contentBytes   uint64
}

// buildScaleCorpus retains actual commit timing; copied fixtures never claim it.
func buildScaleCorpus(ctx context.Context, root string) (scaleCorpus, error) {
	scaleCorpusBuilds.Add(1)
	store, err := Create(root)
	if err != nil {
		return scaleCorpus{}, err
	}
	defer store.Close()
	latencies := make([]time.Duration, 0, scaleCorpusCommits)
	var contentBytes uint64
	var previous artifact.ID
	for ordinal := range scaleCorpusCommits {
		content := scaleContent(ordinal)
		id, err := artifact.IdentifyBytes(artifact.KindRun, content)
		if err != nil {
			return scaleCorpus{}, err
		}
		descriptor := artifact.Descriptor{
			ID: id, Size: uint64(len(content)), MediaType: "application/octet-stream",
		}
		batch := artifact.Batch{
			Key:       fmt.Sprintf("scale/%d", ordinal),
			Artifacts: []artifact.Descriptor{descriptor},
			Contents:  []artifact.Content{{Descriptor: descriptor, Data: content}},
		}
		if previous.Valid() {
			batch.Lineage = []artifact.Lineage{{Child: id, Parent: previous, Relation: artifact.RelationDerivedFrom}}
		}
		if ordinal%scaleAliasStride == 0 {
			batch.Aliases = []artifact.AliasBinding{{Name: aliasName(ordinal), Target: id}}
		}
		start := time.Now()
		if _, err := store.Commit(ctx, batch); err != nil {
			return scaleCorpus{}, fmt.Errorf("commit %d: %w", ordinal, err)
		}
		latencies = append(latencies, time.Since(start))
		contentBytes += uint64(len(content))
		previous = id
	}
	snapshot, err := store.Snapshot(ctx)
	if err != nil {
		return scaleCorpus{}, err
	}
	head, _ := store.Head()
	return scaleCorpus{root, snapshot.Path, head, latencies, contentBytes}, nil
}

func aliasName(ordinal int) string { return fmt.Sprintf("scale/alias/%d", ordinal) }

func scaleContent(ordinal int) []byte {
	content := make([]byte, 0, scaleContentBytes)
	seed := sha256.Sum256(fmt.Appendf(nil, "scale-corpus/%d", ordinal))
	for len(content) < scaleContentBytes {
		seed = sha256.Sum256(seed[:])
		content = append(content, seed[:]...)
	}
	return content[:scaleContentBytes]
}

// TestStoreScaleContract pins the store's scale envelope before the
// storage campaign changes it. Assertions are structural only: the
// corpus is bitwise-deterministic across roots, replay reproduces the
// head from the snapshot without fallback, and the catalog answers for
// its population. Replay wall, commit latency, snapshot and journal
// size, resident population, and content-to-metadata ratio are
// measurements, reported in the log for the campaign to compare
// against, never thresholds. The fresh build it measures is held to
// the process's shared corpus (scaleFixture), built at the same time
// as it when no other test has built it yet.
func TestStoreScaleContract(t *testing.T) {
	t.Parallel()
	rootA := t.TempDir()
	var first scaleCorpus
	var building sync.WaitGroup
	var freshErr error
	building.Go(func() { first, freshErr = buildScaleCorpus(t.Context(), rootA) })
	second, sharedErr := scaleFixture()
	building.Wait()
	testcheck.NoError(t, errors.Join(freshErr, sharedErr))
	rootB := second.root
	headA, snapshotPath, latencies, contentBytes := first.head, first.snapshot, first.latencies, first.contentBytes
	if headA != second.head {
		t.Fatalf("corpus is not deterministic: head %s != %s", headA, second.head)
	}
	journalA := fileDigestAt(t, filepath.Join(rootA, "overgodb.log"))
	journalB := fileDigestAt(t, filepath.Join(rootB, "overgodb.log"))
	if journalA != journalB {
		t.Fatal("corpus journals differ bitwise across roots")
	}
	if treeBytes(t, filepath.Join(rootA, segmentDirectory)) != treeBytes(t, filepath.Join(rootB, segmentDirectory)) {
		t.Fatal("corpus sealed segments differ across roots")
	}

	journalInfo := testcheck.Must(os.Stat(filepath.Join(rootA, "overgodb.log")))(t)
	segmentBytes := treeBytes(t, filepath.Join(rootA, segmentDirectory))
	metadataBytes := journalInfo.Size() + segmentBytes
	snapshotInfo := testcheck.Must(os.Stat(snapshotPath))(t)
	snapshotSize := snapshotInfo.Size()

	replayStart := time.Now()
	store := testcheck.Must(OpenReadOnly(rootA))(t)
	defer store.Close()
	replayWall := time.Since(replayStart)
	replay := store.SnapshotReplay()
	if !replay.Loaded || replay.Fallback != "" {
		t.Fatalf("snapshot replay not used: loaded=%v fallback=%q", replay.Loaded, replay.Fallback)
	}
	head, sequence := store.Head()
	if head != headA || sequence != scaleCorpusCommits {
		t.Fatalf("replayed head %s seq %d, built %s seq %d", head, sequence, headA, scaleCorpusCommits)
	}

	ctx := t.Context()
	for ordinal := 0; ordinal < scaleCorpusCommits; ordinal += scaleAliasStride {
		content := scaleContent(ordinal)
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindRun, content))(t)
		target, found, err := store.ResolveAlias(ctx, aliasName(ordinal))
		if err != nil || !found || target != id {
			t.Fatalf("alias %d: found=%v err=%v", ordinal, found, err)
		}
		if ordinal == 0 {
			descriptor, reader, found, err := store.OpenContent(ctx, id)
			if err != nil || !found || descriptor.Size != scaleContentBytes {
				t.Fatalf("content %d: found=%v size=%d err=%v", ordinal, found, descriptor.Size, err)
			}
			replayed := make([]byte, scaleContentBytes)
			if _, err := io.ReadFull(reader, replayed); err != nil {
				t.Fatal(err)
			}
			if sha256.Sum256(replayed) != sha256.Sum256(content) {
				t.Fatalf("content %d does not round-trip", ordinal)
			}
		}
	}

	var totalCommit time.Duration
	worst := latencies[0]
	for _, latency := range latencies {
		totalCommit += latency
		worst = max(worst, latency)
	}
	blobBytes := treeBytes(t, filepath.Join(rootA, blobDirectory))
	t.Logf("scale envelope: commits=%d content_bytes=%d blob_bytes=%d journal_metadata_bytes=%d content_to_metadata=%.3f",
		scaleCorpusCommits, contentBytes, blobBytes, metadataBytes,
		float64(contentBytes)/float64(metadataBytes))
	if blobBytes < int64(contentBytes) {
		t.Fatalf("blob tree %d bytes cannot hold %d content bytes", blobBytes, contentBytes)
	}
	t.Logf("scale envelope: snapshot_bytes=%d replay_wall=%s commit_mean=%s commit_worst=%s",
		snapshotSize, replayWall, totalCommit/scaleCorpusCommits, worst)
}

func treeBytes(t *testing.T, root string) int64 {
	t.Helper()
	var total int64
	if _, statErr := os.Stat(root); errors.Is(statErr, fs.ErrNotExist) {
		return 0
	}
	err := filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		total += info.Size()
		return nil
	})
	testcheck.NoError(t, err)
	return total
}

func fileDigestAt(t *testing.T, path string) string {
	t.Helper()
	data := testcheck.Must(os.ReadFile(path))(t)
	digest := sha256.Sum256(data)
	return hex.EncodeToString(digest[:])
}
