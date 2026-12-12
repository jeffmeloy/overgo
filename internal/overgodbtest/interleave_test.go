package overgodbtest

import (
	"context"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCommitDuringWalkCommitsAtTheWalksSecondRead holds the write to its
// point: the walk's first read answers before it, its second after it, and
// a third read does not write again.
func TestCommitDuringWalkCommitsAtTheWalksSecondRead(t *testing.T) {
	store := Open(t, t.TempDir())
	id := testutil.ArtifactID(t, artifact.KindDataset, "walked")
	writes := 0
	walk, wrote := CommitDuringWalk(t, func(ctx context.Context) {
		writes++
		testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/walked", Artifacts: []artifact.Descriptor{{ID: id}}}))(t)
	})
	for read, want := range []bool{false, true, true} {
		_, found, err := store.Artifact(walk, id)
		testcheck.NoError(t, err)
		if found != want || wrote() != (read > 0) {
			t.Fatalf("read %d found the write %t (wrote %t), want %t", read+1, found, wrote(), want)
		}
	}
	if writes != 1 {
		t.Fatalf("the write ran %d times, want once", writes)
	}
}
