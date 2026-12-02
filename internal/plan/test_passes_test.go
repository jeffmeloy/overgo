package plan

import (
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

func TestRecordLaneInventoryKeepsLatestCommitOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	rev1Models := []LaneTestEntry{{Package: "./a", Name: "TestB"}, {Package: "./a", Name: "TestA"}}
	testcheck.NoError(t, RecordLaneInventory(root, "rev1", "models", rev1Models))
	testcheck.NoError(t, RecordLaneInventory(root, "rev1", "audio", nil))
	inv1, ok := ReadLaneInventory(root, "rev1")
	if !ok || len(inv1) != 2 || !slices.Equal(inv1["models"], []LaneTestEntry{{Package: "./a", Name: "TestA"}, {Package: "./a", Name: "TestB"}}) {
		t.Fatalf("rev1 inventory = %v (ok=%t), want sorted models and audio lanes", inv1, ok)
	}

	rev2Models := []LaneTestEntry{{Package: "./b", Name: "TestC"}}
	testcheck.NoError(t, RecordLaneInventory(root, "rev2", "models", rev2Models))
	if _, stillHasRev1 := ReadLaneInventory(root, "rev1"); stillHasRev1 {
		t.Fatal("RecordLaneInventory retained older commit rev1 after recording rev2")
	}
	inv2, ok := ReadLaneInventory(root, "rev2")
	if !ok || len(inv2) != 1 || !slices.Equal(inv2["models"], rev2Models) {
		t.Fatalf("rev2 inventory = %v (ok=%t), want rev2 models only", inv2, ok)
	}
}

// TestRecordTestResultsSerializesConcurrentWriters verifies SQA-573: concurrent
// writers (e.g., a landing and a background cycle lane) serialize their
// read-merge-write under the state directory lock so no recorded pass is lost.
func TestRecordTestResultsSerializesConcurrentWriters(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const writers, perWriter = 16, 8
	start := make(chan struct{})
	var group sync.WaitGroup
	errs := make(chan error, writers*perWriter)
	now := time.Now()
	for writer := range writers {
		group.Go(func() {
			<-start
			for item := range perWriter {
				key := PassedTest("overgo/internal/p", fmt.Sprintf("TestW%02dI%02d", writer, item))
				if err := RecordTestResults(root, TestResult{Commit: "abc", Ended: now}, key); err != nil {
					errs <- err
				}
			}
		})
	}
	close(start)
	group.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent RecordTestResults error: %v", err)
	}
	results := ReadTestResults(root)
	if len(results) != writers*perWriter {
		t.Fatalf("kept %d of %d concurrent test results; unlocked read-merge-write dropped passes", len(results), writers*perWriter)
	}
}
