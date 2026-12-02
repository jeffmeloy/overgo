package plan

import (
	"slices"
	"testing"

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
