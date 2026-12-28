package trainingdata_test

import (
	"fmt"

	"slices"

	"testing"
	"time"

	"overgo/internal/dataset"

	"overgo/internal/trainingdata"
)

func TestSplitAssignerChecksGroupPower(t *testing.T) {
	t.Parallel()
	records := func(sizes ...int) []dataset.Record {
		var rows []dataset.Record
		for opening, size := range sizes {
			for range size {
				rows = append(rows, dataset.Record{ID: fmt.Sprint(len(rows)), Group: fmt.Sprint(opening)})
			}
		}
		return rows
	}
	budget := trainingdata.SplitBudget{PerRecord: 3 * time.Second, PerPass: 20 * time.Second, Target: 1, MinimumGroups: 6}
	for _, size := range []int{7, 5} {
		// A seven-record opening exceeds the entire cap. A five-record
		// opening fits on its own but would crowd out five other signs.
		rows := records(size, 1, 1, 1, 1, 1, 1)
		split, err := budget.AssignSplit(rows)
		if err != nil || split.Groups != 7 || split.HeldoutGroups != 6 || split.RecordCap != 6 || len(split.Heldout) != 6 || len(split.Training) != size ||
			!slices.Equal(split.Training, rows[:size]) || size == 7 && (split.OversizeGroups != 1 || split.OversizeRecords != 7) || size == 5 && split.OversizeGroups != 0 {
			t.Fatalf("opening size %d gave %+v, %v", size, split, err)
		}
		slices.Reverse(rows)
		again, err := budget.AssignSplit(rows)
		if err != nil || !slices.Equal(again.Heldout, split.Heldout) {
			t.Fatalf("changed draw after reversing rows: %+v, %v", again, err)
		}
	}
	for _, rows := range [][]dataset.Record{records(1, 1, 1, 1, 1, 1), records(2, 2, 2, 2, 2, 2, 2), records(7, 7, 1, 1, 1, 1, 1)} {
		if split, err := budget.AssignSplit(rows); err == nil || len(split.Heldout) > 6 || len(split.Training) == 0 {
			t.Fatalf("impossible split %+v, %v", split, err)
		}
	}
	rows := records(1, 1, 1, 1, 1, 1, 1)
	for _, pass := range []time.Duration{-1, 0, time.Second, 18*time.Second - 1} {
		budget.PerPass = pass
		if split, err := budget.AssignSplit(rows); err == nil || split.RecordCap >= 6 {
			t.Fatalf("raised %v budget: %+v, %v", pass, split, err)
		}
	}
	budget.PerPass, budget.PerRecord = time.Minute, 0
	if _, err := budget.AssignSplit(rows); err == nil {
		t.Fatal("accepted unmeasured scoring cost")
	}
}
