package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/loop"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAFailedCycleKeepsItsCredit holds SQA-688's first half: a cycle whose cells failed reaches its decision, publishing
// and filing what it measured, and keeps the credit of the cells that passed, so the cycle after a fix measures only the
// cells the fix reached and those that failed. It is finished all the same: it does not start again until what it
// measures moves, which it would at once, and for ever, on a failure nothing fixes. A cycle whose every cell measured
// leaves no credit. Fill had removed the credit at any cycle's end, so a rerun after fixing one failing cell measured
// every cell again.
func TestAFailedCycleKeepsItsCredit(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	git("init", "-q", "-b", "master")
	planPath := filepath.Join(repository, "plan.json")
	testcheck.NoError(t, plan.Save(planPath, plan.Plan{Campaign: "improvement", Lane: "master-lead"}))
	git("add", "plan.json")
	git("commit", "-q", "-m", "measured")

	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-failed-cycle")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	published := time.Date(2026, time.December, 8, 12, 0, 0, 0, time.UTC)
	state := filepath.Join(repository, processlock.StateDirectory, processlock.CycleState.Name())
	kept := filepath.Join(repository, processlock.StateDirectory, processlock.CycleCredit.Name())
	failed := errors.New("validate -run -cells: one cell failed")
	cellsFail := true
	surface := func(context.Context, string) (map[string]bool, error) {
		return map[string]bool{"internal/evaluation": true}, nil
	}
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: planPath, store: store, surface: surface, fill: func(string) error { return nil }}
	improver.measure = func(checkout string, _ func() error) error {
		// The cycle passes its lanes, keeps its cells' ends and publishes what it measured, as measureCyclePhases does.
		credit := `{"store": "store", "cells": {"a passing cell's inputs": {"ended": "2026-12-08T00:00:00Z"}}}`
		testcheck.NoError(t, errors.Join(os.WriteFile(state, []byte(`{"key": "measured", "lanes": true}`), cycleStateMode), os.WriteFile(kept, []byte(credit), cycleStateMode)))
		published = published.Add(time.Hour)
		if _, err := scorecard.Publish(records, published, scorecard.Record{Commit: gitFixture(t, checkout, "rev-parse", "HEAD"), Rows: []scorecard.Row{
			scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, scorecard.Cell{Value: 1, Source: source})}}); err != nil {
			return err
		}
		if cellsFail {
			return failed
		}
		return nil
	}
	if _, err := loop.Improve(improver); !errors.Is(err, failed) {
		t.Fatalf("the cycle whose cell failed ended with %v, want its failure", err)
	}
	if _, err := os.Stat(kept); err != nil {
		t.Fatalf("the credit of the cells that passed is gone (%v); want it kept for the cycle after a fix", err)
	}
	if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the failed cycle's state stands (%v); want it removed, the cycle having reached its decision", err)
	}
	if due, why, err := improver.HandStartDue(plan.Dispatch{}); err != nil || due || !strings.Contains(why, "nothing a cycle measures has changed") {
		t.Fatalf("after the failed cycle, with nothing moved, a cycle is due %t (%q, %v); want none until what it measures moves", due, why, err)
	}

	cellsFail = false
	if _, err := loop.Improve(improver); err != nil {
		t.Fatalf("the cycle whose every cell measured: %v", err)
	}
	if _, err := os.Stat(kept); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a cycle whose every cell measured left its credit (%v); want the next to measure afresh", err)
	}
}

// TestFailedCycleFillStrandsNoState holds SQA-738: a cycle that reached its decision removes its state before its fill
// starts, so a fill cut short strands none, and a state that records its publication, as one an earlier fill left, is
// a decided cycle's: with nothing moved, a step no cycle judges starts none. A state cut short before its publication
// continues, and one that cannot be read is an error. The state had gone only once the fill returned, so the fill of
// d0d0199fe, which died at 01:29, left it published and read as unfinished, forcing a whole cycle on any work.
func TestFailedCycleFillStrandsNoState(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	git("init", "-q", "-b", "master")
	planPath := filepath.Join(repository, "plan.json")
	testcheck.NoError(t, plan.Save(planPath, plan.Plan{Campaign: "improvement", Lane: "master-lead"}))
	git("add", "plan.json")
	git("commit", "-q", "-m", "measured")

	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-stranded-state")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	state := filepath.Join(repository, processlock.StateDirectory, processlock.CycleState.Name())
	published := `{"key": "measured", "lanes": true, "cells": true, "published": true, "chosen": null}`
	var duringFill error
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: planPath, store: store,
		surface: func(context.Context, string) (map[string]bool, error) {
			return map[string]bool{"internal/evaluation": true}, nil
		},
		fill: func(string) error {
			_, duringFill = os.Stat(state)
			return nil
		},
		measure: func(checkout string, _ func() error) error {
			testcheck.NoError(t, os.WriteFile(state, []byte(published), cycleStateMode))
			_, err := scorecard.Publish(records, time.Date(2026, time.December, 10, 6, 29, 2, 0, time.UTC), scorecard.Record{Commit: gitFixture(t, checkout, "rev-parse", "HEAD"), Rows: []scorecard.Row{
				scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, scorecard.Cell{Value: 1, Source: source})}})
			return err
		}}
	if _, err := loop.Improve(improver); err != nil {
		t.Fatalf("the cycle: %v", err)
	}
	if !errors.Is(duringFill, os.ErrNotExist) {
		t.Fatalf("the fill ran with the decided cycle's state standing (%v); want it removed before the fill starts", duringFill)
	}

	fix := plan.Dispatch{Item: "a-fix", Step: "do", Verify: "go test ./cmd/loop -count=1"}
	testcheck.NoError(t, os.WriteFile(state, []byte(published), cycleStateMode))
	if due, why, err := improver.HandStartDue(fix); err != nil || due || !strings.Contains(why, "nothing a cycle measures has changed") {
		t.Fatalf("with a published cycle's state stranded, a cycle is due %t (%q, %v); want none, the cycle being decided", due, why, err)
	}
	testcheck.NoError(t, os.WriteFile(state, []byte(`{"key": "measured", "lanes": true, "cells": false, "published": false, "chosen": null}`), cycleStateMode))
	if due, why, err := improver.HandStartDue(fix); err != nil || !due || !strings.Contains(why, "left unfinished") {
		t.Fatalf("with a cycle cut short before its publication, a cycle is due %t (%q, %v); want it continued", due, why, err)
	}
	testcheck.NoError(t, os.WriteFile(state, []byte(`{"key": "measured", "published": tru`), cycleStateMode))
	if due, _, err := improver.HandStartDue(fix); err == nil || !strings.Contains(err.Error(), state) {
		t.Fatalf("with the cycle's state unreadable, a cycle is due %t (%v); want an error naming %s", due, err, state)
	}
}
