package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/loop"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// coveredCycle answers that the last publication covers every cell a cycle measures (cycleDue).
func coveredCycle() (plan.CycleDue, error) {
	return plan.CycleDue{Record: "scorecard-covered.json", Commit: "fc0a24612d07aaaa"}, nil
}

// TestAFailedCycleKeepsItsCredit checks that only phase progress is
// cleared on a decision. Successful cells stand until their inputs move.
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
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: planPath, store: store, due: coveredCycle}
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
	if due, why, err := improver.HandStartDue(plan.Dispatch{}); err != nil || due || !strings.Contains(why, "no closing measurement") {
		t.Fatalf("after the failed cycle, with nothing moved, a cycle is due %t (%q, %v); want none until what it measures moves", due, why, err)
	}

	cellsFail = false
	if _, err := loop.Improve(improver); err != nil {
		t.Fatalf("the cycle whose every cell measured: %v", err)
	}
	if _, err := os.Stat(kept); err != nil {
		t.Fatalf("a successful close discarded its input-bound results: %v", err)
	}
}

// TestOnlyAClosingRequestResumesAnInterruptedRun checks the saved phase
// boundary without building or running another cycle.
func TestOnlyAClosingRequestResumesAnInterruptedRun(t *testing.T) {
	t.Parallel()
	repository := emptyCheckout(t)
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), due: coveredCycle}
	state := testcheck.Must(processlock.CycleState.Place(improver.trunk))(t)
	closing := plan.Dispatch{Verify: "go run ./cmd/validate -scorecard"}
	for _, published := range []bool{false, true} {
		testcheck.NoError(t, jsonfile.Write(state, cycleState{Key: "measured", Lanes: true, Published: published}, cycleStateMode))
		if due, _, err := improver.HandStartDue(closing); err != nil || due == published {
			t.Fatalf("published %t, due %t, err %v", published, due, err)
		}
	}
	testcheck.NoError(t, os.WriteFile(state, []byte(`{"key":"incomplete"`), cycleStateMode))
	if _, _, err := improver.HandStartDue(closing); err == nil || !strings.Contains(err.Error(), state) {
		t.Fatalf("a closing request ignored corrupt progress: %v", err)
	}
}
