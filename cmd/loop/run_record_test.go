package main

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/loop"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestACycleFromALinkedWorktreeLocksAndWritesUnderTheTrunk holds a measurement cycle and its run's record to one home
// per repository, the trunk's checkout, whichever worktree starts or reads them (SQA-795): from a linked worktree, a
// cycle waits on the lock the trunk's cycle holds, runs in the trunk's cycle checkout, reads the cycle state the trunk
// keeps as unfinished and removes it and the credit once decided, keeps nothing in the linked worktree's process state
// and registers no worktree nested in it; and loop -status there says the measurement run the trunk keeps. They had
// been kept per checkout, so a cycle from a linked worktree took a lock of its own beside the trunk's running cycle and
// left a nested cycle checkout, and status there said no run.
func TestACycleFromALinkedWorktreeLocksAndWritesUnderTheTrunk(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	repository, commitPlan := closingFixture(t, "")
	commitPlan("kept")
	linked := filepath.Join(t.TempDir(), "linked")
	gitFixture(t, repository, "worktree", "add", "-q", "--detach", linked, "HEAD")
	commit := gitFixture(t, linked, "rev-parse", "HEAD")
	trunk := trunkAt(t, repository)
	testcheck.Must(processlock.StateIgnore.Place(trunk.Checkout()))(t)
	inTrunk := func(name string) string { return filepath.Join(trunk.Checkout(), processlock.StateDirectory, name) }
	improver := improvement{ctx: t.Context(), root: linked, trunk: trunkAt(t, linked), fill: func(string) error { return nil }}

	held := testcheck.Must(processlock.Acquire(inTrunk(processlock.CycleLock.Name()), cycleLockMode))(t)
	if err := improver.inCycle(commit, func(string) error { return nil }); !errors.Is(err, processlock.ErrBusy) {
		t.Errorf("a cycle from a linked worktree while the trunk's cycle holds its lock gave %v; want it refused as busy", err)
	}
	testcheck.NoError(t, held.Close())
	var ranIn string
	testcheck.NoError(t, improver.inCycle(commit, func(checkout string) error { ranIn = checkout; return nil }))
	if want := inTrunk(processlock.Cycle.Name()); ranIn != want {
		t.Errorf("a cycle from a linked worktree ran in %s; want the trunk's cycle checkout %s", ranIn, want)
	}

	testcheck.NoError(t, os.WriteFile(inTrunk(processlock.CycleState.Name()), []byte(`{"key": "`+commit+`", "lanes": true}`), cycleStateMode))
	testcheck.NoError(t, os.WriteFile(inTrunk(processlock.CycleCredit.Name()), []byte(`{}`), cycleStateMode))
	if unfinished, err := improver.unfinished(); err != nil || !unfinished {
		t.Errorf("from a linked worktree the trunk's unfinished cycle reads as unfinished %t (%v); want it unfinished", unfinished, err)
	}
	improver.Fill(commit, true)
	for _, decided := range []string{processlock.CycleState.Name(), processlock.CycleCredit.Name()} {
		if _, err := os.Stat(inTrunk(decided)); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("a cycle from a linked worktree decided and left the trunk's %s (%v); want it removed", decided, err)
		}
	}

	began := time.Now().Add(-time.Minute)
	testcheck.NoError(t, jsonfile.Write(inTrunk(processlock.MeasurementRun.Name()), plan.MeasurementRun{Commit: "fc0a24612d07aaaa", Process: os.Getpid(), Started: began,
		Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
	t.Chdir(linked)
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), linked, trunkAt(t, linked), &said))
	if !strings.Contains(said.String(), "OVERGO MEASUREMENT RUN: measurement run at fc0a24612d07") {
		t.Errorf("loop -status in a linked worktree says\n%s\nwant the measurement run the trunk keeps", said.String())
	}

	if _, err := os.Lstat(filepath.Join(linked, processlock.StateDirectory)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("the linked worktree keeps process state of its own (%v); want none, its cycle's kept in the trunk's", err)
	}
	if registered := gitFixture(t, repository, "worktree", "list", "--porcelain"); strings.Contains(registered, filepath.Join(linked, processlock.StateDirectory)) {
		t.Errorf("git registers a worktree nested in the linked worktree:\n%s", registered)
	}
}

// TestARunRecordsItsEnd runs two improvement cycles and reads the record each
// keeps of itself (plan.MeasurementRun): its commit and process, each phase as
// validate ran it with its verdict, the fill, the rows it filed and its end.
// The second run expects each phase to end after the wall the first recorded
// for it, and the record reads as the hooks print it. A phase's validate is
// given the record, and the test it records as failed while the phase runs, its
// packages and its cells' progress (plan.PhaseRecords) are kept when the phase ends.
func TestARunRecordsItsEnd(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
	measured := gitFixture(t, repository, "rev-parse", "HEAD")
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-run-record")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	published, accuracy := time.Date(2026, time.October, 30, 12, 0, 0, 0, time.UTC), 0.5
	run := &runRecorder{trunk: trunkAt(t, repository)}
	runs := 0
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t), store: store, run: run, fill: func(string) error { return nil }}
	improver.measure = func(_ string, filed func() error) error {
		return measurePhases(filepath.Join(t.TempDir(), processlock.CycleState.Name()), "commit|store|obligations", io.Discard, filed, run, func(environment []string, arguments ...string) error {
			switch strings.Join(arguments, " ") {
			case "-run -cells -reached":
				runs++
				for _, variable := range environment {
					if record, found := strings.CutPrefix(variable, clioptions.MeasurementRunEnvironment+"="); found {
						if err := plan.RecordFailure(record, "overgo/cmd/benchmark TestACellMeasures"); err != nil {
							t.Error(err)
						}
						// Each run's package ran a wall of its own, so a record that kept another run's is seen.
						if err := plan.RecordPackage(record, plan.PackageRun{Package: "overgo/cmd/benchmark", Wall: time.Duration(runs) * time.Minute}); err != nil {
							t.Error(err)
						}
						// Its cells' progress, a record added beside the failures, outlives the phase's end with them.
						if err := plan.RecordCells(record, func(progress *plan.CellProgress) { progress.Begin(2); progress.End(true) }); err != nil {
							t.Error(err)
						}
					}
				}
				return errors.New("a cell refused its measurement")
			case "-scorecard -publish":
				published = published.Add(time.Hour)
				_, err := scorecard.Publish(records, published, scorecard.Record{Commit: measured, Rows: []scorecard.Row{
					scoredRow(t, source, "alpha", recipe.TaskInference, accuracy, 0, scorecard.Cell{Value: 1, Source: source}),
				}})
				return err
			}
			return nil
		})
	}
	phases := func(record plan.MeasurementRun) string {
		var names []string
		for _, phase := range record.Phases {
			verdict := "passed"
			if !phase.Passed {
				verdict = "failed"
			}
			names = append(names, phase.Name+" "+verdict)
		}
		return strings.Join(names, ", ")
	}
	if _, err := loop.Improve(improver); err == nil {
		t.Fatal("a cycle whose cells failed reported none")
	}
	first, kept, err := plan.ReadMeasurementRun(trunkAt(t, repository))
	testcheck.NoError(t, err)
	if !kept || first.Commit != measured || first.Process == 0 || first.Ended.IsZero() || first.Filed != 0 {
		t.Fatalf("the first run's record = %+v (kept %t), want its commit, process and end, filing nothing", first, kept)
	}
	if got, want := phases(first), "preflight passed, lanes passed, cells failed, publication passed, fill passed"; got != want {
		t.Fatalf("the first run's phases = %q, want %q", got, want)
	}
	if cells := first.Phases[2]; !slices.Equal(cells.Failed, []string{"overgo/cmd/benchmark TestACellMeasures"}) || len(first.Phases[1].Failed) != 0 {
		t.Fatalf("the cells phase records failures %v and the lanes %v, want the one test its process recorded, in the cells alone", cells.Failed, first.Phases[1].Failed)
	}
	// What a phase process wrote beside its failures outlives the phase's end and the phases after it.
	if cells := first.Phases[2]; len(cells.Packages) != 1 || cells.Packages[0].Package != "overgo/cmd/benchmark" || cells.Packages[0].Wall != time.Minute {
		t.Fatalf("the run keeps the cells phase's packages %+v, want what its process recorded", cells.Packages)
	}
	if cells := first.Phases[2]; cells.Cells == nil || cells.Cells.Total != 2 || cells.Cells.Done != 1 || cells.Cells.Failed != 1 {
		t.Fatalf("the run keeps the cells phase's progress %+v, want what its process recorded", cells.Cells)
	}
	// The wall a phase ran is whatever the host took, so the report is read for the verdict beside it.
	if report := first.Report(); !strings.Contains(report, "; cells ran ") || !strings.Contains(report, " and did not pass") || !strings.Contains(report, "filing 0 rows") ||
		!strings.Contains(report, "failed: overgo/cmd/benchmark TestACellMeasures") || !strings.Contains(report, "1 of 2 cells ended, 1 failed") {
		t.Fatalf("the first run reads %q", report)
	}

	accuracy = 0.4
	if _, err := loop.Improve(improver); err == nil {
		t.Fatal("a cycle whose cells failed reported none")
	}
	second, _, err := plan.ReadMeasurementRun(trunkAt(t, repository))
	testcheck.NoError(t, err)
	if cells := second.Phases[2]; len(cells.Packages) != 1 || cells.Packages[0].Wall != 2*time.Minute {
		t.Fatalf("the run begun again keeps the cells phase's packages %+v, want its own alone", cells.Packages)
	}
	if second.Filed != 1 || second.Ended.IsZero() || !second.Started.After(first.Started) {
		t.Fatalf("the second run's record = %+v, want the decline it filed and its end", second)
	}
}
