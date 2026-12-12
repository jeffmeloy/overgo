package main

import (
	"errors"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/loop"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPhaseInTheCycleCheckoutReachesTheRunRecord holds the record a cycle gives its phases to the one it keeps: on
// 2026-11-08 the run at fdd4ab1ce named it relative to the main checkout, ".", and each phase, run by go -C in the
// cycle checkout, found no record there, so the failures and packages it recorded were lost and the
// publication could not read the run's failed evaluations.
func TestAPhaseInTheCycleCheckoutReachesTheRunRecord(t *testing.T) {
	t.Parallel()
	kept := testcheck.Must(filepath.Abs(processlock.MeasurementRun.Path(loopWorktree)))(t)
	given := (&runRecorder{root: loopWorktree}).environment()
	if want := clioptions.MeasurementRunEnvironment + "=" + kept; !slices.Equal(given, []string{want}) {
		t.Fatalf("a run kept at %q gives its phases %q, want %q", loopWorktree, given, want)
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
	run := &runRecorder{root: repository}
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
	first, kept, err := plan.ReadMeasurementRun(repository)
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
	second, _, err := plan.ReadMeasurementRun(repository)
	testcheck.NoError(t, err)
	if cells := second.Phases[2]; len(cells.Packages) != 1 || cells.Packages[0].Wall != 2*time.Minute {
		t.Fatalf("the run begun again keeps the cells phase's packages %+v, want its own alone", cells.Packages)
	}
	if second.Filed != 1 || second.Ended.IsZero() || !second.Started.After(first.Started) {
		t.Fatalf("the second run's record = %+v, want the decline it filed and its end", second)
	}
}
