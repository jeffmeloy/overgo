package main

import (
	"errors"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestPublicationReadsTheCellsPhasesChoice holds the run's record of the cells its cells phase chose
// (plan.MeasurementRun.Chosen) to the publication that reads it (run-record-chosen, SQA-527): the loop's own writes of
// the record keep the choice the cells phase's validate wrote, an empty choice as empty, and a cycle begun again after
// its cells phase earned credit gives its publication the same choice without measuring a cell again. At c87ae04a3 the
// loop rewrote the record on the phase's exit without it, so the publication read none and fell back to the list.
// A phase the cycle credits stands in the new run's record with what it kept in the interrupted run's as it ran
// (plan.PhaseRecords): the lanes their packages and the cells their progress, by which validate -check-cycle holds the
// publication to what the cells measured. Credited, both had stood in the record with nothing kept.
func TestPublicationReadsTheCellsPhasesChoice(t *testing.T) {
	t.Parallel()
	for _, chose := range [][]string{{}, {"model:sha256:qwen inference"}} {
		root, state := t.TempDir(), filepath.Join(t.TempDir(), processlock.CycleState.Name())
		var seen [][]string
		cells := 0
		lane := plan.PackageRun{Package: "overgo/internal/plan", Wall: time.Second}
		validate := func(environment []string, arguments ...string) error {
			var record string
			for _, variable := range environment {
				if path, found := strings.CutPrefix(variable, clioptions.MeasurementRunEnvironment+"="); found {
					record = path
				}
			}
			switch strings.Join(arguments, " ") {
			case "-run -lanes -reached":
				return plan.RecordPackage(record, lane)
			case "-run -cells -reached":
				cells++
				testcheck.NoError(t, plan.RecordCells(record, func(progress *plan.CellProgress) {
					progress.Begin(1)
					progress.End(false)
				}))
				return plan.RecordChosen(record, chose)
			case "-scorecard -publish":
				var run plan.MeasurementRun
				testcheck.NoError(t, jsonfile.Decode(record, &run))
				seen = append(seen, run.Chosen)
				if progress := run.Phases[2].Cells; progress == nil || progress.Done != 1 || progress.Total != 1 {
					t.Errorf("choosing %q, publication %d read the cells phase (credited %t) with the progress %+v; want the one cell it ended",
						chose, len(seen), run.Phases[2].Credited, progress)
				}
				if len(seen) == 1 {
					return errors.New("the first publication is cut short")
				}
			}
			return nil
		}
		var credited plan.MeasurementRun
		for range 3 {
			run := &runRecorder{trunk: trunkAt(t, root)}
			run.begin("measured")
			_ = measurePhases(state, "commit|store|obligations", io.Discard, nil, run, validate)
			credited = run.run
		}
		if cells != 1 || len(seen) != 2 {
			t.Fatalf("choosing %q, the cells phase ran %d times and the publication %d; want once and twice, the cells credited when the cycle began again", chose, cells, len(seen))
		}
		for attempt, read := range seen {
			if read == nil || !slices.Equal(read, chose) {
				t.Errorf("choosing %q, publication %d read the choice %q (nil %t); want the cells phase's", chose, attempt+1, read, read == nil)
			}
		}
		lanes, measured, published := credited.Phases[1], credited.Phases[2], credited.Phases[3]
		if !lanes.Credited || !measured.Credited || !published.Credited || !slices.Equal(lanes.Packages, []plan.PackageRun{lane}) || measured.Cells == nil || measured.Cells.Done != 1 {
			t.Errorf("choosing %q, the run that credited every phase recorded the lanes %+v and the cells %+v; want each credited with what it kept when it ran", chose, lanes, measured)
		}
	}
}
