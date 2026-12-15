package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPublicationNamesTheCycleThatCreditedItsCells holds the record a measurement run publishes to name the run's
// commit as its cycle exactly when the run's cells phase passed there, or was credited from the interrupted run of its
// key: the run then measured or credited every cell it chose, which is what lets the record cover a reading taken at
// an earlier commit (scorecard.Record.Cycle). A run whose cells did not pass publishes all the same and names none, as
// do a run at another commit, one that recorded no cells phase and a publication outside any run. The Linux baseline of
// 2026-12-11 named none, so its 109 credited readings each stood at the commit it was taken at. Within a run, whatever
// it names, the publication phase keeps the record's file name and the SHA-256 of its bytes in the run's record, which
// validate -check-cycle holds the newest record to: no record published beside the run, or changed since, is its.
func TestAPublicationNamesTheCycleThatCreditedItsCells(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	git := func(args ...string) string { return runTestGit(t, repo, args...) }
	git("init", "-q", "-b", "master")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	git("add", "-A")
	git("commit", "-q", "-m", "fixture")
	head := git("rev-parse", "HEAD")
	began := time.Date(2026, 12, 11, 18, 32, 0, 0, time.UTC)
	phases := func(cells ...plan.MeasurementPhase) []plan.MeasurementPhase {
		return append(append([]plan.MeasurementPhase{{Name: "preflight", Started: began, Ended: began, Passed: true}}, cells...), plan.MeasurementPhase{Name: "publication", Started: began})
	}
	for name, test := range map[string]struct {
		run  *plan.MeasurementRun
		want string
	}{
		"cells passed":              {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true})}, head},
		"cells credited":            {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Credited: true})}, head},
		"cells did not pass":        {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began})}, ""},
		"cells failed when retried": {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true}, plan.MeasurementPhase{Name: "cells", Started: began, Ended: began})}, ""},
		"no cells phase":            {&plan.MeasurementRun{Commit: head, Phases: phases()}, ""},
		"a run at another commit":   {&plan.MeasurementRun{Commit: "0123456789abcdef0123456789abcdef01234567", Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true})}, ""},
		"outside a run":             {nil, ""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			record := ""
			if test.run != nil {
				record = filepath.Join(t.TempDir(), "run.json")
				test.run.Started = began
				testcheck.NoError(t, jsonfile.Write(record, test.run, clioptions.PrivateFileMode))
				ctx = withRecords(ctx, runRecords{record: record})
			}
			roots := scorecardFixture(t)
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
			published := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()
			if len(published) != 1 || published[0].Commit != head || published[0].Cycle != test.want {
				t.Fatalf("published %d record(s), the newest at %q naming the cycle %q; want one at %s naming %q\n%s", len(published), published[len(published)-1].Commit, published[len(published)-1].Cycle, head, test.want, output.String())
			}
			if record == "" {
				return
			}
			// Read as the file it is, so the check holds whatever the run's record is decoded into.
			var kept struct {
				Phases []map[string]any `json:"phases"`
			}
			testcheck.NoError(t, jsonfile.Decode(record, &kept))
			data := testcheck.Must(os.ReadFile(filepath.Join(scorecard.Directory(roots.Store), published[0].Name)))(t)
			want := fmt.Sprintf("%s %x", published[0].Name, sha256.Sum256(data))
			if publication := kept.Phases[len(kept.Phases)-1]; publication["name"] != "publication" || publication["publication"] != want {
				t.Fatalf("the run's publication phase kept %v; want it to name %q", publication, want)
			}
		})
	}
}

// TestACycleCarriesNoReadingItsCreditHolds holds a publication to carry (scorecard.Record.Carry) only a reading older
// than the record before the cycle that publishes it: the newest record published before the earliest run of a cell
// its cells phase measured or credited ended (plan.CellProgress.EarliestEnd). A cycle keeps the credit of each cell
// that passed across its runs, each of which publishes, so the reading a credited cell stands on was published by the
// cycle's own run before; carried from that record, 615967c66's publication carried 165 readings its run had credited,
// and the close, which finds a carried reading, could follow no run after one that had published. Outside a run, and
// after cells that did not pass, the record before the newest still dates them.
func TestACycleCarriesNoReadingItsCreditHolds(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	git := func(args ...string) string { return runTestGit(t, repo, args...) }
	git("init", "-q", "-b", "master")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	git("add", "-A")
	git("commit", "-q", "-m", "fixture")
	head := git("rev-parse", "HEAD")
	// The fixture's serving attempts start one to eight seconds after the epoch: the record before the cycle is
	// published before them, the cycle's own record after them.
	before, own := time.Unix(0, 0), time.Unix(60, 0)
	run := func(cells *plan.MeasurementPhase) *plan.MeasurementRun {
		phases := []plan.MeasurementPhase{{Name: "preflight", Started: before, Ended: before, Passed: true}}
		if cells != nil {
			phases = append(phases, *cells)
		}
		return &plan.MeasurementRun{Commit: head, Started: before, Phases: append(phases, plan.MeasurementPhase{Name: "publication", Started: own})}
	}
	passed := &plan.MeasurementPhase{Name: "cells", Started: before, Ended: before, Passed: true, PhaseRecords: plan.PhaseRecords{Cells: &plan.CellProgress{}}}
	credited := *passed
	credited.Passed, credited.Credited = false, true
	failed := *passed
	failed.Passed = false
	selected := func(phase *plan.MeasurementPhase, keys ...string) *plan.MeasurementRun {
		kept := run(phase)
		kept.Chosen = append([]string{}, keys...)
		return kept
	}
	forecast := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast").String() + " forecast"
	other := testutil.ArtifactID(t, artifact.KindModel, "scorecard-image").String() + " image-gen"
	for name, test := range map[string]struct {
		run      *plan.MeasurementRun
		earliest time.Time
		carried  bool
	}{
		"no serving work":                                   {selected(passed), time.Unix(120, 0), false},
		"only another model":                                {selected(passed, other), time.Unix(120, 0), false},
		"chosen serving work is stale":                      {selected(passed, forecast), time.Unix(120, 0), true},
		"credited empty selection":                          {selected(&credited), time.Unix(120, 0), false},
		"cells passed before the cycle's own record":        {run(passed), time.Unix(30, 0), false},
		"cells credited from before the cycle's own record": {run(&credited), time.Unix(30, 0), false},
		"failed cells with an earlier end":                  {run(&failed), time.Unix(30, 0), true},
		"cells all measured after it":                       {run(passed), time.Unix(120, 0), true},
		"cells that did not pass":                           {run(&plan.MeasurementPhase{Name: "cells", Started: before, Ended: before}), time.Time{}, true},
		"cells keeping no earliest end":                     {run(passed), time.Time{}, true},
		"outside a run":                                     {nil, time.Time{}, true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			roots := scorecardFixture(t)
			records := scorecard.Directory(roots.Store)
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &bytes.Buffer{}))
			first := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()[0].Name
			data := testcheck.Must(os.ReadFile(filepath.Join(records, first)))(t)
			testcheck.NoError(t, os.Remove(filepath.Join(records, first)))
			for _, at := range []time.Time{before, own} {
				testcheck.NoError(t, os.WriteFile(filepath.Join(records, "scorecard-"+at.UTC().Format("20060102T150405Z")+".json"), data, 0o600))
			}
			if test.run != nil {
				// The cells phase keeps its earliest end as its process writes it, by its name in the run's record.
				var kept map[string]any
				testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(test.run))(t), &kept))
				for _, phase := range kept["phases"].([]any) {
					if cells, ok := phase.(map[string]any)["cells"].(map[string]any); ok && !test.earliest.IsZero() {
						cells["earliest_end"] = test.earliest
						cells["cell_commands"] = map[string]string{"known": "command"}
					}
				}
				record := filepath.Join(t.TempDir(), "run.json")
				testcheck.NoError(t, jsonfile.Write(record, kept, clioptions.PrivateFileMode))
				ctx = withRecords(ctx, runRecords{record: record})
			}
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
			newest, _ := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Newest()
			var bindings struct {
				Commands map[string]string `json:"cell_commands"`
			}
			testcheck.NoError(t, jsonfile.Decode(filepath.Join(records, newest.Name), &bindings))
			if want := newest.Cycle == head && !test.earliest.IsZero(); (bindings.Commands["known"] == "command") != want {
				t.Errorf("published commands %v, want the cells phase's command kept %t", bindings.Commands, want)
			}
			var serving, carried int
			for _, row := range newest.Rows {
				if row.Unchosen {
					t.Errorf("the checkout has no model list but %s was dropped from comparison", row.Name)
				}
				for _, cell := range row.Cells {
					if cell.Newest != 0 {
						serving++
						if cell.Carried {
							carried++
						}
					}
				}
			}
			if serving == 0 || (carried == serving) != test.carried || carried != 0 && carried != serving {
				t.Fatalf("the publication carried %d of its %d serving readings; want all carried %t\n%s", carried, serving, test.carried, output.String())
			}
		})
	}
}
