package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// measuredCycle is a full measurement run on a fixture: the checkout it measured, the data root it measured into and
// the record it keeps of itself in the checkout's process state, where validate -check-cycle reads it.
type measuredCycle struct {
	repo, record string
	roots        dataroot.Roots
}

// run reads the run's record, has change change it, and keeps it.
func (cycle measuredCycle) run(t *testing.T, change func(*plan.MeasurementRun)) {
	t.Helper()
	var run plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(cycle.record, &run))
	change(&run)
	testcheck.NoError(t, jsonfile.Write(cycle.record, run, clioptions.PrivateFileMode))
}

// edit reads the run's record as the file it is, has change change it, and keeps it: what a phase's process writes
// into it, kept as written.
func (cycle measuredCycle) edit(t *testing.T, change func(phases []map[string]any)) {
	t.Helper()
	var run map[string]any
	testcheck.NoError(t, jsonfile.Decode(cycle.record, &run))
	var phases []map[string]any
	for _, phase := range run["phases"].([]any) {
		phases = append(phases, phase.(map[string]any))
	}
	change(phases)
	testcheck.NoError(t, jsonfile.Write(cycle.record, run, clioptions.PrivateFileMode))
}

// published is the path of the run's publication.
func (cycle measuredCycle) published(t *testing.T) string {
	t.Helper()
	records := testcheck.Must(scorecard.OpenHistory(t.Context(), cycle.roots.Store))(t).Records()
	return filepath.Join(scorecard.Directory(cycle.roots.Store), records[len(records)-1].Name)
}

// commit commits text at path in the measured checkout.
func (cycle measuredCycle) commit(t *testing.T, path, text string) {
	t.Helper()
	testcheck.WriteTextFile(t, cycle.repo, path, text)
	runTestGit(t, cycle.repo, "add", "-A")
	runTestGit(t, cycle.repo, "commit", "-q", "-m", "after the cycle")
}

// measureFixtureCycle runs a cycle's phases on the scorecard fixture as the loop runs them, its cells phase and its
// publication by validate itself, so the coverage the check reads is the one the cells phase keeps and the publication
// the one the publication names: a checkout holding the commands a cycle measures, its preflight and lanes passed, its
// cells and its publication run under the run's record, and the fill after them.
func measureFixtureCycle(t *testing.T) measuredCycle {
	t.Helper()
	ctx := t.Context()
	roots := scorecardFixture(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	repo := selectionRoot(t)
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range []string{"evaluate", "train", "longform", "recipe", "server", "validate"} {
		testcheck.WriteTextFile(t, repo, filepath.Join("cmd", command, "main.go"), "package main\n\nfunc main() {}\n")
	}
	runTestGit(t, repo, "add", "-A")
	runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "measured")
	runTestGit(t, repo, "config", "user.name", "fixture")
	runTestGit(t, repo, "config", "user.email", "fixture@example.com")
	head := runTestGit(t, repo, "rev-parse", "HEAD")
	record := testcheck.Must(processlock.MeasurementRun.Place(testcheck.Must(processlock.TrunkOf(ctx, repo))(t)))(t)
	cycle := measuredCycle{repo: repo, record: record, roots: roots}
	began := time.Now().Add(-time.Hour)
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: head, Started: began, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: began, Ended: began, Passed: true},
		{Name: "lanes", Started: began, Ended: began, Passed: true},
		{Name: "cells", Started: began},
	}}, clioptions.PrivateFileMode))
	ctx = withRecords(ctx, runRecords{record: record, credit: filepath.Join(t.TempDir(), processlock.CycleCredit.Name())})
	var output bytes.Buffer
	if err := runArgsIn(ctx, roots, []string{"-run", "-cells", "-reached", "-root", repo}, &output); err != nil {
		t.Fatalf("the fixture's cells phase: %v\n%s", err, output.String())
	}
	cycle.run(t, func(run *plan.MeasurementRun) {
		run.Phases[2].Ended, run.Phases[2].Passed = time.Now(), true
		run.Phases = append(run.Phases, plan.MeasurementPhase{Name: "publication", Started: time.Now()})
	})
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output); err != nil {
		t.Fatalf("the fixture's publication: %v\n%s", err, output.String())
	}
	cycle.run(t, func(run *plan.MeasurementRun) {
		run.Phases[3].Ended, run.Phases[3].Passed = time.Now(), true
		run.Phases = append(run.Phases, plan.MeasurementPhase{Name: "fill", Started: time.Now(), Ended: time.Now(), Passed: true})
		run.Ended = time.Now()
	})
	return cycle
}

// progress is the cells phase's progress the run's record keeps, which the fixture's cells phase began.
func progress(t *testing.T, run *plan.MeasurementRun) *plan.CellProgress {
	t.Helper()
	if run.Phases[2].Cells == nil {
		t.Fatalf("the fixture's cells phase kept no progress: %+v", run.Phases[2])
	}
	return run.Phases[2].Cells
}

// TestFullPublicationBindsTheMeasuredCycle holds validate -check-cycle to the publication of a whole measurement run,
// read from the run's record, the publication and the data root alone, each refusal saying what it found:
//   - a partial run: one not ended, without its lanes, or whose cells did not pass or ended a cell failed
//   - a hand publication: a record published beside the run, a published record changed since, or a credited publication
//     that named another record
//   - stale credit: a cells phase credited from a run that measured other inputs
//   - a record that no longer covers what a cycle measures: the data root its cells read rewritten since, a cell more
//     measured than one chosen now, a commit since that moved what a cycle measures, a HEAD that does not descend
//     from the measured commit
//
// The run's own publication, its cells phase's coverage kept by that phase and its publication named by the
// publication, passes. The check takes no argument but the Linux baseline's name.
func TestFullPublicationBindsTheMeasuredCycle(t *testing.T) {
	// Serial: the fixture's cells phase sets GOFLAGS for its builds, and it and its onboarding read OVERGO_DATA_ROOT.
	t.Setenv("GOFLAGS", "-trimpath")
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	for name, test := range map[string]struct {
		change func(*testing.T, measuredCycle)
		args   []string
		want   string
	}{
		"the run's full publication": {},
		"a run that has not ended": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Ended = time.Time{} })
		}, want: "a partial run: the measurement run at"},
		"a run without its lanes": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Phases = slices.Delete(run.Phases, 1, 2) })
		}, want: "a partial run"},
		"a run whose cells did not pass": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Phases[2].Passed, run.Phases[2].Cause = false, "a cell failed" })
		}, want: "did not pass its cells phase: a cell failed"},
		"a cells phase that ended a cell failed": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { progress(t, run).Failed = 1 })
		}, want: "kept no coverage of every cell it chose passed"},
		"a record published beside the run": {change: func(t *testing.T, cycle measuredCycle) {
			data := testcheck.Must(os.ReadFile(cycle.published(t)))(t)
			testcheck.WriteTextFile(t, scorecard.Directory(cycle.roots.Store), "scorecard-29991231T000000Z.json", string(data))
		}, want: "a hand publication: the newest record is scorecard-29991231T000000Z.json"},
		"a record changed since its publication": {change: func(t *testing.T, cycle measuredCycle) {
			path := cycle.published(t)
			testcheck.NoError(t, os.WriteFile(path, append(testcheck.Must(os.ReadFile(path))(t), '\n'), 0o644))
		}, want: "a hand publication"},
		"a credited publication of another record": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.edit(t, func(phases []map[string]any) {
				delete(phases[3], "passed")
				delete(phases[3], "ended")
				phases[3]["credited"] = true
				phases[3]["publication"] = "scorecard-20261211T004147Z.json 1a2446819a6df245f2183810516830bfa0cf8401db32c651efb36dda74869f3e"
			})
		}, want: "a hand publication"},
		"cells credited from a run that measured other inputs": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.edit(t, func(phases []map[string]any) {
				delete(phases[2], "passed")
				delete(phases[2], "ended")
				phases[2]["credited"] = true
				cells, kept := phases[2]["cells"].(map[string]any)
				if !kept {
					t.Fatalf("the fixture's cells phase kept no progress: %v", phases[2])
				}
				cells["inputs"] = "the inputs of another commit"
			})
		}, want: "stale credit: "},
		"a data root rewritten since its cells read it": {change: func(t *testing.T, cycle measuredCycle) {
			testcheck.WriteTextFile(t, cycle.roots.Datasets, "written-since.txt", "rewritten\n")
		}, want: "the data root no longer holds what its cells read"},
		"a cell more measured than a cycle chooses now": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { progress(t, run).Total, progress(t, run).Done = 1, 1 })
		}, want: "does not cover what a cycle measures now: its cells phase measured 1 cells"},
		"a commit since that moved what a cycle measures": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.commit(t, "cmd/server/main.go", "package main\n\nfunc main() { println() }\n")
		}, want: "what a cycle measures moved in 1 commit(s)"},
		"a HEAD that does not descend from the measured commit": {change: func(t *testing.T, cycle measuredCycle) {
			runTestGit(t, cycle.repo, "checkout", "-q", "--orphan", "elsewhere")
			cycle.commit(t, "notes.md", "another history\n")
		}, want: "is not an ancestor of HEAD"},
		"an argument other than the Linux baseline": {args: []string{"scorecard-20261212T035053Z.json"}, want: "-check-cycle takes no argument but the Linux baseline"},
	} {
		t.Run(name, func(t *testing.T) {
			cycle := measureFixtureCycle(t)
			if test.change != nil {
				test.change(t, cycle)
			}
			var output bytes.Buffer
			err := runArgsIn(t.Context(), cycle.roots, append([]string{"-check-cycle", "-root", cycle.repo}, test.args...), &output)
			switch {
			case test.want == "" && err != nil:
				t.Fatalf("validate -check-cycle refused the run's own publication: %v", err)
			case test.want == "" && !strings.Contains(output.String(), "is the full Linux publication of the run"):
				t.Fatalf("validate -check-cycle passed the run's publication saying %q; want it named as the run's", output.String())
			case test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)):
				t.Fatalf("validate -check-cycle returned %v; want a refusal saying %q", err, test.want)
			}
		})
	}
}
