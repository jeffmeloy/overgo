package main

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// costCommand is the command of the capture-cost fixture: its process runs main, child stands for what its child runs,
// and spare runs nowhere.
const costCommand = "package main\n\nfunc main() { child() }\n\n// child stands for what the command's child runs.\nfunc child() int { return 2 }\n\n" +
	"// spare runs nowhere.\nfunc spare() int { return 3 }\n"

// costCells is a repository of one command, committed at base, with serving cells of it whose reaches a test seeds as
// covered runs keep them, so no model and no covered build runs.
type costCells struct {
	t                 *testing.T
	root, store, base string
	trunk             processlock.Trunk
	file              string
	cell              func(name string) Selected
}

func newCostCells(t *testing.T) *costCells {
	t.Helper()
	fixture := &costCells{t: t, root: recipeModule(t), store: filepath.Join(t.TempDir(), "absent", "overgodb-store"), file: "cmd/recipe/main.go",
		cell: servingCells(t, "cost")}
	testcheck.WriteTextFile(t, fixture.root, fixture.file, costCommand)
	fixture.git("init", "-q")
	fixture.base = fixture.commit("base")
	fixture.trunk = testcheck.Must(processlock.TrunkOf(t.Context(), fixture.root))(t)
	return fixture
}

func (fixture *costCells) git(args ...string) string {
	fixture.t.Helper()
	return runTestGit(fixture.t, fixture.root, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
}

func (fixture *costCells) commit(message string) string {
	fixture.t.Helper()
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", message)
	return fixture.git("rev-parse", "HEAD")
}

// edit changes the command's source where it reads from to to, and commits it.
func (fixture *costCells) edit(from, to string) string {
	fixture.t.Helper()
	path := filepath.Join(fixture.root, fixture.file)
	text := string(testcheck.Must(os.ReadFile(path))(fixture.t))
	if !strings.Contains(text, from) {
		fixture.t.Fatalf("the fixture's command holds no %q", from)
	}
	testcheck.NoError(fixture.t, os.WriteFile(path, []byte(strings.Replace(text, from, to, 1)), 0o644))
	return fixture.commit(from + " to " + to)
}

// credit is the credit a run of the checkout opens, kept at path.
func (fixture *costCells) credit(path string) *cellCredit {
	fixture.t.Helper()
	return testcheck.Must(cycleCellCredit(withRecords(fixture.t.Context(), runRecords{credit: path}), fixture.root, fixture.store))(fixture.t)
}

// command is the cell's command arguments and what it consumes beside its code as a reach is kept under.
func (fixture *costCells) command(cell ModelValidation) (args []string, inputs string) {
	fixture.t.Helper()
	args, digest, err := boundCommand(cell, fixture.store)
	testcheck.NoError(fixture.t, err)
	return args, testcheck.Must(reachInputs(fixture.root, cell, args, digest, map[string]string{}))(fixture.t)
}

// seed keeps reach as the cell's newest, at commit, as a covered run that ran main and child a minute after a
// measurement of a minute keeps it, under the inputs the cell has now, unless reach says otherwise.
func (fixture *costCells) seed(cell ModelValidation, commit string, reach plan.ExecutedReach) {
	fixture.t.Helper()
	_, inputs := fixture.command(cell)
	reach.Commit, reach.Machine, reach.Build = commit, plan.MachineIdentity(), "./cmd/recipe"
	if !reach.Spawns {
		reach.Functions = []string{fixture.file + " main", fixture.file + " child"}
	}
	if reach.Inputs == "" {
		reach.Inputs = inputs
	}
	if reach.Measured == 0 {
		reach.Measured = time.Minute
	}
	if reach.Capture == 0 {
		reach.Capture = 90 * time.Second
	}
	testcheck.NoError(fixture.t, plan.RecordCellReach(fixture.trunk, cellIdentity(cell), reach))
}

// built is the identity of the build the cell's command runs in the checkout as it stands.
func (fixture *costCells) built() string {
	fixture.t.Helper()
	return testcheck.Must(buildIdentity(fixture.t.Context(), fixture.root, []string{"./cmd/recipe"}, map[string]string{}))(fixture.t)
}

// newest is the cell's newest reach as the record keeps it.
func (fixture *costCells) newest(cell ModelValidation) plan.TestReach {
	fixture.t.Helper()
	kept := testcheck.Must(plan.CellReach(fixture.trunk))(fixture.t)[cellIdentity(cell)]
	if len(kept) == 0 {
		fixture.t.Fatalf("no reach is kept of %s", cell.ModelName)
	}
	return kept[len(kept)-1]
}

// TestCoverageCostCountsOnlyObservedReuse holds what a cell's covered run is set against to the measurements its reach
// was seen to spare (capture-cost): one its cycle left out where the whole build had measured it and one a credit kept
// through a changed build are each counted on the reach, by kind, once a build, and not while the build is the one the
// covered run read. A reach read before any was counted is counted and judged by neither, and a replay counts by
// neither rule a commit whose command no covered run observed.
func TestCoverageCostCountsOnlyObservedReuse(t *testing.T) {
	t.Parallel()
	fixture := newCostCells(t)
	counted, old, pair := fixture.cell("counted"), fixture.cell("old"), fixture.cell("pair")
	fixture.seed(counted.ModelValidation, fixture.base, plan.ExecutedReach{SparedBuild: fixture.built()})
	fixture.seed(old.ModelValidation, fixture.base, plan.ExecutedReach{})
	creditPath := filepath.Join(t.TempDir(), "credit.json")
	for _, cell := range []Selected{counted, old} {
		testcheck.NoError(t, fixture.credit(creditPath).record(cell.ModelValidation, false))
	}
	record := filepath.Join(t.TempDir(), "run.json")
	measure := func(context.Context, io.Writer, func() error) (landing.Reading, error) { return landing.Reading{}, nil }
	// phase runs a cycle's cells phase over selected.
	phase := func(selected Plan) string {
		t.Helper()
		began := time.Now()
		testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
		var out strings.Builder
		_ = executeMeasured(withRecords(t.Context(), runRecords{record: record, credit: creditPath}), &out, fixture.root, fixture.store, nil, selected, scopeCells, measure)
		return out.String()
	}
	want := func(step string, cell Selected, skips, loads int) {
		t.Helper()
		if reach := fixture.newest(cell.ModelValidation); reach.Skips != skips || reach.Loads != loads {
			t.Fatalf("%s: the reach of %s counts %d left out and %d credited; want %d and %d", step, cell.ModelName, reach.Skips, reach.Loads, skips, loads)
		}
	}
	registered := []ModelValidation{counted.ModelValidation, old.ModelValidation}
	// The cycle's choice against the commit its cells were measured at.
	chosen := func() Plan {
		t.Helper()
		// The baseline holds a reading of the cells' model, so neither is its first measurement, which every cycle takes.
		baseline := commandRecord(t, fixture.base, fixture.store, registered)
		baseline.Rows = []scorecard.Row{{Model: counted.Model, Task: counted.Kind, Cells: map[metric.Name]scorecard.Cell{
			metric.Quality: {Value: 0.5, Source: testutil.ArtifactID(t, artifact.KindEvaluation, "cost")}}}}
		return testcheck.Must(reachedPlan(t.Context(), Plan{Run: []Selected{counted, old}}, fixture.root, fixture.store, baseline, registered))(t)
	}

	if selected := chosen(); len(selected.Run) != 0 || len(selected.stood) != 0 {
		t.Fatalf("with nothing changed the cycle chose %d cells and left %d standing by their reach; want none of either", len(selected.Run), len(selected.stood))
	}
	phase(Plan{Run: []Selected{counted, old}})
	want("credited under the build the covered run read", counted, 0, 0)

	fixture.edit("return 3", "return 4")
	selected := chosen()
	if len(selected.Run) != 0 || len(selected.stood) != 2 {
		t.Fatalf("after a change to code neither cell ran the cycle chose %d cells and left %d standing by their reach; want 0 and 2", len(selected.Run), len(selected.stood))
	}
	phase(selected)
	want("left out by its cycle", counted, 1, 0)
	if out := phase(Plan{Run: []Selected{counted, old}}); !strings.Contains(out, "credited: ") {
		t.Fatalf("a cell whose reach holds was not credited through the changed build:\n%s", out)
	}
	want("credited under a build already counted", counted, 1, 0)

	fixture.edit("return 4", "return 5")
	phase(Plan{Run: []Selected{counted, old}})
	phase(Plan{Run: []Selected{counted, old}})
	want("credited through a second changed build, twice", counted, 1, 1)
	want("a reach read before any was counted", old, 0, 0)

	// The pair's two reaches bracket both changes: the first commit's command no covered run observed.
	fixture.seed(pair.ModelValidation, fixture.base, plan.ExecutedReach{})
	fixture.seed(pair.ModelValidation, fixture.git("rev-parse", "HEAD"), plan.ExecutedReach{})
	var out strings.Builder
	testcheck.NoError(t, runArgs(t.Context(), []string{"-root", fixture.root, "-replay-reach"}, nil, &out))
	for _, line := range []string{
		"1 cell(s) with two reaches, 2 cell commit(s) replayed, 1 of them comparable: the whole build chose 1, executed reach 0, so 1 saved",
		"1 lacked matching command, build, machine or input evidence and are counted by neither",
		"the saved cells' measurements took 1m0s and the covered runs compared 1m30s, net -30s",
		"1 reach(es) with what they spared counted: 1 measurement(s) their cycle left out, 1m0s, and 1 a credit kept through a changed build, 1m0s, against 1m30s of covered runs, net 30s",
		"3 reach(es) read before what they spared was counted are judged by neither",
	} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("the replay does not say %q:\n%s", line, out.String())
		}
	}
}

// TestSkippingCaptureFallsBackToBuildReach holds the one covered run that is not taken to a demonstrated loss
// (capture-cost): a cell whose counted reach a change to code it executed, here its child's, has ended, and whose reach
// spared less than its covered run took, runs no covered run, keeps the record as it is, and is judged from then on by
// everything its build names, so a later change to code nothing ran measures it again and no credit names the ended
// reach. A reach that holds is reused before any is skipped. One that spared as much as its covered run took, one read
// before any was counted, one read under other inputs and one whose covered run left reads missing are read again.
func TestSkippingCaptureFallsBackToBuildReach(t *testing.T) {
	t.Parallel()
	fixture := newCostCells(t)
	cell := fixture.cell("skipped").ModelValidation
	args, _ := fixture.command(cell)
	built := fixture.built()
	changed := fixture.edit("return 2", "return 2 + 0")
	// capture reads the cell after a measurement of it passed and says what it printed and how many covered runs ran.
	capture := func() (string, int) {
		t.Helper()
		var out strings.Builder
		runs := 0
		captureCell(t.Context(), &out, fixture.root, fixture.credit(filepath.Join(t.TempDir(), "credit.json")), cell, "the cell", args, time.Minute, func(context.Context, []string) error {
			runs++
			return errors.New("the fixture runs no command")
		})
		return out.String(), runs
	}
	const skipped = "what the cell executes is not read again, so any change to what its command builds measures it again: its last covered run"
	for _, row := range []struct {
		name  string
		reach plan.ExecutedReach
		at    string
		// spared are the builds the reach is said to have spared a measurement under.
		spared []string
		runs   int
		says   string
	}{
		{"a counted reach that holds", plan.ExecutedReach{SparedBuild: built}, changed, nil, 0, "none of whose code has changed, so it is not read again"},
		{"a counted reach that spared nothing", plan.ExecutedReach{SparedBuild: built}, fixture.base, nil, 0, skipped},
		{"a counted reach that spared less than its covered run took", plan.ExecutedReach{SparedBuild: built}, fixture.base, []string{"one"}, 0, skipped},
		{"a counted reach that spared what its covered run took", plan.ExecutedReach{SparedBuild: built}, fixture.base, []string{"one", "two"}, 1, "reading what the cell executes"},
		{"a reach read before any was counted", plan.ExecutedReach{}, fixture.base, nil, 1, "reading what the cell executes"},
		{"a reach read under other inputs", plan.ExecutedReach{SparedBuild: built, Inputs: "other"}, fixture.base, nil, 1, "reading what the cell executes"},
		{"a reach whose covered run left reads missing", plan.ExecutedReach{SparedBuild: built, Spawns: true}, fixture.base, nil, 1, "reading what the cell executes"},
	} {
		fixture.seed(cell, row.at, row.reach)
		for _, build := range row.spared {
			testcheck.NoError(t, plan.RecordCellsSpared(fixture.trunk, []plan.SparedCell{{Identity: cellIdentity(cell), Build: build}}))
		}
		before := testcheck.Must(os.ReadFile(processlock.TestReach.Path(fixture.trunk)))(t)
		out, runs := capture()
		if runs != row.runs || !strings.Contains(out, row.says) {
			t.Errorf("%s: %d covered run(s), saying %q; want %d and %q", row.name, runs, out, row.runs, row.says)
		}
		if after := testcheck.Must(os.ReadFile(processlock.TestReach.Path(fixture.trunk)))(t); row.runs == 0 && string(after) != string(before) {
			t.Errorf("%s: the reach record changed though no covered run ran", row.name)
		}
	}

	// The cell skipped: its reach ended at the change to child, and a change to spare, which nothing ran, follows.
	fixture.seed(cell, fixture.base, plan.ExecutedReach{SparedBuild: built})
	if out, runs := capture(); runs != 0 || !strings.Contains(out, skipped) {
		t.Fatalf("the cell's covered run was not skipped: %d run(s), %q", runs, out)
	}
	creditPath := filepath.Join(t.TempDir(), "credit.json")
	testcheck.NoError(t, fixture.credit(creditPath).record(cell, false))
	if kept := fixture.credit(creditPath).Cells[cellIdentity(cell)].Inputs; strings.Contains(kept, executedAt) {
		t.Fatalf("the skipped cell's credit names an ended reach: %q", kept)
	}
	if !creditedTo(t, fixture.credit(creditPath), cell) {
		t.Fatal("the skipped cell's pass is not credited at the commit it was measured at")
	}
	if _, counted, err := fixture.credit(creditPath).spared(cell, true); err != nil || counted {
		t.Errorf("a credit kept by the cell's whole build is counted as a measurement its ended reach spared (%v)", err)
	}
	if out, runs := capture(); runs != 0 || !strings.Contains(out, skipped) {
		t.Errorf("a second run at the same commit ran %d covered run(s), saying %q; want none", runs, out)
	}
	fixture.edit("return 3", "return 3 + 0")
	cells := []ModelValidation{cell}
	chosen := testcheck.Must(chosenCells(t.Context(), fixture.root, fixture.store, commandRecord(t, changed, fixture.store, cells), cells))(t)(cell)
	if credited := creditedTo(t, fixture.credit(creditPath), cell); credited || !chosen {
		t.Errorf("after a change to code nothing ran, the skipped cell is credited %t and chosen %t; want it measured again by its whole build", credited, chosen)
	}
}
