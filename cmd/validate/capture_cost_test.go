package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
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

// newest is the cell's newest reach as the record keeps it.
func (fixture *costCells) newest(cell ModelValidation) plan.TestReach {
	fixture.t.Helper()
	kept := testcheck.Must(plan.CellReach(fixture.trunk))(fixture.t)[cellIdentity(cell)]
	if len(kept) == 0 {
		fixture.t.Fatalf("no reach is kept of %s", cell.ModelName)
	}
	return kept[len(kept)-1]
}

// TestReplayCountsOnlyObservedEndpoints compares two actual executions
// across an unrelated edit. The intervening commit provides no reading.
func TestReplayCountsOnlyObservedEndpoints(t *testing.T) {
	t.Parallel()
	fixture := newCostCells(t)
	pair := fixture.cell("pair")
	fixture.edit("return 3", "return 4")
	fixture.edit("return 4", "return 5")
	// The pair's two reaches bracket both changes: the first commit's command no covered run observed.
	fixture.seed(pair.ModelValidation, fixture.base, plan.ExecutedReach{})
	fixture.seed(pair.ModelValidation, fixture.git("rev-parse", "HEAD"), plan.ExecutedReach{})
	var out strings.Builder
	testcheck.NoError(t, runArgs(t.Context(), []string{"-root", fixture.root, "-replay-reach"}, nil, &out))
	for _, line := range []string{
		"1 cell(s) with two reaches, 2 cell commit(s) replayed, 1 of them comparable: the whole build chose 1, executed reach 0, so 1 saved",
		"1 lacked matching command, build, machine or input evidence and are counted by neither",
		"the saved cells' measurements took 1m0s and the covered runs compared 1m30s, net -30s",
	} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("the replay does not say %q:\n%s", line, out.String())
		}
	}
}

// TestSkippingCaptureFallsBackToBuildReach checks that omitting coverage
// never mints a narrower credit. A late baseline cannot replace a newer reach.
func TestSkippingCaptureFallsBackToBuildReach(t *testing.T) {
	t.Parallel()
	fixture := newCostCells(t)
	changed := fixture.edit("return 2", "return 2 + 0")
	cell := fixture.cell("ordered").ModelValidation
	fixture.seed(cell, changed, plan.ExecutedReach{})
	fixture.seed(cell, fixture.base, plan.ExecutedReach{})
	if newest := fixture.newest(cell); newest.Commit != changed {
		t.Fatalf("historical run displaced %s with %s", changed, newest.Commit)
	}

	// The cell skipped: its reach ended at the change to child, and a change to spare, which nothing ran, follows.
	cell = fixture.cell("skipped").ModelValidation
	fixture.seed(cell, fixture.base, plan.ExecutedReach{})
	creditPath := filepath.Join(t.TempDir(), "credit.json")
	testcheck.NoError(t, fixture.credit(creditPath).record(cell, false))
	if kept := fixture.credit(creditPath).Cells[cellIdentity(cell)].Inputs; strings.Contains(kept, executedAt) {
		t.Fatalf("the skipped cell's credit names an ended reach: %q", kept)
	}
	if !creditedTo(t, fixture.credit(creditPath), cell) {
		t.Fatal("the skipped cell's pass is not credited at the commit it was measured at")
	}
	fixture.edit("return 3", "return 3 + 0")
	cells := []ModelValidation{cell}
	chosen := testcheck.Must(chosenCells(t.Context(), fixture.root, fixture.store, commandRecord(t, changed, fixture.store, cells), cells))(t)(cell)
	if credited := creditedTo(t, fixture.credit(creditPath), cell); credited || !chosen {
		t.Errorf("after a change to code nothing ran, the skipped cell is credited %t and chosen %t; want it measured again by its whole build", credited, chosen)
	}
}
