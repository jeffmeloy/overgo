package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPublicationRequiresEveryAffectedCell holds a publication to every cell a change since its cycle reaches, and to no
// other (publication-reach), by the rule a cells phase chooses its cells by. Over a benchmark, a guard and two serving
// cells of a fixture's commands, a cycle's record named at one commit: an edit no command builds makes none due, nor
// does one to the validator's own code; a fix to the evaluation makes the benchmark due alone; a shared kernel makes
// every cell due; the guard's corpus the guard; and a change to a function no covered run of one serving cell executed
// leaves that cell covered and makes the other, whose reach is not known, due. Each names the cell and why. A cell the
// record's command or inputs no longer name, a cell a cycle no longer chooses, one whose inputs cannot be judged and a
// record of another machine are not covered, and nor is any cell of a record read under another driver or device library,
// or naming none, at its very commit (SQA-932). Over a whole fixture cycle the trigger's answer (-cycle-due), the
// publication's check (-check-cycle) and the scorecard's (-scorecard) agree: a commit alone and an unread file of the
// data root leave it covered, and a kernel and a library its cells could load do not.
func TestPublicationRequiresEveryAffectedCell(t *testing.T) {
	// Serial: the fixture cycle sets GOFLAGS and reads OVERGO_DATA_ROOT from the process's environment.
	t.Setenv("GOFLAGS", "-trimpath")
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	fixture := newCostCells(t)
	write := func(file, text string) { testcheck.WriteTextFile(t, fixture.root, file, text) }
	write("internal/evaluation/score.go", "package evaluation\n\n// Score scores.\nfunc Score() int { return 1 }\n")
	write("cmd/evaluate/main.go", "package main\n\nimport \"overgo/internal/evaluation\"\n\nfunc main() { _ = evaluation.Score() }\n")
	write("cmd/longform/main.go", "package main\n\nfunc main() {}\n")
	write("cmd/validate/main.go", "package main\n\nfunc main() {}\n")
	write("kernels/cuda/ops.cu", "// kernel\n")
	write(guardCorpus, "corpus\n")
	write("docs/notes.md", "notes\n")
	measured := fixture.commit("the cycle's commit")

	cell := func(name, validation string) ModelValidation {
		return ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name),
			ModelName: name, Kind: recipe.TaskInference, Validation: validation, Location: "/models/" + name + ".gguf", Directory: "/models/" + name}
	}
	cells := []ModelValidation{cell("benchmark", "mmlu-pro"), cell("guard", guardValidation), cell("read", servingValidation), cell("unread", servingValidation)}
	fixture.seed(cells[2], measured, plan.ExecutedReach{})
	record := commandRecord(t, measured, fixture.store, cells)
	record.Name, record.Cycle, record.Machine = "scorecard-fixture.json", measured, testcheck.Must(runrecord.ThisMachine())(t)
	selected := func(cells []ModelValidation) Plan {
		var chosen Plan
		for _, cell := range cells {
			chosen.Run = append(chosen.Run, Selected{ModelValidation: cell})
		}
		return chosen
	}
	due := func(cells []ModelValidation) []plan.DueCell {
		t.Helper()
		return testcheck.Must(dueCells(t.Context(), fixture.root, fixture.store, *record, selected(cells), cells))(t)
	}
	for _, change := range []struct {
		name, file, from, to string
		// want are the cells due, each by a part of what it is said to be due for.
		want map[string]string
	}{
		{name: "a commit that changes nothing a command builds", file: "docs/notes.md", from: "notes", to: "other notes"},
		{name: "the validator's own code", file: "cmd/validate/main.go", from: "{}", to: "{ println() }"},
		{"a fix to the evaluation", "internal/evaluation/score.go", "return 1", "return 2", map[string]string{"benchmark": "internal/evaluation/score.go, which its command builds, changed"}},
		{"the guard's corpus", guardCorpus, "corpus", "other corpus", map[string]string{"guard": guardCorpus + ", which its command reads, changed"}},
		{"a function no covered run of one serving cell executed", fixture.file, "return 3", "return 4",
			map[string]string{"unread": "no covered run of the cell at the record's commit says what it executed"}},
		{"a function its covered run executed", fixture.file, "return 2", "return 5",
			map[string]string{"read": "code its covered run executed changed", "unread": "which its command builds, changed"}},
		{"a shared kernel", "kernels/cuda/ops.cu", "kernel", "other kernel", map[string]string{
			"benchmark": "kernels/cuda/ops.cu", "guard": "kernels/cuda/ops.cu", "read": "kernels/cuda/ops.cu, which every command's computation reads, changed", "unread": "kernels/cuda/ops.cu"}},
	} {
		fixture.git("reset", "-q", "--hard", measured)
		path := filepath.Join(fixture.root, change.file)
		text := string(testcheck.Must(os.ReadFile(path))(t))
		if !strings.Contains(text, change.from) {
			t.Fatalf("%s: %s holds no %q", change.name, change.file, change.from)
		}
		testcheck.NoError(t, os.WriteFile(path, []byte(strings.Replace(text, change.from, change.to, 1)), 0o644))
		fixture.commit(change.name)
		named := map[string]string{}
		for _, cell := range due(cells) {
			name, _, _ := strings.Cut(cell.Cell, " ")
			named[name] = cell.Why
		}
		for _, cell := range cells {
			why, want := named[cell.ModelName], change.want[cell.ModelName]
			if (why != "") != (want != "") || !strings.Contains(why, want) {
				t.Errorf("after %s, %s is due for %q; want %q", change.name, cell.ModelName, why, want)
			}
		}
		// The cells phase of a cycle that compares with the record measures the cells named, and no other.
		reach := testcheck.Must(reachedCells(t.Context(), fixture.root, fixture.store, record, cells))(t)
		for _, cell := range cells {
			if reach.chosen(cell) != (named[cell.ModelName] != "") {
				t.Errorf("after %s, a cycle chooses %s %t and its publication says it is due for %q", change.name, cell.ModelName, reach.chosen(cell), named[cell.ModelName])
			}
		}
	}
	fixture.git("reset", "-q", "--hard", measured)
	rewritten, unjudged := slices.Clone(cells), slices.Clone(cells)
	rewritten[1].Consumed = "other weights"
	unjudged[0].Withheld = "its weights changed as they were read"
	elsewhere := *record
	for _, row := range []struct {
		name  string
		cells []ModelValidation
		want  []string
	}{
		{"every cell as it was", cells, nil},
		{"a cell that consumes other files", rewritten, []string{"the record names no command of the cell as it is registered now", "no longer chooses"}},
		{"a cell a cycle no longer chooses", cells[:3], []string{"no longer chooses"}},
		{"a cell whose inputs cannot be judged", unjudged, []string{"its inputs cannot be judged", "no longer chooses"}},
	} {
		got := due(row.cells)
		if len(got) != len(row.want) {
			t.Errorf("%s: %d finding(s), %v; want %d", row.name, len(got), got, len(row.want))
			continue
		}
		for index, want := range row.want {
			if !strings.Contains(got[index].String(), want) {
				t.Errorf("%s: finding %d is %q; want %q in it", row.name, index, got[index], want)
			}
		}
	}
	elsewhere.Machine.Host = "another"
	if got := testcheck.Must(dueCells(t.Context(), fixture.root, fixture.store, elsewhere, selected(cells), cells))(t); len(got) != 1 || !strings.Contains(got[0].Why, "not on this machine") {
		t.Errorf("a record of another machine leaves %v due; want every cell", got)
	}
	for _, identity := range []string{"", "another driver"} {
		upgraded := *record
		upgraded.MachineIdentity = identity
		got := testcheck.Must(dueCells(t.Context(), fixture.root, fixture.store, upgraded, selected(cells), cells))(t)
		if len(got) != 1 || !strings.Contains(got[0].Why, "every cell is due") || !strings.Contains(got[0].Why, "driver") {
			t.Errorf("a record read under %q leaves %v due; want every cell, the driver named", identity, got)
		}
		reach := testcheck.Must(reachedCells(t.Context(), fixture.root, fixture.store, &upgraded, cells))(t)
		if slices.ContainsFunc(cells, func(cell ModelValidation) bool { return !reach.chosen(cell) }) {
			t.Errorf("a cycle that compares with a record read under %q leaves a cell unmeasured; want every cell chosen", identity)
		}
	}

	// A whole cycle: its trigger, its publication's check and its scorecard read one answer.
	cycle := measureFixtureCycle(t)
	agree := func(name, want string) plan.CycleDue {
		t.Helper()
		var answered, output bytes.Buffer
		testcheck.NoError(t, runArgsIn(t.Context(), cycle.roots, []string{"-cycle-due", "-root", cycle.repo}, &answered))
		var answer plan.CycleDue
		testcheck.NoError(t, json.Unmarshal(answered.Bytes(), &answer))
		checked := runArgsIn(t.Context(), cycle.roots, []string{"-check-cycle", "-root", cycle.repo}, &output)
		printed := runArgsIn(t.Context(), cycle.roots, []string{"-scorecard", "-root", cycle.repo}, &output)
		if answer.Record == "" || (len(answer.Cells) > 0) != (want != "") || (checked != nil) != (want != "") || (printed != nil) != (want != "") {
			t.Fatalf("%s: the trigger finds %v, -check-cycle %v and -scorecard %v; want each to find %q", name, answer.Cells, checked, printed, want)
		}
		if want != "" && (!strings.Contains(answer.Cells[0].Why, want) || !strings.Contains(checked.Error(), want) || !strings.Contains(printed.Error(), want)) {
			t.Fatalf("%s: the trigger says %v, -check-cycle %v and -scorecard %v; want each to say %q", name, answer.Cells, checked, printed, want)
		}
		return answer
	}
	agree("the cycle as it was published", "")
	cycle.commit(t, "docs/notes.md", "a commit that changes nothing a cell runs\n")
	testcheck.WriteTextFile(t, cycle.roots.Datasets, "unread", "new")
	agree("an unrelated commit and an unread dataset", "")
	library := filepath.Join(cycle.roots.Libraries(), "loaded.so")
	testcheck.WriteTextFile(t, cycle.roots.Libraries(), "loaded.so", "rewritten\n")
	agree("a library its cells could load", "the data root no longer holds what its cells read: libraries changed")
	testcheck.NoError(t, os.Remove(library))
	// A lane test whose code a commit changes is due and named, and starts no cycle: no cell runs that code.
	testcheck.WriteTextFile(t, cycle.repo, "internal/lane/lane_model_test.go", "//go:build modeltest\n\npackage lane\n\nimport \"testing\"\n\nfunc TestLane(t *testing.T) { _ = Value() }\n")
	cycle.commit(t, "internal/lane/lane.go", "package lane\n\n// Value is read by the lane's test.\nfunc Value() int { return 1 }\n")
	lanes := testcheck.Must(cycleSuites(t.Context(), cycle.repo))(t)
	if len(lanes) == 0 {
		t.Fatal("the fixture's checkout has no cycle lane")
	}
	passed := runTestGit(t, cycle.repo, "rev-parse", "HEAD")
	testcheck.NoError(t, plan.RecordEachTestResult(testcheck.Must(processlock.TrunkOf(t.Context(), cycle.repo))(t), map[string]plan.TestResult{
		plan.PassedTest(modulePrefix+"internal/lane", "TestLane"): {Commit: passed, Lane: lanes[0].Name, Ended: time.Now()}}))
	cycle.commit(t, "internal/lane/lane.go", "package lane\n\n// Value is read by the lane's test.\nfunc Value() int { return 2 }\n")
	if tests := agree("a commit a lane test alone runs", "").Tests; len(tests) != 1 || tests[0].Cell != "internal/lane TestLane" || !strings.Contains(tests[0].Why, passed[:12]) {
		t.Fatalf("after a change to the code a lane test runs the tests due are %v; want it alone, with the commit it last passed at", tests)
	}
	cycle.commit(t, "kernels/cuda/ops.cu", "// kernel\n")
	agree("a shared kernel", "what a cycle measures moved in 1 commit(s)")
}
