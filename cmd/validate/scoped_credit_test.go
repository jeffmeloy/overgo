package main

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// scopedCells is a fixture checkout whose guard cells' command says in a log, outside the checkout, each time it
// starts: whether as a preflight or a measurement, and for which model's weights. It ends failed while a file named
// for the weights with ".fails" stands beside them.
type scopedCells struct {
	root, storeRoot, models, log string
	store                        *overgodb.Store
	trunk                        processlock.Trunk
	// registered is each model as the store first registered it, which its cells keep while its weights change.
	registered map[string]artifact.ID
}

func newScopedCells(t *testing.T) scopedCells {
	t.Helper()
	root, _ := fixtureRepository(t)
	log := filepath.Join(t.TempDir(), "starts")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/longform/main.go", fmt.Sprintf(`package main

import (
	"os"
	"path/filepath"
)

func main() {
	weights, kind := os.Args[len(os.Args)-1], "measure "
	if os.Getenv(%q) != "" {
		kind = "preflight "
	}
	file, err := os.OpenFile(%q, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err == nil {
		_, err = file.WriteString(kind + filepath.Base(weights) + "\n")
	}
	if _, fails := os.Stat(weights + ".fails"); err != nil || file.Close() != nil || fails == nil {
		os.Exit(1)
	}
}
`, clioptions.PreflightEnvironment, log))
	roots, store := overgodbtest.DataRoot(t)
	return scopedCells{
		root: root, storeRoot: testcheck.Must(filepath.Abs(roots.Store))(t), models: roots.Models, log: log, store: store,
		trunk:      testcheck.Must(processlock.RepositoryTrunkOf(t.Context(), root))(t),
		registered: map[string]artifact.ID{},
	}
}

// write writes the weights of the model named, as content.
func (cells scopedCells) write(t *testing.T, name, content string) {
	t.Helper()
	testcheck.NoError(t, os.WriteFile(filepath.Join(cells.models, name), []byte(content), 0o600))
}

// plan is the guard cells of the models named, bound to the weights they have now.
func (cells scopedCells) plan(t *testing.T, names ...string) Plan {
	t.Helper()
	bound := make([]ModelValidation, len(names))
	for index, name := range names {
		weights := filepath.Join(cells.models, name)
		if _, registered := cells.registered[name]; !registered {
			cells.registered[name] = creditModel(t, cells.store, weights)
		}
		bound[index] = ModelValidation{
			Model: cells.registered[name], ModelName: name, Kind: recipe.TaskInference, Validation: guardValidation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name), Location: weights,
		}
	}
	testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), cells.store, bound))
	selected := Plan{}
	for _, cell := range bound {
		selected.Run = append(selected.Run, Selected{ModelValidation: cell})
	}
	return selected
}

// run runs selected under ctx and returns what the run said, its error and the starts the cells' command logged, which
// it clears.
func (cells scopedCells) run(t *testing.T, ctx context.Context, selected Plan, scope runScope) (said string, err error, starts string) {
	t.Helper()
	var out bytes.Buffer
	err = executeRun(ctx, &out, cells.root, cells.storeRoot, nil, selected, scope)
	logged, readErr := os.ReadFile(cells.log)
	if readErr != nil && !os.IsNotExist(readErr) {
		t.Fatal(readErr)
	}
	if readErr == nil {
		testcheck.NoError(t, os.Remove(cells.log))
	}
	return out.String(), err, string(logged)
}

// TestScopedMeasurementIsReusedOnlyForTheSameCell holds a run of chosen cells by hand (validate -run -model) to the
// credit the trunk's cycles keep. Such a run kept none: it measured its cell again whatever its last measurement had
// found, and the cycle after it measured the cell once more. Its first measurement of a cell starts the cell's command
// once to check it and once to measure it, having said that no measurement of it is kept. The run again starts
// nothing, the preflight neither, and says when the measurement that credits the cell ended. The cells phase of the
// next cycle, reading the file the loop names it, credits that cell and measures the other alone. The credit is the
// cell's and its inputs': once the code its command runs is other code it is measured again and said so, and a
// measurement that failed credits nothing and is said to have failed before the cell is measured again.
func TestScopedMeasurementIsReusedOnlyForTheSameCell(t *testing.T) {
	// A run trims build paths. A standalone scorecard verifier doesn't
	// inherit its GOFLAGS, but must still recognize the same command.
	t.Setenv("GOFLAGS", "")
	testcheck.NoError(t, landing.TrimBuilds())
	cells := newScopedCells(t)
	cells.write(t, "first.gguf", "weights")
	cells.write(t, "second.gguf", "others")
	var noted bytes.Buffer
	hand := testcheck.Must(scopedCredit(t.Context(), &noted, cells.trunk, cells.storeRoot))(t)
	cycle := withRecords(t.Context(), runRecords{credit: processlock.CycleCredit.Path(cells.trunk)})
	if recordsOf(hand) != recordsOf(cycle) || noted.Len() != 0 {
		t.Fatalf("a run of chosen cells by hand keeps %+v, having said %q; want the credit a cycle of the trunk is named, %+v", recordsOf(hand), noted.String(), recordsOf(cycle))
	}
	for _, step := range []struct {
		what        string
		ctx         context.Context
		scope       runScope
		names       []string
		before      func()
		fails       bool
		starts, say string
	}{
		{what: "the first run of the cell by hand", ctx: hand, scope: scopeCycle, names: []string{"first.gguf"},
			starts: "preflight first.gguf\nmeasure first.gguf\n", say: "it is measured: no measurement of it is kept"},
		{what: "the run again from an untrimmed caller", ctx: hand, scope: scopeCycle, names: []string{"first.gguf"},
			before: func() { t.Setenv("GOFLAGS", "") },
			say:    "first.gguf credited: its measurement ended "},
		{what: "the next cycle's cells", ctx: cycle, scope: scopeCells, names: []string{"first.gguf", "second.gguf"},
			starts: "measure second.gguf\n", say: "first.gguf credited: its measurement ended "},
		{what: "a run by hand once the cells' command is other code", ctx: hand, scope: scopeCells, names: []string{"first.gguf"},
			before: func() {
				command := filepath.Join(cells.root, "cmd", "longform", "main.go")
				testcheck.NoError(t, os.WriteFile(command, append(testcheck.Must(os.ReadFile(command))(t), "\n// changed\n"...), 0o600))
			},
			starts: "measure first.gguf\n", say: "it is measured: the code its command runs has changed since its measurement ended "},
		{what: "a run by hand that fails", ctx: hand, scope: scopeCells, names: []string{"second.gguf"}, fails: true,
			before: func() { cells.write(t, "second.gguf.fails", "") },
			starts: "measure second.gguf\n", say: "it is measured: the code its command runs has changed since its measurement ended "},
		{what: "the run after the one that failed", ctx: hand, scope: scopeCells, names: []string{"second.gguf"},
			before: func() { testcheck.NoError(t, os.Remove(filepath.Join(cells.models, "second.gguf.fails"))) },
			starts: "measure second.gguf\n", say: " failed\n"},
		{what: "the cycle after both", ctx: cycle, scope: scopeCells, names: []string{"first.gguf", "second.gguf"},
			say: "second.gguf credited: its measurement ended "},
	} {
		if step.before != nil {
			step.before()
		}
		said, err, starts := cells.run(t, step.ctx, cells.plan(t, step.names...), step.scope)
		if (err != nil) != step.fails || starts != step.starts || !strings.Contains(said, step.say) {
			t.Fatalf("%s started %q and ended %v; want it to start %q, to fail %t and to say %q:\n%s", step.what, starts, err, step.starts, step.fails, step.say, said)
		}
	}
}

// TestScopedRunStartsNoUnrelatedWork holds a run of one model's cells by hand to that model's cells and to the one file
// it may write. Its plan holds no lane and no other model's cell, and its run starts the one cell's command and nothing
// else. Beside a measurement run that lives, whose cells phase keeps the trunk's credit, and where that credit is
// another store's, it reads and keeps none, says so, and leaves the cycle's credit, its state and the run's record as
// they were. Once the run has ended it keeps the cell's ending in the trunk's credit beside the endings the cycle kept
// there, a failure of another cell among them, and still writes neither the cycle's state nor the run's record.
func TestScopedRunStartsNoUnrelatedWork(t *testing.T) {
	t.Parallel()
	cells := newScopedCells(t)
	cells.write(t, "first.gguf", "weights")
	cells.write(t, "second.gguf", "others")
	whole := cells.plan(t, "first.gguf", "second.gguf")
	// A close takes serving and user-size timings. Running a proof with a
	// stopwatch does not by itself make it a performance obligation.
	atClose := whole
	atClose.Run = append([]Selected(nil), whole.Run...)
	atClose.Run[0].Validation = servingValidation
	atClose.Run[1].Validation = "video-proof"
	atClose.Background = whole.Run
	closing := testcheck.Must(reachedPlan(atClose, cells.root, cells.storeRoot, nil))(t)
	if len(closing.Run) != 1 || closing.Run[0].Validation != servingValidation || len(closing.Background) != 0 || len(closing.commands) != 1 || pendingMeasurement(closing.Run[0]).required != 1 {
		t.Fatalf("close scheduled %d requests, %d background commands and %d bindings, want the one serving timing", len(closing.Run), len(closing.Background), len(closing.commands))
	}
	whole.Suites = []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./absent"}}}
	only := testcheck.Must(whole.OnlyModel("first.gguf", func(cell ModelValidation) bool { return cell.ModelName == "first.gguf" }))(t)
	if len(only.Suites) != 0 || len(only.Run) != 1 || len(only.Background)+len(only.MeasuredOnce) != 0 {
		t.Fatalf("the plan of one model holds %d lanes, %d cells and %d others; want its one cell alone", len(only.Suites), len(only.Run), len(only.Background)+len(only.MeasuredOnce))
	}
	credit := testcheck.Must(processlock.CycleCredit.Place(cells.trunk))(t)
	state, record := processlock.CycleState.Path(cells.trunk), processlock.MeasurementRun.Path(cells.trunk)
	// The cycle's credit holds the other cell's failure, as its cells phase kept it.
	cycle := testcheck.Must(openCellCredit(credit, cells.storeRoot, cellCode(t.Context(), cells.root, cells.storeRoot, runReach(t.Context(), cells.root), map[string]string{})))(t)
	testcheck.NoError(t, cycle.record(whole.Run[1].ModelValidation, true))
	testcheck.WriteTextFile(t, filepath.Dir(state), filepath.Base(state), "{\"key\":\"kept\"}\n")
	start, read := processcontrol.ProcessStart(os.Getpid())
	if !read {
		t.Fatal("this process's start cannot be read")
	}
	running := plan.MeasurementRun{Commit: "fc0a24612d07aaaa", Process: os.Getpid(), ProcessStart: start, Started: time.Now().Add(-time.Minute)}
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	kept := func() [3]string {
		var files [3]string
		for index, path := range []string{credit, state, record} {
			files[index] = string(testcheck.Must(os.ReadFile(path))(t))
		}
		return files
	}
	before := kept()
	other := filepath.Join(filepath.Dir(cells.storeRoot), "another-store")
	for _, beside := range []struct{ what, store, say string }{
		{"a measurement run that lives", cells.storeRoot, "the measurement run at fc0a24612d07 is running"},
		{"a credit of another store", other, "the credit the trunk keeps is of the store " + cells.storeRoot},
	} {
		var noted bytes.Buffer
		hand := testcheck.Must(scopedCredit(t.Context(), &noted, cells.trunk, beside.store))(t)
		if recordsOf(hand).credit != "" || !strings.Contains(noted.String(), beside.say) {
			t.Fatalf("beside %s a run by hand keeps the credit %q, having said %q; want none, and %q said", beside.what, recordsOf(hand).credit, noted.String(), beside.say)
		}
		said, err, starts := cells.run(t, hand, only, scopeCycle)
		if err != nil || starts != "preflight first.gguf\nmeasure first.gguf\n" || kept() != before {
			t.Fatalf("beside %s a run of one model's cell started %q and ended %v, the cycle's files as they were: %t; want its one cell checked and measured and nothing written:\n%s", beside.what, starts, err, kept() == before, said)
		}
	}
	running.Ended = time.Now()
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	before = kept()
	hand := testcheck.Must(scopedCredit(t.Context(), &bytes.Buffer{}, cells.trunk, cells.storeRoot))(t)
	said, err, starts := cells.run(t, hand, only, scopeCycle)
	after := kept()
	if err != nil || starts != "preflight first.gguf\nmeasure first.gguf\n" || after[1] != before[1] || after[2] != before[2] {
		t.Fatalf("after the measurement run a run of one model's cell started %q and ended %v; want its one cell checked and measured, the cycle's state and the run's record as they were:\n%s", starts, err, said)
	}
	together := testcheck.Must(openCellCredit(credit, cells.storeRoot, cycle.code))(t)
	passed, _, err := together.standing(whole.Run[0].ModelValidation)
	_, failed, failedErr := together.standing(whole.Run[1].ModelValidation)
	if err != nil || failedErr != nil || !passed || !failed {
		t.Fatalf("the trunk's credit holds the measured cell's pass: %t (%v), and the other cell's failure the cycle kept: %t (%v); want both", passed, err, failed, failedErr)
	}
	// A failure another run keeps after this one read the file stands once this one keeps an ending of its own: written
	// from what it had read, the file said the failed cell passed.
	testcheck.NoError(t, cycle.record(whole.Run[0].ModelValidation, true))
	testcheck.NoError(t, together.record(whole.Run[1].ModelValidation, false))
	last := testcheck.Must(openCellCredit(credit, cells.storeRoot, cycle.code))(t)
	if passed, failed, err := last.standing(whole.Run[0].ModelValidation); err != nil || passed || !failed {
		t.Fatalf("a cell another run kept as failed reads passed %t, failed %t (%v) after a run that had read its pass kept another cell's ending; want its failure", passed, failed, err)
	}
	if passed, _, err := last.standing(whole.Run[1].ModelValidation); err != nil || !passed {
		t.Fatalf("the ending the later run kept reads passed %t (%v); want its pass", passed, err)
	}
}
