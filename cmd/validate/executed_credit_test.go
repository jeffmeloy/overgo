package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// The fixture of TestACellKeepsItsCreditWhenCodeItNeverRanChanges, a module beside this checkout in one workspace, so its
// command starts its child through this checkout's processcontrol: the command runs A, its child, the command's own
// binary again, runs B, and C runs nowhere; ready is a package-level declaration of the file they share, computed as
// the package initializes.
const (
	creditModule = "overgo/fixture"
	creditWork   = "internal/work/work.go"
	creditCode   = "package work\n\nimport \"os\"\n\n// ready is computed as the package initializes.\nvar ready = os.Getpid() > 0\n\n" +
		"// A runs in the command's process.\nfunc A() bool { return ready }\n\n// B runs in the command's child.\nfunc B() int { return 2 }\n\n" +
		"// C runs nowhere.\nfunc C() int { return 3 }\n"
	creditCommand = "package main\n\nimport (\n\t\"context\"\n\t\"os\"\n\t\"syscall\"\n\n\t\"overgo/fixture/internal/work\"\n\t\"overgo/internal/dataroot/readnotes\"\n\t\"overgo/internal/processcontrol\"\n)\n\n" +
		"func main() {\n\t_ = readnotes.Runtime(os.Getenv(\"FIXTURE_RUNTIME\"))\n\tswitch os.Getenv(\"FIXTURE_CHILD\") {\n\tcase \"exit\":\n\t\tos.Exit(work.B() - 2)\n\tcase \"killed\":\n\t\t_ = work.B()\n" +
		"\t\t_ = syscall.Kill(os.Getpid(), syscall.SIGKILL)\n\t}\n\t_ = work.A()\n\tif os.Getenv(\"FIXTURE_C\") != \"\" {\n\t\t_ = work.C()\n\t}\n\tmode := \"exit\"\n\tif os.Getenv(\"FIXTURE_KILL\") != \"\" {\n\t\tmode = \"killed\"\n\t}\n" +
		"\texecutable, err := os.Executable()\n\tif err == nil {\n\t\t_, err = processcontrol.Run(context.Background(), processcontrol.Command{Path: executable, Env: append(os.Environ(), \"FIXTURE_CHILD=\"+mode)})\n\t}\n" +
		"\tif err != nil {\n\t\tos.Exit(1)\n\t}\n}\n"
)

// TestACellKeepsItsCreditWhenCodeItNeverRanChanges holds a measured cell to what its own run executed (SQA-780): a
// covered run of its command, the command's process running A and its child, started through processcontrol, running B,
// keeps the cell's reach, and a change to C, a function of a file its build compiles that no process of it ran, leaves
// the cell credited and unchosen, where every file of its build had voided its credit and chosen it. A change to A, to
// B, or to a package-level declaration of the file A runs in voids its credit and chooses it, as does a change to C once
// its covered run left its child's coverage unwritten, the child killed: what it executed is then not known, and the
// cell is judged by everything its build names. A program the command chose on the machine and noted, as FFmpeg is, holds
// the credit of that cell and no other's, though no code, data or machine changed with it (SQA-938).
func TestACellKeepsItsCreditWhenCodeItNeverRanChanges(t *testing.T) {
	ctx := t.Context()
	checkout := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	root, storeRoot := t.TempDir(), filepath.Join(t.TempDir(), "overgodb-store")
	git := func(args ...string) string {
		return runTestGit(t, root, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	for name, text := range map[string]string{"go.mod": "module " + creditModule + "\n\ngo 1.26\n", "go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		creditWork: creditCode, "cmd/recipe/main.go": creditCommand, ".gitignore": "go.work.sum\n"} {
		testcheck.WriteTextFile(t, root, name, text)
	}
	t.Setenv("GOFLAGS", "")
	t.Setenv("GOWORK", filepath.Join(root, "go.work"))
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	cell := servingCells(t, "executed")("fixture").ModelValidation
	name, args, environment, err := cellCommand(cell, storeRoot)
	testcheck.NoError(t, err)
	capture := func(complete bool, extra ...string) {
		t.Helper()
		var output strings.Builder
		captureCell(ctx, &output, root, &cellCredit{Store: storeRoot}, cell, "fixture", args, time.Minute, func(ctx context.Context, cover []string) error {
			return runCell(ctx, io.Discard, root, name, args, slices.Concat(environment, extra, cover)...)
		})
		if complete && strings.Contains(output.String(), "is not read") {
			t.Fatal(output.String())
		}
	}
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	record := func() {
		t.Helper()
		testcheck.NoError(t, testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t).record(cell, false))
	}
	// A new coverage run cannot change an existing measurement's binary.
	record()
	capture(true)
	prior := testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t)
	if !creditedTo(t, prior, cell) {
		t.Fatal("capturing coverage invalidated an unchanged measured build")
	}
	record()
	kept := testcheck.Must(plan.CellReach(testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)))(t)[cellIdentity(cell)]
	if len(kept) != 1 {
		t.Fatalf("the covered run kept %d reaches of the cell; want 1", len(kept))
	}
	executed := slices.Collect(kept[0].Functions())
	if kept[0].Spawns || kept[0].Commit != base || !slices.Contains(executed, creditWork+" A") || !slices.Contains(executed, creditWork+" B") || slices.Contains(executed, creditWork+" C") {
		t.Fatalf("the covered run kept %+v executing %v; want a reach at %s naming A and the child's B, and no C", kept[0], executed, base)
	}
	// A close can reuse the earlier covered binary without another covered
	// run. A later capture on a different driver must not shadow it.
	testcheck.WriteTextFile(t, root, creditWork, strings.Replace(creditCode, "return 3", "return 3 - 0", 1))
	git("commit", "-q", "-am", "uncovered close after unrelated edit")
	base = git("rev-parse", "HEAD")
	testcheck.NoError(t, plan.RecordCellReach(testcheck.Must(processlock.TrunkOf(ctx, root))(t), cellIdentity(cell),
		plan.ExecutedReach{Commit: base, Machine: "other driver", Build: kept[0].Build, Inputs: kept[0].Inputs, Functions: []string{creditWork + " C"}}))
	// An edit to A before the close breaks the chain. A subsequent
	// edit to C must then be judged by the full command build.
	altered := strings.Replace(creditCode, "return ready", "return ready && true", 1)
	testcheck.WriteTextFile(t, root, creditWork, altered)
	git("commit", "-q", "-am", "executed code changed before close")
	uncovered := git("rev-parse", "HEAD")
	testcheck.WriteTextFile(t, root, creditWork, strings.Replace(altered, "return 3", "return 3 + 0", 1))
	git("commit", "-q", "-am", "other mode changed after close")
	if !testcheck.Must(chosenCells(ctx, root, storeRoot, uncovered, []ModelValidation{cell}))(t)(cell) {
		t.Fatal("a covered run that did not hold at the close narrowed a later change")
	}
	for _, row := range []struct {
		name, from, to string
		incomplete     bool
		reached        bool
	}{
		{"C, which nothing ran", "return 3", "return 3 + 0", false, false},
		{"A, which the command ran", "return ready", "return ready && true", false, true},
		{"B, which its child ran", "return 2", "return 2 + 0", false, true},
		{"a package-level declaration of the file A runs in", "os.Getpid() > 0", "os.Getpid() >= 0", false, true},
		{"C, after a covered run whose child wrote no coverage", "return 3", "return 3 + 0", true, true},
	} {
		git("reset", "-q", "--hard", base)
		if row.incomplete {
			capture(false, "FIXTURE_KILL=1")
			record()
		}
		testcheck.WriteTextFile(t, root, creditWork, strings.Replace(creditCode, row.from, row.to, 1))
		git("commit", "-q", "-am", row.name)
		credited := creditedTo(t, testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t), cell)
		cells := []ModelValidation{cell}
		chosen := testcheck.Must(chosenCells(ctx, root, storeRoot, base, cells))(t)(cell)
		if credited == row.reached || chosen != row.reached {
			t.Errorf("after a change to %s the cell is credited %t and chosen %t; want credited %t and chosen %t", row.name, credited, chosen, !row.reached, row.reached)
		}
	}
	git("reset", "-q", "--hard", base)
	tools, credits := t.TempDir(), filepath.Join(t.TempDir(), "cycle_credit.json")
	testcheck.WriteTextFile(t, tools, "ffmpeg", "#!/bin/sh\n")
	opened := func() *cellCredit {
		return testcheck.Must(openCellCredit(credits, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t)
	}
	unrelated := servingCells(t, "unrelated")("fixture").ModelValidation
	for _, run := range []struct {
		cell    ModelValidation
		runtime string
	}{{cell, filepath.Join(tools, "ffmpeg")}, {unrelated, ""}} {
		credit := opened()
		noting, ended, err := credit.reading()
		testcheck.NoError(t, err)
		testcheck.NoError(t, runCell(ctx, io.Discard, root, name, args, slices.Concat(environment, noting, []string{"FIXTURE_RUNTIME=" + run.runtime})...))
		ended()
		testcheck.NoError(t, credit.record(run.cell, false))
	}
	if now := opened(); !creditedTo(t, now, cell) || !creditedTo(t, now, unrelated) {
		t.Fatal("with nothing changed the cell that ran a program of the machine and the one that ran none are not both credited")
	}
	testcheck.WriteTextFile(t, tools, "ffmpeg", "#!/bin/sh\nexit 0\n")
	if now := opened(); creditedTo(t, now, cell) || !creditedTo(t, now, unrelated) {
		t.Errorf("after the program was replaced the cell that ran it is credited %t and the one that ran none %t; want the second alone", creditedTo(t, now, cell), creditedTo(t, now, unrelated))
	}
	// The replay of a change to C between two covered runs that ran A and B saves the cell and misses nothing; one
	// whose later run executed C, as a run of other inputs may, misses it, which fails the replay.
	// Advance on the same branch. Returning to base cannot replace a newer capture.
	capture(true)
	replay := func(message, edit string, later ...string) (string, error) {
		testcheck.WriteTextFile(t, root, creditWork, strings.Replace(creditCode, "return 3", edit, 1))
		git("commit", "-q", "-am", message)
		capture(true, later...)
		var output strings.Builder
		err := runArgs(ctx, []string{"-root", root, "-replay-reach"}, nil, &output)
		return output.String(), err
	}
	if output, err := replay("C, between two runs of A and B", "return 3 + 0"); err != nil || !strings.Contains(output, "so 1 saved") || !strings.Contains(output, "no miss") {
		t.Errorf("the replay of a change to C, which neither run executed, said %q and %v; want one cell saved and no miss", output, err)
	}
	if _, err := replay("C, which the later run executed", "return 3 - 0", "FIXTURE_C=1"); err == nil || !strings.Contains(err.Error(), "1 miss") {
		t.Errorf("the replay of a change to C, which the later run executed, ended %v; want one miss", err)
	}
}

// fakeGo is a go command that logs its arguments and, asked to build, writes a binary that keeps its environment and
// then runs the hook its environment names, if any, with its arguments.
const fakeGo = "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$FAKE_GO_LOG\"\nprevious=\"\"\nfor argument in \"$@\"; do\n\tif [ \"$previous\" = \"-o\" ]; then\n" +
	"\t\tprintf '#!/bin/sh\\nenv > \"%s\"\\n[ -z \"$FAKE_RUN_HOOK\" ] || exec \"$FAKE_RUN_HOOK\" \"$@\"\\n' \"$FAKE_RUN_ENV\" > \"$argument\"\n" +
	"\t\tchmod +x \"$argument\"\n\tfi\n\tprevious=\"$argument\"\ndone\n"

// TestATimedCellRunsTheBuildItAlwaysRan holds a cell's timed run to the binary and environment it ran before covered runs
// were read (SQA-780): its tool is built with exactly the arguments a run's tools are, none that counts what it executes,
// and it runs with no coverage folder named; only a covered run's builds of the run's tools (coverKey) count it.
func TestATimedCellRunsTheBuildItAlwaysRan(t *testing.T) {
	bin, logs := t.TempDir(), t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(bin, "go"), []byte(fakeGo), 0o755))
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("FAKE_GO_LOG", filepath.Join(logs, "go.log"))
	t.Setenv("FAKE_RUN_ENV", filepath.Join(logs, "env"))
	args := []string{"run", "./cmd/recipe", "measure", "-task", "inference", "/models/timed"}
	linked := " -buildvcs=false -ldflags=" + strings.TrimSpace("-s -w "+inferencesurface.Linked()) + " ./cmd/recipe"
	for _, cover := range []string{"", "overgo"} {
		tools, ctx := &gosource.Binaries{}, t.Context()
		if cover != "" {
			ctx = context.WithValue(ctx, coverKey{}, cover)
		}
		testcheck.NoError(t, runCell(context.WithValue(ctx, runToolsKey{}, tools), io.Discard, t.TempDir(), "go", args))
		testcheck.NoError(t, tools.Remove())
		built := strings.Split(strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(logs, "go.log")))(t))), "\n")
		ran := string(testcheck.Must(os.ReadFile(filepath.Join(logs, "env")))(t))
		want := linked
		if cover != "" {
			want = " -coverpkg=" + cover + "/..." + linked
		}
		if last := built[len(built)-1]; !strings.HasPrefix(last, "build -o ") || !strings.HasSuffix(last, want) || strings.Count(last, " -cover") != strings.Count(want, " -cover") {
			t.Errorf("a run whose tools cover %q built go %s; want go build -o <binary>%s", cover, last, want)
		}
		if strings.Contains(ran, "GOCOVERDIR=") || strings.Contains(ran, processcontrol.CoverFolderEnvironment+"=") {
			t.Errorf("a cell's run was started with a coverage folder named:\n%s", ran)
		}
	}
}

// TestARunCapturesWithOneBuildOnlyWhereNoReachHolds holds a run's covered runs to what they read (SQA-793): two cells a
// run captures build the covered command they share once, as the run builds its timed tools, where each cell had built
// and removed covered tools of its own; a cell whose kept reach was read under the inputs it has now, at code nothing has
// changed since, runs no covered command, where every passed cell had run one again, while one whose reach names no
// inputs runs one. Progress names the cell until its covered run ends. An unfiltered baseline measures the same
// command without building or running it again for coverage (SQA-948).
func TestARunCapturesWithOneBuildOnlyWhereNoReachHolds(t *testing.T) {
	// Serial: it puts a go of its own first on the process's PATH.
	bin, logs := t.TempDir(), t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(bin, "go"), []byte(fakeGo), 0o755))
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	goLog, covered, snapshots := filepath.Join(logs, "go.log"), filepath.Join(logs, "covered.log"), t.TempDir()
	t.Setenv("FAKE_GO_LOG", goLog)
	t.Setenv("FAKE_RUN_ENV", filepath.Join(logs, "env"))
	record := filepath.Join(t.TempDir(), "run.json")
	// The hook a built command runs: a covered run logs its arguments and keeps the run's record as it stands.
	hook := filepath.Join(bin, "hook")
	testcheck.NoError(t, os.WriteFile(hook, []byte(fmt.Sprintf("#!/bin/sh\n[ -n \"$GOCOVERDIR\" ] || exit 0\nprintf '%%s\\n' \"$*\" >> '%s'\ncp '%s' '%s'/$$.json 2>/dev/null\nexit 0\n",
		covered, record, snapshots)), 0o755))
	t.Setenv("FAKE_RUN_HOOK", hook)
	fixture := newCostCells(t)
	root, storeRoot := fixture.root, fixture.store
	cell := fixture.cell
	first, held, second, unkept := cell("first"), cell("held"), cell("second"), cell("unkept")
	store, recipes, attempt := youngStore(t, "preflight", []string{"first"})
	first.Recipe = recipes["first"]
	credit := filepath.Join(t.TempDir(), "credit.json")
	ctx := withRecords(t.Context(), runRecords{record: record, credit: credit})
	measurements := 0
	measure := func(context.Context, io.Writer, func() error) (landing.Reading, error) {
		measurements++
		return landing.Reading{}, nil
	}
	run := func(selected Plan) string {
		t.Helper()
		testcheck.NoError(t, os.RemoveAll(goLog))
		testcheck.NoError(t, os.RemoveAll(covered))
		began := time.Now()
		testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
		var out strings.Builder
		testcheck.NoError(t, executeMeasured(ctx, &out, root, storeRoot, nil, selected, scopeCells, measure))
		return out.String()
	}
	// A baseline runs -cells without -reached. A second run could neither narrow a later selection
	// nor save a measurement on resume at the same build.
	baseline := Plan{Run: []Selected{first}}
	run(baseline)
	if ran, err := os.ReadFile(covered); measurements != 1 || !os.IsNotExist(err) {
		t.Fatalf("baseline timed %d and ran %q under coverage (%v), want one measurement and no coverage", measurements, ran, err)
	}
	if kept := testcheck.Must(plan.CellReach(fixture.trunk))(t); len(kept) != 0 {
		t.Fatal("an unfiltered baseline wrote the trunk's cell reaches")
	}
	if out := run(baseline); measurements != 1 {
		t.Fatalf("resuming the baseline repeated its timed measurement\n%s", out)
	}
	// The first reading lies on a noisy timing bound (99 + 8*1).
	// Only the outstanding median and the uncredited cell need readiness.
	at := func(commit string, ms int) {
		attempt("first", commit, func(o *runrecord.ServingObservation) {
			o.MeasuredNS = uint64(time.Duration(ms) * time.Millisecond)
			o.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: o.MeasuredNS}}
		})
	}
	for n := 98; n <= 102; n++ {
		at(strings.Repeat("a", 40), n)
	}
	for _, n := range []int{107, 99, 98} {
		at(fixture.base, n)
		var said strings.Builder
		testcheck.NoError(t, store.Refresh(ctx))
		testcheck.NoError(t, executeMeasured(ctx, &said, root, storeRoot, store, Plan{Run: []Selected{first, second}}, scopePreflight, measure))
		if strings.Contains(said.String(), ": first serving") != (n != 98) || !strings.Contains(said.String(), ": second serving") || measurements != 1 {
			t.Fatalf("after %d ms, preflight should check only unfinished cells, got %q (%d measurements)", n, said.String(), measurements)
		}
	}
	testcheck.NoError(t, os.Remove(credit))

	// A regular cycle spends no extra runs on coverage. An explicit capture
	// request reads missing inputs and keeps a matching reach.
	fixture.seed(held.ModelValidation, fixture.base, plan.ExecutedReach{})
	testcheck.NoError(t, plan.RecordCellReach(fixture.trunk, cellIdentity(unkept.ModelValidation), plan.ExecutedReach{Commit: fixture.base, Machine: plan.MachineIdentity(), Functions: []string{"cmd/recipe/main.go main"}, Build: "./cmd/recipe"}))
	selected := Plan{Run: []Selected{first, held, unkept, second}}
	selected = testcheck.Must(reachedPlan(selected, root, storeRoot, nil))(t)
	run(selected)
	if ran, err := os.ReadFile(covered); !os.IsNotExist(err) {
		t.Fatalf("cycle ran unrequested coverage %q (%v)", ran, err)
	}
	testcheck.NoError(t, os.Remove(credit))
	selected.capture = true
	out := run(selected)
	built := 0
	for line := range strings.Lines(string(testcheck.Must(os.ReadFile(goLog))(t))) {
		if strings.HasPrefix(line, "build -o ") && strings.Contains(line, " -coverpkg=") && strings.HasSuffix(strings.TrimSpace(line), " ./cmd/recipe") {
			built++
		}
	}
	if built != 1 {
		t.Errorf("a run that captured three cells built the covered ./cmd/recipe %d times; want once\n%s", built, out)
	}
	ran, _ := os.ReadFile(covered)
	for _, want := range []struct {
		cell Selected
		runs int
	}{{first, 1}, {held, 0}, {unkept, 1}, {second, 1}} {
		if got := strings.Count(string(ran), want.cell.Location+"\n"); got != want.runs {
			t.Errorf("the run ran %s covered %d times; want %d\n%s", want.cell.ModelName, got, want.runs, out)
		}
	}
	taken := testcheck.Must(os.ReadDir(snapshots))(t)
	if len(taken) == 0 {
		t.Fatalf("no covered run read the run's record\n%s", out)
	}
	for _, snapshot := range taken {
		var during plan.MeasurementRun
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(snapshots, snapshot.Name()), &during))
		progress := during.Phases[0].Cells
		if progress == nil || !slices.ContainsFunc([]Selected{first, unkept, second}, func(cell Selected) bool {
			return strings.HasPrefix(progress.Current, displayName(cell.ModelValidation)+" ")
		}) {
			t.Errorf("while a cell's covered run ran, the run's progress was %+v; want the cell named measuring", progress)
		}
	}
}
