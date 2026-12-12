package main

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gosource"
	"overgo/internal/inferencesurface"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/scorecard"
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
	creditCommand = "package main\n\nimport (\n\t\"context\"\n\t\"os\"\n\t\"syscall\"\n\n\t\"overgo/fixture/internal/work\"\n\t\"overgo/internal/processcontrol\"\n)\n\n" +
		"func main() {\n\tswitch os.Getenv(\"FIXTURE_CHILD\") {\n\tcase \"exit\":\n\t\tos.Exit(work.B() - 2)\n\tcase \"killed\":\n\t\t_ = work.B()\n" +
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
// cell is judged by everything its build names.
func TestACellKeepsItsCreditWhenCodeItNeverRanChanges(t *testing.T) {
	ctx := t.Context()
	checkout := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	root, storeRoot := t.TempDir(), filepath.Join(t.TempDir(), "overgodb-store")
	git := func(args ...string) string {
		return runTestGit(t, root, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	for name, text := range map[string]string{"go.mod": "module " + creditModule + "\n\ngo 1.26\n", "go.work": "go 1.26\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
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
		err := captureReach(ctx, root, cellIdentity(cell), commandBuild(args), time.Minute, func(ctx context.Context, cover []string) error {
			return runCell(ctx, io.Discard, root, name, args, slices.Concat(environment, extra, cover)...)
		})
		if complete {
			testcheck.NoError(t, err)
		}
	}
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	record := func() {
		t.Helper()
		testcheck.NoError(t, testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot)))(t).record(cell, false))
	}
	capture(true)
	record()
	kept := testcheck.Must(plan.CellReach(root))(t)[cellIdentity(cell)]
	if len(kept) != 1 {
		t.Fatalf("the covered run kept %d reaches of the cell; want 1", len(kept))
	}
	executed := slices.Collect(kept[0].Functions())
	if kept[0].Spawns || kept[0].Commit != base || !slices.Contains(executed, creditWork+" A") || !slices.Contains(executed, creditWork+" B") || slices.Contains(executed, creditWork+" C") {
		t.Fatalf("the covered run kept %+v executing %v; want a reach at %s naming A and the child's B, and no C", kept[0], executed, base)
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
		credited := creditedTo(t, testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot)))(t), cell)
		chosen := testcheck.Must(reachedCells(ctx, root, storeRoot, &scorecard.Record{Commit: base}, []ModelValidation{cell}))(t)(cell)
		if credited == row.reached || chosen != row.reached {
			t.Errorf("after a change to %s the cell is credited %t and chosen %t; want credited %t and chosen %t", row.name, credited, chosen, !row.reached, row.reached)
		}
	}
	// The replay of a change to C between two covered runs that ran A and B saves the cell and misses nothing; one
	// whose later run executed C, as a run of other inputs may, misses it, which fails the replay.
	replay := func(message string, later ...string) (string, error) {
		git("reset", "-q", "--hard", base)
		capture(true)
		testcheck.WriteTextFile(t, root, creditWork, strings.Replace(creditCode, "return 3", "return 3 + 0", 1))
		git("commit", "-q", "-am", message)
		capture(true, later...)
		var output strings.Builder
		err := runArgs(ctx, []string{"-root", root, "-replay-reach"}, nil, &output)
		return output.String(), err
	}
	if output, err := replay("C, between two runs of A and B"); err != nil || !strings.Contains(output, "so 1 saved") || !strings.Contains(output, "no miss") {
		t.Errorf("the replay of a change to C, which neither run executed, said %q and %v; want one cell saved and no miss", output, err)
	}
	if _, err := replay("C, which the later run executed", "FIXTURE_C=1"); err == nil || !strings.Contains(err.Error(), "1 miss") {
		t.Errorf("the replay of a change to C, which the later run executed, ended %v; want one miss", err)
	}
}

// fakeGo is a go command that logs its arguments and, asked to build, writes a binary that keeps its environment.
const fakeGo = "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$FAKE_GO_LOG\"\nprevious=\"\"\nfor argument in \"$@\"; do\n\tif [ \"$previous\" = \"-o\" ]; then\n" +
	"\t\tprintf '#!/bin/sh\\nenv > \"%s\"\\n' \"$FAKE_RUN_ENV\" > \"$argument\"\n\t\tchmod +x \"$argument\"\n\tfi\n\tprevious=\"$argument\"\ndone\n"

// TestATimedCellRunsTheBuildItAlwaysRan holds a cell's timed run to the binary and environment it ran before covered runs
// were read (SQA-780): its tool is built with exactly the arguments a run's tools are, none that counts what it executes,
// and it runs with no coverage folder named; only a covered run's own tools (gosource.Binaries.Cover) count it.
func TestATimedCellRunsTheBuildItAlwaysRan(t *testing.T) {
	bin, logs := t.TempDir(), t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(bin, "go"), []byte(fakeGo), 0o755))
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("FAKE_GO_LOG", filepath.Join(logs, "go.log"))
	t.Setenv("FAKE_RUN_ENV", filepath.Join(logs, "env"))
	args := []string{"run", "./cmd/recipe", "measure", "-task", "inference", "/models/timed"}
	linked := " -buildvcs=false -ldflags=" + strings.TrimSpace("-s -w "+inferencesurface.Linked()) + " ./cmd/recipe"
	for _, cover := range []string{"", "overgo/..."} {
		tools := &gosource.Binaries{Cover: cover}
		testcheck.NoError(t, runCell(context.WithValue(t.Context(), runToolsKey{}, tools), io.Discard, t.TempDir(), "go", args))
		testcheck.NoError(t, tools.Remove())
		built := strings.Split(strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(logs, "go.log")))(t))), "\n")
		ran := string(testcheck.Must(os.ReadFile(filepath.Join(logs, "env")))(t))
		want := linked
		if cover != "" {
			want = " -cover -coverpkg=" + cover + linked
		}
		if last := built[len(built)-1]; !strings.HasPrefix(last, "build -o ") || !strings.HasSuffix(last, want) || strings.Count(last, " -cover") != strings.Count(want, " -cover") {
			t.Errorf("a run whose tools cover %q built go %s; want go build -o <binary>%s", cover, last, want)
		}
		if strings.Contains(ran, "GOCOVERDIR=") || strings.Contains(ran, processcontrol.CoverFolderEnvironment+"=") {
			t.Errorf("a cell's run was started with a coverage folder named:\n%s", ran)
		}
	}
}
