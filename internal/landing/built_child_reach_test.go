package landing

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/gomodule"
	"overgo/internal/testcheck"
)

// The fixture of TestABuiltChildsExecutedCodeOwesItsTest, a module beside this checkout in one workspace, as
// TestAChildsExecutedCodeOwesItsTest's is: its test builds a command of the module (go build) and serves it until it
// ends it (processcontrol's Terminate), runs another by go run, and runs its own test again as a child that exits where
// it stands, its test unfinished, as a child whose death its test injects does (cuda/device's shared admission). Served,
// Ran and Doomed run only in those children.
const (
	builtModule = "overgo/fixture"
	builtWork   = "internal/work/work.go"
	builtCode   = "package work\n\n// Parent runs in the test's process.\nfunc Parent() int { return 1 }\n\n" +
		"// Served runs in a served command.\nfunc Served() int { return 7 }\n\n// Ran runs in a command go run runs.\nfunc Ran() int { return 6 }\n\n" +
		"// Doomed runs in a child that is killed.\nfunc Doomed() int { return 8 }\n"
	builtServed = "package main\n\nimport (\n\t\"context\"\n\t\"fmt\"\n\t\"os/signal\"\n\t\"syscall\"\n\n\t\"overgo/fixture/internal/work\"\n)\n\n" +
		"func main() {\n\tctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM)\n\tdefer stop()\n\t_ = work.Served()\n" +
		"\tfmt.Println(\"ready\")\n\t<-ctx.Done()\n}\n"
	builtRan   = "package main\n\nimport (\n\t\"os\"\n\n\t\"overgo/fixture/internal/work\"\n)\n\nfunc main() { os.Exit(work.Ran() - 6) }\n"
	builtTests = "//go:build cudatest\n\npackage work\n\nimport (\n\t\"context\"\n\t\"os\"\n\t\"path/filepath\"\n\t\"testing\"\n\n" +
		"\t\"overgo/internal/processcontrol\"\n)\n\n" +
		"func TestBuildsItsChildren(t *testing.T) {\n\tif os.Getenv(\"FIXTURE_CHILD\") == \"doomed\" {\n\t\t_ = Doomed()\n\t\tos.Exit(3)\n\t}\n" +
		"\t_ = Parent()\n\tctx := context.Background()\n\tbinary := filepath.Join(t.TempDir(), \"served\")\n" +
		"\tif out, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: \"go\", Args: []string{\"build\", \"-o\", binary, \"./cmd/served\"}, Dir: \"../..\"}); err != nil {\n\t\tt.Fatalf(\"%v: %s\", err, out)\n\t}\n" +
		"\tready := processcontrol.WatchLine(nil, \"ready\")\n" +
		"\tserved, err := processcontrol.Start(ctx, processcontrol.Command{Path: binary, Stdout: ready})\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\t<-ready.Line()\n" +
		"\tif err := served.Terminate(); err != nil {\n\t\tt.Fatal(err)\n\t}\n\tif _, err := served.Wait(ctx); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif out, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: \"go\", Args: []string{\"run\", \"./cmd/ran\"}, Dir: \"../..\"}); err != nil {\n\t\tt.Fatalf(\"%v: %s\", err, out)\n\t}\n" +
		"\treceipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: os.Args[0], Args: []string{\"-test.run=^TestBuildsItsChildren$\"}, Env: append(os.Environ(), \"FIXTURE_CHILD=doomed\")})\n" +
		"\tif err != nil || receipt.ExitCode != 3 {\n\t\tt.Fatalf(\"the doomed child ended %d: %v; want it to exit 3 where it stood\", receipt.ExitCode, err)\n\t}\n}\n"
)

// TestABuiltChildsExecutedCodeOwesItsTest holds a lane test's reach to what the processes of the module's code it
// started through processcontrol executed (spawners-leave-records): a command it built and served, built covered since
// its run was (processcontrol's coveredBuild) and ended by Terminate, which asks a covered child to end so it writes
// its counters; a command go run ran, run as the covered binary go run's build makes (coveredRun); and its own test
// again, which exits where it stands and so writes its counters, as a killed one cannot (a test binary has none to
// write before it exits: the 9f9fad5cb lanes failed on a child that tried). Each child's code is named, and the test is
// judged by it: a served model journey's server, a go run of a command and a child killed by its test had each held
// their tests to their package reach (fb3217b7a).
func TestABuiltChildsExecutedCodeOwesItsTest(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{"go.mod": "module " + builtModule + "\n\ngo 1.26\n", "go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		builtWork: builtCode, "cmd/served/main.go": builtServed, "cmd/ran/main.go": builtRan, "internal/work/work_cuda_test.go": builtTests})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	lane := CycleLane{Name: "cuda", Command: []string{"test", "-json", "-count=1"}, Tags: cudaTag}
	ran, err := RunLaneTest(t.Context(), LaneTest{Root: root, Module: builtModule, Scratch: t.TempDir(), Lane: lane, Package: "./internal/work", Test: "TestBuildsItsChildren",
		Environment: append(os.Environ(), "GOFLAGS=", "GOWORK="+filepath.Join(root, "go.work"))})
	if err != nil || ran.ReachErr != nil {
		t.Fatalf("the test ended %v, its reach read %v; want it passed and its reach read", err, ran.ReachErr)
	}
	for _, function := range []string{"Parent", "Served", "Ran", "Doomed"} {
		if ran.Reach.Spawns || !slices.Contains(ran.Reach.Functions, builtWork+" "+function) {
			t.Errorf("the test whose children ran Served, Ran and Doomed kept %+v, over %d children; want a reach that names %s", ran.Reach, ran.Reach.Children, function)
		}
	}
	if ran.Reach.Children != 3 {
		t.Errorf("the run named %d children; want the served command, the command go run ran and the doomed child", ran.Reach.Children)
	}
}
