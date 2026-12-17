package landing

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gomodule"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestAChildsExecutedCodeOwesItsTest, a module beside this checkout in one workspace, so its code starts
// processes through this checkout's processcontrol: package work's Parent runs in the test's own process, Exited in a
// child of its binary that its TestMain runs and ends by os.Exit, Staged in a child that runs a test of the binary by
// name, Deeper in that child's own child, and Untouched in none; package again starts the children, where the reading
// of what a test spawns does not follow (plan.TestSpawns), each command child with an environment of its own.
const (
	childModule = "overgo/fixture"
	childWork   = "internal/work/work.go"
	childAgain  = "internal/again/again.go"
	childCode   = "package work\n\n// Parent runs in the test's process.\nfunc Parent() int { return 1 }\n\n" +
		"// Exited runs in a child that exits.\nfunc Exited() int { return 2 }\n\n// Staged runs in a child run as a test.\nfunc Staged() int { return 3 }\n\n" +
		"// Deeper runs in a child's child.\nfunc Deeper() int { return 5 }\n\n// Untouched runs nowhere.\nfunc Untouched() int { return 4 }\n"
	childTests = "//go:build cudatest\n\npackage work\n\nimport (\n\t\"os\"\n\t\"syscall\"\n\t\"testing\"\n\n\t\"overgo/fixture/internal/again\"\n)\n\n" +
		"func TestMain(m *testing.M) {\n\tswitch os.Getenv(\"FIXTURE_CHILD\") {\n\tcase \"exit\":\n\t\tos.Exit(Exited() - 2)\n\tcase \"deeper\":\n\t\tos.Exit(Deeper() - 5)\n" +
		"\tcase \"killed\":\n\t\t_ = Exited()\n\t\t_ = syscall.Kill(os.Getpid(), syscall.SIGKILL)\n\t}\n\tos.Exit(m.Run())\n}\n\n" +
		"func TestStartsItself(t *testing.T) {\n\t_ = Parent()\n\tif err := again.Exiting(\"exit\"); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err := again.Testing(\"^TestStage$\"); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n\n" +
		"func TestStage(t *testing.T) {\n\tif os.Getenv(\"FIXTURE_STAGE\") == \"1\" {\n\t\t_ = Staged()\n\t\tif err := again.Exiting(\"deeper\"); err != nil {\n\t\t\tt.Fatal(err)\n\t\t}\n\t}\n}\n\n" +
		"func TestChildKilled(t *testing.T) {\n\t_ = Parent()\n\t_ = again.Exiting(\"killed\")\n}\n"
	childStarter = "package again\n\nimport (\n\t\"context\"\n\t\"fmt\"\n\t\"os\"\n\n\t\"overgo/internal/processcontrol\"\n)\n\n" +
		"// Exiting runs the binary that runs it again, in an environment of its own that names mode alone.\n" +
		"func Exiting(mode string) error {\n\treturn run(processcontrol.Command{Path: os.Args[0], Env: []string{\"FIXTURE_CHILD=\" + mode}})\n}\n\n" +
		"// Testing runs the binary that runs it again, as the test its pattern names.\n" +
		"func Testing(pattern string) error {\n\treturn run(processcontrol.Command{Path: os.Args[0], Args: []string{\"-test.run=\" + pattern}, Env: append(os.Environ(), \"FIXTURE_STAGE=1\")})\n}\n\n" +
		"func run(command processcontrol.Command) error {\n\treceipt, err := processcontrol.Run(context.Background(), command)\n" +
		"\tif err == nil && receipt.ExitCode != 0 {\n\t\terr = fmt.Errorf(\"the child ended %d\", receipt.ExitCode)\n\t}\n\treturn err\n}\n"
)

// TestAChildsExecutedCodeOwesItsTest holds a lane test's reach to what the processes of the module's code it started
// through processcontrol executed with what it executed itself (SQA-785), each child, named by its parent in the run's
// coverage folder, having written its coverage there: one its TestMain runs and ends by os.Exit, started with an
// environment of its own, one run as a test of the binary by name, and that child's own child, all started through
// another package, which the reading of what a test spawns does not follow. A change to code only a child executed owes
// the test, a change to code none of its processes executed does not, and a test whose child was killed before it wrote
// its coverage is held to its package reach, which every change to its package owes: the children's code had been in no
// profile, and every test that started one had been held to its package reach.
func TestAChildsExecutedCodeOwesItsTest(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{"go.mod": "module " + childModule + "\n\ngo 1.26\n", "go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		childWork: childCode, childAgain: childStarter, "internal/work/work_cuda_test.go": childTests})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	key := func(test string) string { return plan.PassedTest(childModule+"/internal/work", test) }
	lane := CycleLane{Name: "cuda", Command: []string{"test", "-json", "-count=1"}, Tags: cudaTag}
	scratch := t.TempDir()
	reaches := map[string]plan.ExecutedReach{}
	for _, test := range []string{"TestStartsItself", "TestChildKilled"} {
		ran, err := RunLaneTest(t.Context(), LaneTest{Root: root, Module: childModule, Scratch: scratch, Lane: lane, Package: "./internal/work", Test: test,
			Environment: append(os.Environ(), "GOFLAGS=", "GOWORK="+filepath.Join(root, "go.work"))})
		if err != nil || ran.ReachErr != nil {
			t.Fatalf("%s ended %v, its reach read %v; want it passed and its reach read", test, err, ran.ReachErr)
		}
		ran.Reach.Commit = base
		reaches[key(test)] = ran.Reach
	}
	started := reaches[key("TestStartsItself")]
	for _, function := range []string{"Parent", "Exited", "Staged", "Deeper"} {
		if started.Spawns || !slices.Contains(started.Functions, childWork+" "+function) {
			t.Errorf("the test whose children ran Exited, Staged and Deeper kept %+v; want a reach that names %s", started, function)
		}
	}
	if slices.Contains(started.Functions, childWork+" Untouched") {
		t.Errorf("the test executed %v; want no Untouched", started.Functions)
	}
	if killed := reaches[key("TestChildKilled")]; !killed.Spawns || len(killed.Functions) != 0 {
		t.Errorf("the test whose child was killed kept %+v; want a reach that says it spawns and names no function", killed)
	}
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), reaches))
	results := map[string]plan.TestResult{}
	for test := range reaches {
		results[test] = plan.TestResult{Commit: base, Lane: "cuda", DataDigest: testcheck.Must(plan.CurrentDataDigest())(t), Ended: time.Now()}
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), results))
	for _, row := range []struct {
		name, from, to string
		owed           []string
	}{
		{"code a child that exited executed", "return 2", "return 2 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code a child run as a test executed", "return 3", "return 3 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code a child's child executed", "return 5", "return 5 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code no process executed", "return 4", "return 4 + 0", []string{"TestChildKilled"}},
	} {
		testcheck.WriteTextFile(t, root, childWork, strings.Replace(childCode, row.from, row.to, 1))
		current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
		var owed []string
		for _, test := range []string{"TestChildKilled", "TestStartsItself"} {
			if !current("cuda", "./internal/work", key(test)) {
				owed = append(owed, test)
			}
		}
		if !slices.Equal(owed, row.owed) {
			t.Errorf("a change to %s owes %v; want %v", row.name, owed, row.owed)
		}
	}
}
