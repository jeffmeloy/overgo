package landing

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// TestOneBuildServesEveryLaneTest holds a lane's tests of one package to one build of its covered test binary, each
// test run from it with a profile of its own (SQA-717: each test had been one go test, which checked and linked the
// binary again, 2.1 to 2.6 s of a browser test that runs in 0.6 s): two tests of a package pass from the one binary,
// built once, and each keeps what it alone executed. The binary is built through the checkout's guard, which the fixture
// carries (scripts/coverguard): every store cover wrote to a counter tests the counter first, read from the sources go
// keeps under -work, so a go release whose cover tool writes its stores another way fails here.
func TestOneBuildServesEveryLaneTest(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"p/p.go": "package p\n\n// A is one.\nfunc A() int { return 1 }\n\n// B is two.\nfunc B() int { return 2 }\n",
		"p/p_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"path/filepath\"\n\t\"testing\"\n)\n\n" +
			"func TestA(t *testing.T) { _ = A(); _, _ = os.ReadFile(filepath.Join(os.Getenv(\"OVERGO_DATA_ROOT\"), \"models\", \"m.bin\")) }\n\n" +
			"func TestB(t *testing.T) { _ = B() }\n\n" +
			"func TestSpawned(t *testing.T) { _ = A(); _, _ = os.ReadFile(filepath.Join(os.Getenv(\"OVERGO_DATA_ROOT\"), \"models\", \"m.bin\")) }\n",
		"scripts/coverguard": string(testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "scripts", "coverguard")))(t)),
	})
	// A data root of the test's own, whose model TestA reads.
	data := t.TempDir()
	model := filepath.Join(data, "models", "m.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(model), 0o700))
	testcheck.NoError(t, os.WriteFile(model, []byte("weights"), 0o600))
	// A lane of tests that read the data, built with the cycle's tags: one built without them reads none (SQA-744).
	lane := CycleLane{Name: "fixture", Command: []string{"test", "-json", "-count=1"}, Tags: CycleTags, Packages: []string{"./p"}}
	// The tests of one run share its scratch, which holds the binary they share.
	scratch := t.TempDir()
	// go keeps what it compiled under -work, in a temporary folder of the test's own, which GOTMPDIR names where a gate
	// set one; with no -trimpath the fixture's folder keys its build, so no earlier run's objects answer for it and
	// cover runs.
	work := t.TempDir()
	run := func(test string) LaneTestRun {
		t.Helper()
		return testcheck.Must(RunLaneTest(t.Context(), LaneTest{Root: repo, Module: "fixture", Scratch: scratch, Lane: lane, Package: "./p", Test: test,
			Environment: append(os.Environ(), "GOFLAGS=-work", "TMPDIR="+work, "GOTMPDIR="+work, "OVERGO_DATA_ROOT="+data), Spawns: test == "TestSpawned", Reads: true}))(t)
	}
	a := run("TestA")
	var built []string
	laneBinaries.Range(func(key, held any) bool {
		if strings.HasPrefix(key.(string), scratch+"\x00"+repo+"\x00") {
			built = append(built, held.(*laneBinary).path)
		}
		return true
	})
	info := testcheck.Must(os.Stat(built[0]))(t)
	b := run("TestB")
	if again := testcheck.Must(os.Stat(built[0]))(t); len(built) != 1 || !again.ModTime().Equal(info.ModTime()) {
		t.Fatalf("the package's binary was built %d times, its file changed between its tests: %t; want one build serving both", len(built), !again.ModTime().Equal(info.ModTime()))
	}
	if !slices.Contains(a.Reach.Functions, "p/p.go A") || slices.Contains(a.Reach.Functions, "p/p.go B") ||
		!slices.Contains(b.Reach.Functions, "p/p.go B") || slices.Contains(b.Reach.Functions, "p/p.go A") {
		t.Fatalf("the tests kept %v and %v; want each what it alone executed", a.Reach.Functions, b.Reach.Functions)
	}
	instrumented := ""
	for _, file := range testcheck.Must(filepath.Glob(filepath.Join(work, "go-build*", "b*", "*.cover.go")))(t) {
		instrumented += string(testcheck.Must(os.ReadFile(file))(t))
	}
	guarded := regexp.MustCompile(`if goCover_\w+\[\d+\] == 0 \{[^{}]*\};`)
	counted, bare := strings.Contains(instrumented, "goCover_"), strings.Contains(guarded.ReplaceAllString(instrumented, ""), "goCover_")
	if !counted || bare {
		t.Fatalf("the covered binary's sources name a counter: %t, and store to one outside a guard: %t; want every store cover wrote testing its counter first", counted, bare)
	}
	// What a test read of the data root is kept with it, each path by its size and time, and a test that read none
	// keeps none (landing-speed/reads-key-real-data); one that starts a process keeps no reads, its processes' being in
	// no log, and its pass is held by the whole data root (SQA-718).
	if len(a.Reads) != 1 || a.Reads[model] == "" || len(b.Reads) != 0 || b.Reads == nil {
		t.Fatalf("the tests kept the data reads %v and %v; want TestA's model alone, and TestB none", a.Reads, b.Reads)
	}
	if spawned := run("TestSpawned"); spawned.Reads != nil {
		t.Fatalf("a test that starts a process kept the data reads %v; want none kept", spawned.Reads)
	}
}

// TestALaneTestsChildSaysOnlyWhatItSays holds a lane test that starts its own binary again through another package's
// function, which the reading of what a test spawns does not follow, as a command its TestMain runs and ends with a
// status, to its child's output alone:
// the covered binary, run with no GOCOVERDIR, had told its child's standard error that it wrote no coverage, which a test
// reading that output took for the child's own line (TestTrainingCommandRunsAWorkbenchRewardRun failed the Linux
// baseline's lanes, 2026-12-09). Each lane test run has a coverage folder of its own.
func TestALaneTestsChildSaysOnlyWhatItSays(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"p/p.go": "package p\n\n// A is one.\nfunc A() int { return 1 }\n",
		"q/q.go": "package q\n\nimport (\n\t\"bytes\"\n\t\"os\"\n\t\"os/exec\"\n)\n\n" +
			"// Again runs the binary that runs it as a child and returns what the child said on its standard error.\n" +
			"func Again() string {\n\tchild := exec.Command(os.Args[0])\n\tchild.Env = append(os.Environ(), \"FIXTURE_CHILD=1\")\n\tvar said bytes.Buffer\n\tchild.Stderr = &said\n\t_ = child.Run()\n\treturn said.String()\n}\n",
		"p/p_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"testing\"\n\n\t\"fixture/q\"\n)\n\n" +
			"func TestMain(m *testing.M) {\n\tif os.Getenv(\"FIXTURE_CHILD\") == \"1\" {\n\t\t_ = A()\n\t\tos.Exit(3)\n\t}\n\tos.Exit(m.Run())\n}\n\n" +
			"func TestSpawnsItself(t *testing.T) {\n\tif said := q.Again(); said != \"\" {\n\t\tt.Fatalf(\"the child said %q; want nothing on its standard error\", said)\n\t}\n}\n",
	})
	// A lane of tests that read the data, built with the cycle's tags: one built without them reads none (SQA-744).
	lane := CycleLane{Name: "fixture", Command: []string{"test", "-json", "-count=1"}, Tags: CycleTags, Packages: []string{"./p"}}
	ran := testcheck.Must(RunLaneTest(t.Context(), LaneTest{Root: repo, Module: "fixture", Scratch: t.TempDir(), Lane: lane, Package: "./p", Test: "TestSpawnsItself",
		Environment: append(os.Environ(), "GOFLAGS=")}))(t)
	if failures := testevidence.Failures(ran.Report); failures != "" {
		t.Fatalf("the lane test failed: %s", failures)
	}
}
