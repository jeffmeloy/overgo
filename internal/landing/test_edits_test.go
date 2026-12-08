package landing

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestATestFileEditReachesOnlyWhatItChanged verifies that a test file's edit is read by its declarations, as a
// production file's is (SQA-666: a one-line comment in cmd/evaluate/soak_test.go ran its 23 GPU tests, and an untagged
// test's edit in cmd/validate ran its 28 model tests). Over passes kept at a base, two judged by what they executed and
// one that starts a process, judged by its lane's package reach:
//   - comments and layout, of a test file or of the code it tests, keep every test current, and reach no lane
//   - a change to one test's own function makes that test alone owed, whether it is judged by what it executed or by
//     package reach, and still reaches its lane
//   - a change to a helper, an import or a package-level declaration of the test files makes every test owed
//   - a test function another test names, and TestMain, reach every test when they change
func TestATestFileEditReachesOnlyWhatItChanged(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	const testFile = "internal/work/work_cuda_test.go"
	tests := func(one, spawns, helper, header string) string {
		return "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n" + header + "\n" +
			"func value() int { return " + helper + " }\n\n" +
			"func TestOne(t *testing.T) {\n\tif value() != " + one + " {\n\t\tt.Fatal(\"one\")\n\t}\n}\n\n" +
			"func TestTwo(t *testing.T) {\n\tif value() != Do() {\n\t\tt.Fatal(\"two\")\n\t}\n}\n\n" +
			"func TestSpawns(t *testing.T) {\n\tif Do() != " + spawns + " {\n\t\tt.Fatal(\"spawns\")\n\t}\n}\n"
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\n// Do works.\nfunc Do() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, testFile, tests("1", "1", "Do()", ""))
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	key := func(test string) string { return plan.PassedTest("fixture/internal/work", test) }
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: plan.CurrentDataDigest(), Ended: time.Now()},
		key("TestOne"), key("TestTwo"), key("TestSpawns")))
	for _, test := range []string{"TestOne", "TestTwo"} {
		testcheck.NoError(t, plan.RecordTestReach(root, key(test), plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Functions: []string{"internal/work/work.go Do"}}))
	}
	testcheck.NoError(t, plan.RecordTestReach(root, key("TestSpawns"), plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Spawns: true, Functions: []string{"internal/work/work.go Do"}}))
	owed := func(edit string) []string {
		t.Helper()
		testcheck.WriteTextFile(t, root, testFile, edit)
		current := CurrentTests(t.Context(), root, root, plan.ReadTestResults(root))
		var stale []string
		for _, test := range []string{"TestOne", "TestSpawns", "TestTwo"} {
			if !current("cuda", "./internal/work", key(test)) {
				stale = append(stale, test)
			}
		}
		return stale
	}
	reaching := func() []string {
		t.Helper()
		return (&landing{Options: Options{Repo: root}, paths: []string{testFile}}).reachingPaths(t.Context())
	}
	all := []string{"TestOne", "TestSpawns", "TestTwo"}

	laidOut := strings.Replace(tests("1", "1", "Do()", ""), "func TestOne(t *testing.T) {\n", "// TestOne checks one.\nfunc TestOne(t *testing.T) {\n\t// the value is one\n", 1)
	if stale := owed(laidOut); len(stale) != 0 {
		t.Errorf("comments and layout made %v owed, want none", stale)
	}
	if got := reaching(); len(got) != 0 {
		t.Errorf("a test file's comments reached the lanes by %v, want no path", got)
	}
	testcheck.WriteTextFile(t, root, testFile, tests("1", "1", "Do()", ""))
	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\n// Do works, and returns one.\nfunc Do() int {\n\treturn 1\n}\n")
	if stale := owed(tests("1", "1", "Do()", "")); len(stale) != 0 {
		t.Errorf("comments and layout of the code under test made %v owed, want none", stale)
	}
	if got := (&landing{Options: Options{Repo: root}, paths: []string{"internal/work/work.go"}}).reachingPaths(t.Context()); len(got) != 0 {
		t.Errorf("the code's comments reached the lanes by %v, want no path", got)
	}
	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\n// Do works.\nfunc Do() int { return 1 }\n")
	if stale := owed(tests("2", "1", "Do()", "")); !slices.Equal(stale, []string{"TestOne"}) {
		t.Errorf("a change to TestOne's own function made %v owed, want TestOne alone", stale)
	}
	if got := reaching(); !slices.Equal(got, []string{testFile}) {
		t.Errorf("a change to a test's own function reached the lanes by %v, want its file", got)
	}
	if stale := owed(tests("1", "2", "Do()", "")); !slices.Equal(stale, []string{"TestSpawns"}) {
		t.Errorf("a change to the spawning test's own function made %v owed, want it alone", stale)
	}
	if stale := owed(tests("1", "1", "Do() + 0", "")); !slices.Equal(stale, all) {
		t.Errorf("a change to the helper made %v owed, want every test", stale)
	}
	if stale := owed(tests("1", "1", "Do()", "\nvar seed = 3\n")); !slices.Equal(stale, all) {
		t.Errorf("a package-level declaration made %v owed, want every test", stale)
	}

	read := func(before, after string) ([]string, bool) {
		t.Helper()
		testcheck.WriteTextFile(t, root, testFile, after)
		got, whole, err := changedTests(treeAt{ctx: t.Context(), root: root}, testFile, []byte(before), []byte(after))
		testcheck.NoError(t, err)
		return got, whole
	}
	const called = "package work\n\nimport \"testing\"\n\nfunc TestCalled(t *testing.T) { _ = %s }\n\nfunc TestCaller(t *testing.T) { TestCalled(t) }\n\nfunc TestMain(m *testing.M) { %s }\n\nfunc (w worker) Test() {}\n\ntype worker struct{}\n"
	use := func(value, main string) string {
		return strings.Replace(strings.Replace(called, "%s", value, 1), "%s", main, 1)
	}
	if _, whole := read(use("1", "m.Run()"), use("2", "m.Run()")); !whole {
		t.Error("a change to a test function another test calls reached only it, want every test")
	}
	if _, whole := read(use("1", "m.Run()"), use("1", "_ = m.Run()")); !whole {
		t.Error("a change to TestMain reached no test, want every test")
	}
	for name, want := range map[string]bool{"Test": true, "TestA": true, "Test_a": true, "Testing": false, "TestMain": false, "Example": true,
		"ExampleWork_two": true, "Examples": false, "BenchmarkDo": true, "FuzzDo": true, "helper": false, "worker.Test": false} {
		if testFunction(name) != want {
			t.Errorf("testFunction(%q) = %v, want %v", name, !want, want)
		}
	}
}

// TestATestRunByNameElsewhereReachesItsCaller holds a test function another test runs by its name in a string to every
// test of its package (SQA-671): a parent that starts its own binary with "-test.run=^TestChildStage$" names the stage
// there, so an edit to the stage makes the parent owed, where the identifiers alone had left the parent current and
// owed only the stage, which skips when run alone.
func TestATestRunByNameElsewhereReachesItsCaller(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	const file = "internal/work/stage_test.go"
	stage := func(body string) string {
		return "//go:build cudatest\n\npackage work\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\n" +
			"func TestParent(t *testing.T) {\n\t_ = exec.Command(os.Args[0], \"-test.run=^TestChildStage$\").Run()\n}\n\n" +
			"func TestChildStage(t *testing.T) {\n\t" + body + "\n}\n"
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, file, stage("t.Log(1)"))
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	testcheck.WriteTextFile(t, root, file, stage("t.Log(2)"))
	if _, whole, err := changedTests(treeAt{ctx: t.Context(), root: root}, file, []byte(stage("t.Log(1)")), []byte(stage("t.Log(2)"))); err != nil || !whole {
		t.Fatalf("an edit to a stage its parent runs by name reads as whole %t (%v); want every test of the package", whole, err)
	}
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	key := plan.PassedTest("fixture/internal/work", "TestParent")
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: plan.CurrentDataDigest(), Ended: time.Now()}, key))
	testcheck.NoError(t, plan.RecordTestReach(root, key, plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Spawns: true}))
	if CurrentTests(t.Context(), root, root, plan.ReadTestResults(root))("cuda", "./internal/work", key) {
		t.Error("the parent of an edited stage is current; want it owed")
	}
}

// declarationFixture is a module at a temporary root whose cuda test TestWork passed at the commit it returns, its
// record saying it executed internal/work's Do, which reads the constant consts.Limit without calling consts' code;
// owed says, after the caller changes the tree, whether TestWork is owed by the one rule.
func declarationFixture(t *testing.T) (root, base string, owed func() bool) {
	t.Helper()
	root = t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/consts/consts.go", "package consts\n\n// Limit bounds.\nconst Limit = 1\n\n// Unused is called by nothing.\nfunc Unused() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\nimport \"fixture/internal/consts\"\n\n// Do works.\nfunc Do() int { return consts.Limit }\n")
	testcheck.WriteTextFile(t, root, "internal/work/work_cuda_test.go", "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n\nfunc TestWork(t *testing.T) { _ = Do() }\n")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base = git("rev-parse", "HEAD")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	key := plan.PassedTest("fixture/internal/work", "TestWork")
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: plan.CurrentDataDigest(), Ended: time.Now()}, key))
	testcheck.NoError(t, plan.RecordTestReach(root, key, plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Functions: []string{"internal/work/work.go Do"}}))
	return root, base, func() bool {
		return !CurrentTests(t.Context(), root, root, plan.ReadTestResults(root))("cuda", "./internal/work", key)
	}
}

// TestAPackageLevelChangeReachesItsImporters holds a pass to the package-level changes of what its test imports
// (SQA-667): TestWork executed only work.Do, which reads consts.Limit, so a changed constant of consts makes it owed,
// though it executed no function of consts, while a changed body of consts.Unused, which no pass executed, keeps it
// current. A package-level change had reached only the packages a pass executed a function of.
func TestAPackageLevelChangeReachesItsImporters(t *testing.T) {
	t.Parallel()
	root, _, owed := declarationFixture(t)
	testcheck.WriteTextFile(t, root, "internal/consts/consts.go", "package consts\n\n// Limit bounds.\nconst Limit = 1\n\n// Unused is called by nothing.\nfunc Unused() int { return 2 }\n")
	if owed() {
		t.Error("a changed body of a function no pass executed made TestWork owed; want it current")
	}
	testcheck.WriteTextFile(t, root, "internal/consts/consts.go", "package consts\n\n// Limit bounds.\nconst Limit = 2\n\n// Unused is called by nothing.\nfunc Unused() int { return 1 }\n")
	if !owed() {
		t.Error("a changed constant of a package TestWork's test imports kept it current; want it owed")
	}
}

// TestAnAddedOrDeletedFileIsReadByItsDeclarations holds an added or deleted Go file to the declaration diff a changed one
// takes, against an empty file (SQA-666): an added file of a comment and a package clause keeps TestWork current and
// reaches no lane, an added test file whose import is package-level makes it owed, and deleting the file whose function
// the pass executed makes it owed. An added or deleted file had reached every test of its package.
func TestAnAddedOrDeletedFileIsReadByItsDeclarations(t *testing.T) {
	t.Parallel()
	root, _, owed := declarationFixture(t)
	const notes = "internal/work/notes.go"
	testcheck.WriteTextFile(t, root, notes, "// Package work's notes say nothing.\npackage work\n")
	fixtureGit(t, root)("add", "-N", notes)
	if owed() {
		t.Error("an added file of a comment and a package clause made TestWork owed; want it current")
	}
	if got := (&landing{Options: Options{Repo: root}, paths: []string{notes}}).reachingPaths(t.Context()); len(got) != 0 {
		t.Errorf("an added file of a comment reached the lanes by %v; want no path", got)
	}
	const more = "internal/work/more_cuda_test.go"
	testcheck.WriteTextFile(t, root, more, "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n\nfunc TestMore(t *testing.T) {}\n")
	fixtureGit(t, root)("add", "-N", more)
	if !owed() {
		t.Error("an added test file with an import kept TestWork current; want it owed")
	}
	testcheck.NoError(t, os.Remove(filepath.Join(root, more)))
	fixtureGit(t, root)("rm", "-q", "--cached", more)
	testcheck.NoError(t, os.Remove(filepath.Join(root, "internal/work/work.go")))
	if !owed() {
		t.Error("deleting the file whose function TestWork executed kept it current; want it owed")
	}
}
