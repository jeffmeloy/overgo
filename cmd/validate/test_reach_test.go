package main

import (
	"bytes"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

// TestAnImportedButUnrunChangeKeepsAPass verifies that a run of the lanes keeps, with each test's pass, what it executed,
// and that a pass is judged by it (retries-keep-passes; owner, 2026-12-06: a touch is no reason to rerun): a change to
// a function of an imported package that the test never ran keeps the pass, where package reach had rerun it, and so
// does a change to the comments and layout of one it ran; a change to a function it ran reruns it; and a test that
// starts a process, whose code its coverage cannot see, is recorded as one (internal/landing judges it by package reach).
// A test its guard declares inapplicable is judged so too, its skip no pass: it keeps its guard and skips no more
// across changes to what it never ran, and is owed by a change to its guard or to what it read (SQA-817: such a skip had
// kept the machine alone, and its lane's package reach reran it for any change to what its package imports).
func TestAnImportedButUnrunChangeKeepsAPass(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	write := func(path, text string) {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(root, path)), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, path), []byte(text), 0o644))
	}
	commit := func(message string) string {
		for _, arguments := range [][]string{{"add", "-A"}, {"commit", "-q", "-m", message}} {
			command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
			command.Dir = root
			if output, err := command.CombinedOutput(); err != nil {
				t.Fatalf("git %v: %v: %s", arguments, err, output)
			}
		}
		head := testcheck.Must(exec.Command("git", "-C", root, "rev-parse", "HEAD").Output())(t)
		return strings.TrimSpace(string(head))
	}
	lib := func(used, unused string) string {
		return "package lib\n\nfunc Used() int { return " + used + " }\n\nfunc Unused() int { return " + unused + " }\n"
	}
	write("go.mod", "module overgo\n\ngo 1.26\n")
	write("lib/lib.go", lib("1", "2"))
	write("app/app_test.go", "package app\n\nimport (\n\t\"testing\"\n\n\t\"overgo/lib\"\n)\n\nfunc TestApp(t *testing.T) {\n\tif lib.Used() != 1 {\n\t\tt.Fatal(lib.Used())\n\t}\n}\n")
	write("spawner/spawner_test.go", "package spawner\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n\n\t\"overgo/lib\"\n)\n\nfunc TestSpawns(t *testing.T) {\n\t_ = lib.Used()\n\t_ = exec.Command(os.Args[0], \"-test.run=^$\").Run()\n}\n")
	guard := func(lacks string) string {
		return "package lib\n\nimport \"testing\"\n\n// Require declares a test inapplicable here.\nfunc Require(t testing.TB) {\n" +
			fmt.Sprintf("\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": "+lacks)
	}
	write("lib/guard.go", guard("a card this host lacks"))
	write("guarded/guarded_test.go", "package guarded\n\nimport (\n\t\"testing\"\n\n\t\"overgo/lib\"\n)\n\nfunc TestGuarded(t *testing.T) {\n\tlib.Require(t)\n\t_ = lib.Used()\n}\n")
	ran := commit("the fixture's code")

	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	lanes := Plan{Suites: []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./app", "./spawner", "./guarded"}}}, LanesKept: trunk}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	reaches := testcheck.Must(plan.ReadTestReach(trunk))(t)
	app, spawner := testKey("./app", "TestApp"), testKey("./spawner", "TestSpawns")
	if reach := reaches[app]; reach.Commit != ran || reach.Spawns || !slices.Contains(slices.Collect(reach.Functions()), "lib/lib.go Used") || slices.Contains(slices.Collect(reach.Functions()), "lib/lib.go Unused") {
		t.Fatalf("the reach kept for %s is %+v; want lib.Used alone, at %.12s, no process started\n%s", app, reach, ran, out.String())
	}
	if !reaches[spawner].Spawns {
		t.Fatalf("the reach kept for %s is %+v; want it to say the test starts a process", spawner, reaches[spawner])
	}
	guarded := testKey("./guarded", "TestGuarded")
	if reach := reaches[guarded]; reach.Commit != ran || !slices.Equal(slices.Collect(reach.Functions()), []string{"lib/guard.go Require"}) {
		t.Fatalf("the reach kept for %s is %+v; want its guard alone, at %.12s", guarded, reach, ran)
	}
	if result := testcheck.Must(plan.ReadTestResults(trunk))(t)[guarded]; !result.Inapplicable || result.Passed() {
		t.Fatalf("the result kept for %s is %+v; want inapplicable and no pass", guarded, result)
	}

	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	results := map[string]plan.TestResult{app: {Commit: ran, DataDigest: digest}, spawner: {Commit: ran, DataDigest: digest},
		guarded: {Commit: ran, DataDigest: digest, Lane: "models", Inapplicable: true}}
	current := func() func(lane, pkg, key string) bool {
		return testcheck.Must(landing.CurrentTestsAt(t.Context(), root, "", trunk, results))(t)
	}
	write("lib/lib.go", lib("1", "3"))
	commit("a function no test ran")
	if !current()("models", "./app", app) {
		t.Fatal("after a change to a function no test ran, the test's pass is not current; want it kept")
	}
	if !current()("models", "./guarded", guarded) {
		t.Fatal("after a change to a function no test ran, the guarded skip is owed; want it kept, the card's turn not spent to skip again")
	}
	write("lib/lib.go", "package lib\n\n// Used is what the test runs, now said.\nfunc Used() int {\n\treturn 1\n}\n\nfunc Unused() int { return 3 }\n")
	commit("a comment and the layout of the function the test ran")
	if !current()("models", "./app", app) {
		t.Fatal("after a change to the comment and layout of the function the test ran, its pass is not current; want it kept")
	}
	write("lib/lib.go", lib("4", "3"))
	commit("a function the test ran")
	if current()("models", "./app", app) {
		t.Fatal("after a change to the function the test ran, its pass is current; want it run again")
	}
	if !current()("models", "./guarded", guarded) {
		t.Fatal("after a change to a function only a pass ran, the guarded skip, which never reached it, is owed; want it kept")
	}
	read := filepath.Join(t.TempDir(), "model.bin")
	testcheck.NoError(t, os.WriteFile(read, []byte("weights"), 0o644))
	reading := maps.Clone(results)
	reading[guarded] = plan.TestResult{Commit: ran, Lane: "models", Inapplicable: true, Reads: map[string]string{read: plan.DataReadDigest(read)}}
	testcheck.NoError(t, os.WriteFile(read, []byte("other weights"), 0o644))
	if testcheck.Must(landing.CurrentTestsAt(t.Context(), root, "", trunk, reading))(t)("models", "./guarded", guarded) {
		t.Fatal("after a change to what the guarded skip read, it is current; want it run again")
	}
	write("lib/guard.go", guard("a card and a driver this host lacks"))
	commit("the guard the skip ran")
	if current()("models", "./guarded", guarded) {
		t.Fatal("after a change to its guard, the guarded skip is current; want it run again")
	}
}

// TestADeferredPassStaysCurrentAcrossCommits holds the lanes landings put off to the one rule (SQA-668): a cuda test
// whose pass at one commit executed lib.Used stays current after a later commit changes only lib.Unused, as a finished
// package's passes stay when a new landing moves the due record forward, and it is owed once a commit changes lib.Used;
// a pass whose run yielded is owed throughout. The put-off lanes had counted a pass only at HEAD itself.
func TestADeferredPassStaysCurrentAcrossCommits(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	commit := func(text string) string {
		testcheck.WriteTextFile(t, root, "lib/lib.go", text)
		return commitFixture(t, root, "lib")
	}
	lib := func(used, unused string) string {
		return "package lib\n\nfunc Used() int { return " + used + " }\n\nfunc Unused() int { return " + unused + " }\n"
	}
	ran := commit(lib("1", "2"))
	kept, digest := t.TempDir(), testcheck.Must(plan.CurrentDataDigest())(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	passed, yielded := testKey("./app", "TestApp"), testKey("./app", "TestYielded")
	results := map[string]plan.TestResult{passed: {Commit: ran, DataDigest: digest}, yielded: {Commit: ran, DataDigest: digest, Yielded: true}}
	for _, key := range []string{passed, yielded} {
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: plan.ExecutedReach{Commit: ran, Machine: plan.MachineIdentity(), Functions: []string{"lib/lib.go Used"}}}))
	}
	current := func() func(pkg, test string) bool {
		rule := testcheck.Must(landing.CurrentTestsAt(t.Context(), root, "", trunk, results))(t)
		return func(pkg, test string) bool { return rule("cuda", pkg, testKey(pkg, test)) }
	}
	commit(lib("1", "3"))
	if now := current(); !now("./app", "TestApp") || now("./app", "TestYielded") {
		t.Fatal("after a commit that changed only a function the pass did not run, the pass is owed or the yielded run is current; want the pass kept and the yield owed")
	}
	commit(lib("4", "3"))
	if current()("./app", "TestApp") {
		t.Fatal("after a commit that changed the function the pass ran, the pass is current; want it owed")
	}
}

// TestLanesPassedAtReadsTheOneRule holds -lanes-passed-at to the rule a run reads (SQA-672): at a commit after the one a
// lane's tests last ran at, a test whose pass executed only what the later commit left alone passes there, as a run
// leaves it out as current, and a test its own lane kept as declared inapplicable is accepted, current until what it
// reads changes, so the lane answers passed; once a later commit changes what the pass executed, the lane does not. Judged without
// what each pass executed, 89 of 141 models tests a run had left out as current read as not current, and an
// inapplicable outcome was never kept, so no Linux run could answer passed.
func TestLanesPassedAtReadsTheOneRule(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	lib := func(used, unused string) string {
		return "package lib\n\nfunc Used() int { return " + used + " }\n\nfunc Unused() int { return " + unused + " }\n"
	}
	commit := func(text string) string {
		testcheck.WriteTextFile(t, root, "internal/lib/lib.go", text)
		return commitFixture(t, root, "lib")
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/app/app_model_test.go", "//go:build modeltest\n\npackage app\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/lib\"\n)\n\n"+
		"func TestApp(t *testing.T) { _ = lib.Used() }\n\nfunc TestElsewhere(t *testing.T) { _ = lib.Used() }\n")
	ran := commit(lib("1", "2"))
	digest, passed, skips := testcheck.Must(plan.CurrentDataDigest())(t), testKey("./internal/app", "TestApp"), testKey("./internal/app", "TestElsewhere")
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{passed: plan.TestResult{Commit: ran, DataDigest: digest}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{skips: plan.TestResult{Commit: ran, Lane: "models-host", DataDigest: digest, Inapplicable: true}}))
	for _, key := range []string{passed, skips} {
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: plan.ExecutedReach{Commit: ran, Machine: plan.MachineIdentity(), Functions: []string{"internal/lib/lib.go Used"}}}))
	}
	answer := func(at string) error {
		var said bytes.Buffer
		return answerLanesPassedAt(t.Context(), &said, root, at)
	}
	commit(lib("1", "3"))
	if err := answer("HEAD"); err != nil {
		t.Fatalf("after a commit that changed only a function no pass ran, -lanes-passed-at answers %v; want passed", err)
	}
	// The lanes' tests are those of the commit asked about: a test added later is no test the earlier commit needed.
	testcheck.WriteTextFile(t, root, "internal/app/later_model_test.go", "//go:build modeltest\n\npackage app\n\nimport \"testing\"\n\nfunc TestLater(t *testing.T) {}\n")
	commitFixture(t, root, "a later test")
	if err := answer("HEAD"); err == nil {
		t.Fatal("with a test that never ran, -lanes-passed-at answers passed; want not")
	}
	if err := answer("HEAD~1"); err != nil {
		t.Fatalf("asked about the commit before the later test, -lanes-passed-at answers %v; want passed, that commit holding no such test", err)
	}
	commit(lib("4", "3"))
	if err := answer("HEAD"); err == nil {
		t.Fatal("after a commit that changed the function the pass ran, -lanes-passed-at answers passed; want not")
	}
}

// TestASpawningTestRunsWithoutCoverage holds a lane test's run to coverage only where its profile is read (SQA-677): a
// test that starts a process runs without -coverpkg, its profile being one its process's code is not in, and keeps a
// reach that says it spawns, which its package reach judges; a test that starts none writes a profile; and a test whose
// last kept reach started a process runs without coverage too. Every lane test had run instrumented, the spawning ones'
// profiles thrown away, and the counters slowed parallel code tenfold. A profile the test binary never wrote, as a run
// cut short leaves the file made for it, is no record of what ran (SQA-678: it had read as a test
// that executed nothing, which no change reaches).
func TestASpawningTestRunsWithoutCoverage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "app/app_test.go", "package app\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\n"+
		"func TestSpawns(t *testing.T) { _ = exec.Command(os.Args[0], \"-test.run=^$\").Run() }\n\nfunc TestPlain(t *testing.T) {}\n")
	covered := func(run plan.CoveredRun) bool {
		return slices.ContainsFunc(run.Arguments, func(argument string) bool { return strings.HasPrefix(argument, "-coverprofile=") })
	}
	run := func(test string, spawned bool) plan.CoveredRun {
		made := plan.NewCoveredRun(root, "overgo", t.TempDir(), []string{"test", "-count=1", "-run", "^" + test + "$", "./app"}, "./app", test, spawned)
		t.Cleanup(made.Close)
		return made
	}
	spawner := run("TestSpawns", false)
	if covered(spawner) {
		t.Fatalf("the spawning test runs %q; want no coverage", spawner.Arguments)
	}
	if reach := testcheck.Must(spawner.Reach())(t); !reach.Spawns || len(reach.Functions) != 0 {
		t.Fatalf("the spawning test keeps %+v; want a reach that says it spawns and names no function", reach)
	}
	plain := run("TestPlain", false)
	if !covered(plain) {
		t.Fatalf("the plain test runs %q; want its coverage written", plain.Arguments)
	}
	if reach, err := plain.Reach(); err == nil {
		t.Fatalf("a run whose profile was never written keeps %+v; want no reach", reach)
	}
	if spawnedBefore := run("TestPlain", true); covered(spawnedBefore) {
		t.Fatalf("a test whose last reach started a process runs %q; want no coverage", spawnedBefore.Arguments)
	}
}
