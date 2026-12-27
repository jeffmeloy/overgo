package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestASpawnMarkReadUnderAnEarlierRuleIsReadAgain holds the re-test to reading what each lane test executes wherever its
// run can: a test whose kept reach says it spawns, read under the rule before a covered run read its own binary's
// children (33483b0e8), runs with coverage at its next run though its package is unchanged, so what it executes is read
// and its pass is judged by it, while a mark read under the rule now, a child whose coverage the run could not read,
// stands until what decides it changes (plan.StillSpawns). Read so, the mark had kept eight tests of internal/audioparity
// and cmd/longform running without coverage and judged by their lanes' package reach at every rerun since d3ec7846e. A
// pass the re-test keeps that let a mark stand keeps the probe that read it (SQA-814): an edit to code the probe ran,
// outside the test's package, reads the mark again, where the pass's own commit had been kept as the probe's and the
// mark stood while the package was unchanged.
func TestASpawnMarkReadUnderAnEarlierRuleIsReadAgain(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	git := func(args ...string) string {
		return runTestGit(t, root, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, ".gitignore", processlock.StateDirectory+"/\n")
	testcheck.WriteTextFile(t, root, "internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestMarkedBefore(t *testing.T) {}\n\nfunc TestMarkedNow(t *testing.T) {}\n\nfunc TestStarts(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "internal/starter/starter.go", "package starter\n\n// Start starts the child.\nfunc Start() {}\n")
	testcheck.WriteTextFile(t, root, "docs/notes.md", "notes\n")
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	head := git("rev-parse", "HEAD")
	const pkg = "./internal/p"
	before, now := testKey(pkg, "TestMarkedBefore"), testKey(pkg, "TestMarkedNow")
	// The record as the rule before 33483b0e8 wrote it: a child of the module's code, its binary's own among them, spawned.
	path := testcheck.Must(processlock.TestReach.Place(trunk))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, []byte(`{"functions": [], "tests": {"`+before+`": {"commit": "`+head+`", "machine": "m", "spawns": true, "spawns_read": 1}}}`), 0o600))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{now: {Commit: head, Machine: "m", Spawns: true}}))
	reaches := testcheck.Must(reachKeeper(t.Context(), io.Discard, root, trunk, true))(t)
	if plan.StillSpawns(root, pkg, reaches.known[before]) {
		t.Errorf("%s, marked spawning by the rule before its binary's children were covered, runs again without coverage, so what it executes is never read", before)
	}
	if !plan.StillSpawns(root, pkg, reaches.known[now]) {
		t.Errorf("%s, marked spawning by the rule now in a package unchanged since, runs with coverage again", now)
	}
	// A probe of TestStarts that ran its starter, then a pass at a later commit that let its mark stand, kept as the
	// re-test keeps each pass (keep, flush).
	starts := testKey(pkg, "TestStarts")
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{starts: {Commit: head, Machine: "m", Spawns: true, Functions: []string{"internal/starter/starter.go Start"}}}))
	testcheck.WriteTextFile(t, root, "docs/notes.md", "notes, edited\n")
	git("commit", "-q", "-am", "an edit to the notes")
	reaches = testcheck.Must(reachKeeper(t.Context(), io.Discard, root, trunk, true))(t)
	if !plan.StillSpawns(root, pkg, reaches.known[starts]) {
		t.Fatalf("%s's mark fell over an edit to notes its probe never ran", starts)
	}
	reaches.keep(pkg, "TestStarts", landing.LaneTestRun{Reach: plan.ExecutedReach{Machine: "m", Spawns: true, Standing: true}})
	reaches.flush()
	testcheck.WriteTextFile(t, root, "internal/starter/starter.go", "package starter\n\n// Start starts the child, fixed.\nfunc Start() { _ = 1 }\n")
	git("commit", "-q", "-am", "the starter's fix")
	reaches = testcheck.Must(reachKeeper(t.Context(), io.Discard, root, trunk, true))(t)
	if plan.StillSpawns(root, pkg, reaches.known[starts]) {
		t.Errorf("%s's mark stands over a fix to the starter its probe ran, outside its package: the pass that let it stand refreshed it", starts)
	}
}

// TestTheReTestJudgesEveryTestByWhatItExecuted holds the re-test to the split selection-cleanup measured: a test whose
// record of what its run executed is complete is run again only where a change reaches what it executed, its package
// reach owing it nothing (TestB, beside the changed A in its package), and any other falls back to its lane's package
// reach and the re-test says why: a test with no record, one whose record was kept at another commit than its result,
// one that started a process whose code its coverage could not read, and one whose record names no function. Over 318
// trunk commits the 26 lane tests so judged cost the re-test 43.9 h, and its log had named none of them.
func TestTheReTestJudgesEveryTestByWhatItExecuted(t *testing.T) {
	t.Parallel()
	root, first := fixtureRepository(t)
	kept := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	write := func(a int) {
		testcheck.WriteTextFile(t, root, "p/p.go", fmt.Sprintf("// Package p is a fixture.\npackage p\n\n// A is changed by the landing.\nfunc A() int { return %d }\n\n// B is not.\nfunc B() int { return 2 }\n", a))
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	write(1)
	fallbacks := map[string]string{
		"TestNone":   "no record of what its run executed",
		"TestStale":  "its record of what it executed was kept at another commit than its result",
		"TestSpawns": "it started a process whose code its coverage could not read",
		"TestEmpty":  "its record names no function it executed",
	}
	source := "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) { _ = A() }\n\nfunc TestB(t *testing.T) { _ = B() }\n"
	for _, test := range slices.Sorted(maps.Keys(fallbacks)) {
		source += "\nfunc " + test + "(t *testing.T) { _ = B() }\n"
	}
	testcheck.WriteTextFile(t, root, "p/p_test.go", source)
	head := commitFixture(t, root, "the fixture's lane")
	lanes := []landing.CycleLane{{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./p"}}}
	run := func() string {
		t.Helper()
		selected := Plan{Suites: lanes, LanesKept: kept, Standing: testcheck.Must(reachedStanding(t.Context(), root, kept))(t)}
		var out bytes.Buffer
		if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, selected, scopeLanes); err != nil {
			t.Fatalf("the re-test failed: %v\n%s", err, out.String())
		}
		return out.String()
	}
	checkRun := func(output, test, reason string) {
		t.Helper()
		for line := range strings.Lines(output) {
			if strings.HasPrefix(line, "run\tovergo/p\t"+test+"\tsince ") && strings.Contains(line, "\tdue "+reason) {
				return
			}
		}
		t.Errorf("missing %q on %s's run line in:\n%s", reason, test, output)
	}
	checkRun(run(), "TestA", "unknown, no previous result")
	// Each fallback's record as the runs that leave one keep it.
	path := processlock.TestReach.Path(kept)
	var record map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &record))
	tests := record["tests"].(map[string]any)
	reach := func(test string) map[string]any {
		got, held := tests[testKey("./p", test)].(map[string]any)
		if !held || got["executed"] == nil {
			t.Fatalf("the first run kept no complete record of %s: %v", test, tests[testKey("./p", test)])
		}
		return got
	}
	for test := range fallbacks {
		reach(test)
	}
	delete(tests, testKey("./p", "TestNone"))
	reach("TestStale")["commit"] = first
	spawned := reach("TestSpawns")
	spawned["spawns"], spawned["executed"] = true, nil
	reach("TestEmpty")["executed"] = nil
	testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(record))(t), 0o600))
	write(3)
	landed := commitFixture(t, root, "a landing changes A")
	out := run()
	checkRun(out, "TestA", "function changed, p/p.go A")
	var ran []string
	for key, result := range testcheck.Must(plan.ReadTestResults(kept))(t) {
		if pkg, test, found := strings.Cut(key, " "); found && pkg == "overgo/p" && result.Commit == landed {
			ran = append(ran, test)
		}
	}
	slices.Sort(ran)
	if want := []string{"TestA", "TestEmpty", "TestNone", "TestSpawns", "TestStale"}; !slices.Equal(ran, want) {
		t.Errorf("after A changed since %.9s, the re-test ran %v; want %v: TestA, which executed A, and each test whose record cannot judge it", head, ran, want)
	}
	for test, reason := range fallbacks {
		checkRun(out, test, "package reached by p/p.go (package fallback because "+reason+")")
		if line := "cycle lane host owes " + testKey("./p", test) + " by its package reach: " + reason; !strings.Contains(out, line) {
			t.Errorf("the re-test's log does not say why its package reach owed %s; want %q in:\n%s", test, line, out)
		}
	}
	for _, test := range []string{"TestA", "TestB"} {
		if strings.Contains(out, testKey("./p", test)+" by its package reach") {
			t.Errorf("the re-test judged %s, whose record is complete, by its package reach:\n%s", test, out)
		}
	}
	testcheck.WriteTextFile(t, root, "p/p_test.go", strings.Replace(source, "_ = B()", "t.Log(B())", 1))
	commitFixture(t, root, "change only TestB")
	checkRun(run(), "TestB", "test changed, TestB")
}
