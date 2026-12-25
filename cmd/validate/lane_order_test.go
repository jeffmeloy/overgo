package main

import (
	"bytes"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestARetestRunsTheOldestPassBeforeADirectEdit holds the one order a run of the lanes takes a lane's owed tests in,
// through the lane executor: by package, a package with a failed test first, then one with a test never run, then
// the packages by their oldest pass, ahead of a package edited since; and a package's own tests together, the failed
// first, then the never run, then the oldest pass, ahead of its fastest test, so a package's newer test runs before
// the older test of the package after it. Ordered nearest and fastest first, a run that yielded to each landing in a
// package ran that package's fast test again at every one and came to no older pass (SQA-808).
func TestARetestRunsTheOldestPassBeforeADirectEdit(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "far/far_test.go", "package far\nimport \"testing\"\nfunc TestOld(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "near/near_test.go", "package near\nimport \"testing\"\nfunc TestSlow(t *testing.T) {}\nfunc TestFast(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "mid/mid_test.go", "package mid\nimport \"testing\"\nfunc TestMid(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "fresh/fresh_test.go", "package fresh\nimport \"testing\"\nfunc TestRan(t *testing.T) {}\nfunc TestNew(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "broke/broke_test.go", "package broke\nimport \"testing\"\nfunc TestPassed(t *testing.T) {}\nfunc TestBroke(t *testing.T) {}\n")
	base := commitFixture(t, root, "the packages passed")
	testcheck.WriteTextFile(t, root, "near/change.go", "package near\n")
	commitFixture(t, root, "change near")
	selected := Plan{
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test"}, Packages: []string{"./near", "./far", "./mid", "./fresh", "./broke"}}},
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
		Standing:  func(_, _, _ string) landing.Standing { return landing.Standing{} },
		Yields:    func() (string, bool, error) { return "", false, nil },
	}
	testcheck.NoError(t, plan.RecordEachTestResult(selected.LanesKept, map[string]plan.TestResult{
		testKey("./far", "TestOld"):      {Commit: base, Ended: time.Unix(1, 0), Wall: time.Second},
		testKey("./near", "TestSlow"):    {Commit: base, Ended: time.Unix(2, 0), Wall: time.Hour},
		testKey("./mid", "TestMid"):      {Commit: base, Ended: time.Unix(3, 0), Wall: time.Second},
		testKey("./near", "TestFast"):    {Commit: base, Ended: time.Unix(4, 0), Wall: time.Second},
		testKey("./broke", "TestPassed"): {Commit: base, Ended: time.Unix(5, 0), Wall: time.Second},
		testKey("./broke", "TestBroke"):  {Commit: base, Ended: time.Unix(6, 0), Wall: time.Second, Failed: true},
		testKey("./fresh", "TestRan"):    {Commit: base, Ended: time.Unix(7, 0), Wall: time.Second},
	}))
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "", nil, selected, scopeLanes))
	var ran []string
	for line := range strings.Lines(out.String()) {
		if fields := strings.Fields(line); len(fields) >= 3 && fields[0] == "run" {
			ran = append(ran, fields[2])
		}
	}
	if want := []string{"TestBroke", "TestPassed", "TestNew", "TestRan", "TestOld", "TestSlow", "TestFast", "TestMid"}; !slices.Equal(ran, want) {
		t.Errorf("the re-test ran %v, want %v\n%s", ran, want, out.String())
	}
}
