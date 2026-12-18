package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestBackgroundRetestFindsDirectRiskBeforeDistantDebt checks both orders through the lane executor.
func TestBackgroundRetestFindsDirectRiskBeforeDistantDebt(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "far/far_test.go", "package far\nimport \"testing\"\nfunc TestOld(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "near/near_test.go", "package near\nimport \"testing\"\nfunc TestSlow(t *testing.T) {}\nfunc TestFast(t *testing.T) {}\n")
	base := commitFixture(t, root, "both packages passed")
	testcheck.WriteTextFile(t, root, "near/change.go", "package near\n")
	commitFixture(t, root, "change near")
	results := map[string]plan.TestResult{
		testKey("./far", "TestOld"):   {Commit: base, Ended: time.Unix(1, 0), Wall: time.Second},
		testKey("./near", "TestSlow"): {Commit: base, Ended: time.Unix(2, 0), Wall: time.Hour},
		testKey("./near", "TestFast"): {Commit: base, Ended: time.Unix(3, 0), Wall: time.Second},
	}
	for _, pinned := range []bool{false, true} {
		selected := Plan{
			Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test"}, Packages: []string{"./far", "./near"}}},
			LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
			Standing:  func(_, _, _ string) landing.Standing { return landing.Standing{} },
		}
		testcheck.NoError(t, plan.RecordEachTestResult(selected.LanesKept, results))
		want := []string{"TestOld", "TestSlow", "TestFast"}
		if !pinned {
			selected.Yields = func() (string, bool, error) { return "", false, nil }
			want = []string{"TestFast", "TestSlow", "TestOld"}
		}
		var out bytes.Buffer
		testcheck.NoError(t, executeRun(t.Context(), &out, root, "", nil, selected, scopeLanes))
		var ran []string
		for line := range strings.Lines(out.String()) {
			if fields := strings.Fields(line); len(fields) >= 3 && fields[0] == "run" {
				ran = append(ran, fields[2])
			}
		}
		if !slices.Equal(ran, want) {
			t.Errorf("pinned=%t ran %v, want %v\n%s", pinned, ran, want, out.String())
		}
	}
}

// TestTheReTestRunsAPackagesFastestTestFirst holds the re-test's order within a package to failed tests first, then
// those never run, then the fastest its last run measured, and keeps the packages themselves oldest-run first so slow
// packages are not starved across yields (SQA-710: the re-test of 1168e7186 ran 71 min of Wan tests in
// internal/latentvideo before a 1.33 s failure beside them, which had ended last in the run before).
func TestTheReTestRunsAPackagesFastestTestFirst(t *testing.T) {
	t.Parallel()
	now := time.Now()
	steps := []laneStep{
		{path: "./internal/latentvideo", pkg: 0, test: "TestWanSlow"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestClipFast"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestNew"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestBroke"},
		{path: "./internal/older", pkg: 1, test: "TestOld"},
	}
	results := map[string]plan.TestResult{
		testKey("./internal/latentvideo", "TestWanSlow"):  {Ended: now.Add(-3 * time.Hour), Wall: 71 * time.Minute},
		testKey("./internal/latentvideo", "TestClipFast"): {Ended: now.Add(-time.Hour), Wall: 1330 * time.Millisecond},
		testKey("./internal/latentvideo", "TestBroke"):    {Ended: now.Add(-2 * time.Hour), Failed: true, Wall: time.Minute},
		testKey("./internal/older", "TestOld"):            {Ended: now.Add(-4 * time.Hour), Wall: time.Second},
	}
	var order []string
	for _, step := range orderStepsNearestFirst("", nil, steps, results) {
		order = append(order, step.test)
	}
	// The latentvideo package leads by its failed test, then its never-run test, then its fastest; the older package's
	// one test, run before any of them, follows the package whose failure leads.
	want := []string{"TestBroke", "TestNew", "TestClipFast", "TestWanSlow", "TestOld"}
	if !slices.Equal(order, want) {
		t.Fatalf("the re-test orders %v; want %v", order, want)
	}
}

// TestTheReTestRunsTheNearestTestsFirst holds the re-test's order of packages to a commit's change (SQA-710: the re-test
// of 1168e7186 spent 4 h 42 min in unrelated packages before a 1.33 s failure beside the edited one): after the packages
// with a failed test and those never run, a package something in whose folder changed since its tests last ran goes
// before older packages the change did not touch.
func TestTheReTestRunsTheNearestTestsFirst(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/far/far.go", "package far\n")
	testcheck.WriteTextFile(t, root, "internal/near/near.go", "package near\n")
	base := commitFixture(t, root, "the packages")
	testcheck.WriteTextFile(t, root, "internal/near/near.go", "package near\n\n// Changed is the commit's change.\nconst Changed = 1\n")
	commitFixture(t, root, "the change")
	now := time.Now()
	steps := []laneStep{
		{path: "./internal/far", pkg: 0, test: "TestFar"},
		{path: "./internal/near", pkg: 1, test: "TestNear"},
		{path: "./internal/fresh", pkg: 2, test: "TestFresh"},
		{path: "./internal/broke", pkg: 3, test: "TestBroke"},
	}
	results := map[string]plan.TestResult{
		testKey("./internal/far", "TestFar"):     {Commit: base, Ended: now.Add(-3 * time.Hour)},
		testKey("./internal/near", "TestNear"):   {Commit: base, Ended: now.Add(-time.Hour)},
		testKey("./internal/broke", "TestBroke"): {Commit: base, Ended: now.Add(-time.Minute), Failed: true},
	}
	var order []string
	for _, step := range orderStepsNearestFirst(root, nil, steps, results) {
		order = append(order, step.test)
	}
	if want := []string{"TestBroke", "TestFresh", "TestNear", "TestFar"}; !slices.Equal(order, want) {
		t.Fatalf("the re-test orders %v; want the failed, the never run, the changed package and then the older one: %v", order, want)
	}
}

// TestTheReTestRunsAPackageByItsOldestAndNearestTest holds a package's place in the re-test's order to all its due
// tests (SQA-716): a package whose fast test ran after the edit, while a slower due test ran before it, is as old as
// the slower test and as near as the edit made it, where its first test after the fastest-first order had hidden both;
// and a package that imports an edited package runs after the edited ones and before older packages the change did
// not reach.
func TestTheReTestRunsAPackageByItsOldestAndNearestTest(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, name := range []string{"edited", "far"} {
		testcheck.WriteTextFile(t, root, "internal/"+name+"/"+name+".go", "package "+name+"\n")
	}
	testcheck.WriteTextFile(t, root, "internal/caller/caller.go", "package caller\n\nimport _ \"overgo/internal/edited\"\n")
	base := commitFixture(t, root, "the packages")
	testcheck.WriteTextFile(t, root, "internal/edited/edited.go", "package edited\n\n// Changed is the commit's change.\nconst Changed = 1\n")
	later := commitFixture(t, root, "the change")
	now := time.Now()
	steps := []laneStep{
		{path: "./internal/far", pkg: 0, test: "TestFar"},
		{path: "./internal/caller", pkg: 1, test: "TestCaller"},
		{path: "./internal/edited", pkg: 2, test: "TestFastSinceTheEdit"},
		{path: "./internal/edited", pkg: 2, test: "TestSlowBeforeIt"},
	}
	results := map[string]plan.TestResult{
		testKey("./internal/far", "TestFar"):                 {Commit: base, Ended: now.Add(-4 * time.Hour)},
		testKey("./internal/caller", "TestCaller"):           {Commit: base, Ended: now.Add(-2 * time.Hour)},
		testKey("./internal/edited", "TestFastSinceTheEdit"): {Commit: later, Ended: now.Add(-time.Minute), Wall: time.Second},
		testKey("./internal/edited", "TestSlowBeforeIt"):     {Commit: base, Ended: now.Add(-3 * time.Hour), Wall: time.Hour},
	}
	var order []string
	// The cycle gives a relative root. Go lists absolute directories.
	relative := testcheck.Must(filepath.Rel(testcheck.Must(os.Getwd())(t), root))(t)
	imports, err := moduleImports(t.Context(), relative)
	if err != nil || !slices.Contains(imports["internal/caller"], "internal/edited") {
		t.Fatalf("relative checkout lost the importer of an edited package: %v, %v", imports, err)
	}
	for _, step := range orderStepsNearestFirst(root, imports, steps, results) {
		order = append(order, step.test)
	}
	if want := []string{"TestFastSinceTheEdit", "TestSlowBeforeIt", "TestCaller", "TestFar"}; !slices.Equal(order, want) {
		t.Fatalf("the re-test orders %v; want the edited package by its older test, then its importer, then the far one: %v", order, want)
	}
}
