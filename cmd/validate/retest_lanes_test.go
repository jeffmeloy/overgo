package main

import (
	"slices"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheReTestRunsWhatNoLandingRan verifies that the re-test's lanes are every lane a landing can put tests off from,
// with nothing to tell it what was put off (retest-every-lane): the cuda lane over the packages its test files build
// under its tag, and the real-data lane over the tests the record kept beside the results names, and those alone; and
// that each runs only what the one rule finds not current: a test whose pass is current is left, and one a landing put
// off, with no result since, is run. The lanes put off had been kept in each landing's run record, moved to the due
// record and merged with what earlier commits owed, and seven findings lived there (SQA-643, 650, 651, 654, 657, 663,
// 668).
func TestTheReTestRunsWhatNoLandingRan(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/card/card.go", "package card\n\n// Value is the card's value.\nfunc Value() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, "internal/card/card_cuda_test.go", "//go:build cudatest\n\npackage card\n\nimport \"testing\"\n\n"+
		"func TestRan(t *testing.T) { _ = Value() }\n\nfunc TestPutOff(t *testing.T) { _ = Value() }\n")
	testcheck.WriteTextFile(t, root, "internal/real/real.go", "package real\n\n// Path is where the data is.\nfunc Path() string { return \"data\" }\n")
	testcheck.WriteTextFile(t, root, "internal/real/real_test.go", "package real\n\nimport \"testing\"\n\n"+
		"func TestReads(t *testing.T) { _ = Path() }\n\nfunc TestPlain(t *testing.T) {}\n")
	head := commitFixture(t, root, "the fixture's packages")
	kept := t.TempDir()
	testcheck.NoError(t, jsonfile.Write(testcheck.Must(processlock.RealDataReaders.Place(kept))(t), map[string][]string{"./internal/real": {"TestReads"}}, 0o600))
	testcheck.NoError(t, plan.RecordTestResults(kept, plan.TestResult{Commit: head, DataDigest: testcheck.Must(plan.CurrentDataDigest())(t)}, testKey("./internal/card", "TestRan")))

	current, steps := testcheck.Must(reachedCurrent(t.Context(), root, kept))(t), map[string][]string{}
	for _, lane := range testcheck.Must(cycleSuites(root, kept))(t) {
		laneSteps, _ := testSteps(root, lane, func(pkg, test string) bool { return current(lane.Name, pkg, test) })
		for _, step := range laneSteps {
			steps[lane.Name] = append(steps[lane.Name], step.path+" "+step.test)
		}
	}
	if got := steps["cuda"]; !slices.Equal(got, []string{"./internal/card TestPutOff"}) {
		t.Errorf("the cuda lane runs %q; want the test a landing put off alone, its current test left", got)
	}
	if got := steps[landing.RealDataLane]; !slices.Equal(got, []string{"./internal/real TestReads"}) {
		t.Errorf("the real-data lane runs %q; want the test its record names alone", got)
	}
}
