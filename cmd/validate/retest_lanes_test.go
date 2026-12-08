package main

import (
	"bytes"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gitauthority"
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
	root, kept := retestFixture(t)
	standing, steps := testcheck.Must(reachedStanding(t.Context(), root, kept))(t), map[string][]string{}
	for _, lane := range testcheck.Must(cycleSuites(root, kept))(t) {
		laneSteps, _, _ := testSteps(root, lane, func(pkg, test string) (bool, bool) { return standing(lane.Name, pkg, test) })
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

// TestAFailedRunIsNotRepeatedAtTheSameInputs holds the re-test to running a failed test again only once what it ran or
// read changed (no-rerun-at-same-inputs): a test whose failure was kept at the commit due, nothing it reaches changed
// since, is not run, and its lane fails naming it, the trunk red until a change reaches it; once the code it runs
// changes, it runs, and passing, is kept passing. Every re-test had run a failed test again at the inputs it failed
// at, as landings were relaunched at them: rows took 9, 7, 6 and 5 attempts, one with lanes of 19 to 218 minutes.
func TestAFailedRunIsNotRepeatedAtTheSameInputs(t *testing.T) {
	t.Parallel()
	root, kept := retestFixture(t)
	head := strings.TrimSpace(string(testcheck.Must(gitauthority.Query(t.Context(), root, "rev-parse", "HEAD"))(t)))
	failure := plan.TestResult{Commit: head, Lane: "cuda", DataDigest: testcheck.Must(plan.CurrentDataDigest())(t), Failed: true, Ended: time.Now()}
	testcheck.NoError(t, plan.RecordTestResults(kept, failure, testKey("./internal/card", "TestPutOff")))
	run := func() (string, error) {
		lanes := Plan{LanesKept: kept, Standing: testcheck.Must(reachedStanding(t.Context(), root, kept))(t)}
		for _, lane := range testcheck.Must(cycleSuites(root, kept))(t) {
			if lane.Name == "cuda" {
				lanes.Suites = append(lanes.Suites, lane)
			}
		}
		var out bytes.Buffer
		err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
		return out.String(), err
	}
	said, err := run()
	if err == nil || !strings.Contains(err.Error(), "TestPutOff") || !strings.Contains(err.Error(), errStandingFailure.Error()) ||
		!testcheck.Must(plan.ReadTestResults(kept))(t)[testKey("./internal/card", "TestPutOff")].Ended.Equal(failure.Ended) {
		t.Fatalf("a run whose one owed test failed at inputs nothing changed since ended %v, keeping %+v; want it failed naming the test, not run\n%s",
			err, testcheck.Must(plan.ReadTestResults(kept))(t)[testKey("./internal/card", "TestPutOff")], said)
	}
	testcheck.WriteTextFile(t, root, "internal/card/card.go", "package card\n\n// Value is the card's value.\nfunc Value() int { return 2 }\n")
	commitFixture(t, root, "the card's value changes")
	if said, err := run(); err != nil || testcheck.Must(plan.ReadTestResults(kept))(t)[testKey("./internal/card", "TestPutOff")].Failed {
		t.Fatalf("a run after the code the failed test runs changed ended %v, keeping %+v; want it run and passing\n%s",
			err, testcheck.Must(plan.ReadTestResults(kept))(t)[testKey("./internal/card", "TestPutOff")], said)
	}
}

// retestFixture is a committed checkout of a cuda package of two tests, one passed at its commit and one put off,
// and a real-data package of two tests, one the record kept beside the results names; it answers the checkout and the
// place its results are kept.
func retestFixture(t *testing.T) (root, kept string) {
	t.Helper()
	root, _ = fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/card/card.go", "package card\n\n// Value is the card's value.\nfunc Value() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, "internal/card/card_cuda_test.go", "//go:build cudatest\n\npackage card\n\nimport \"testing\"\n\n"+
		"func TestRan(t *testing.T) { _ = Value() }\n\nfunc TestPutOff(t *testing.T) { _ = Value() }\n")
	testcheck.WriteTextFile(t, root, "internal/real/real.go", "package real\n\n// Path is where the data is.\nfunc Path() string { return \"data\" }\n")
	testcheck.WriteTextFile(t, root, "internal/real/real_test.go", "package real\n\nimport \"testing\"\n\n"+
		"func TestReads(t *testing.T) { _ = Path() }\n\nfunc TestPlain(t *testing.T) {}\n")
	head := commitFixture(t, root, "the fixture's packages")
	kept = t.TempDir()
	testcheck.NoError(t, jsonfile.Write(testcheck.Must(processlock.RealDataReaders.Place(kept))(t), map[string][]string{"./internal/real": {"TestReads"}}, 0o600))
	testcheck.NoError(t, plan.RecordTestResults(kept, plan.TestResult{Commit: head, DataDigest: testcheck.Must(plan.CurrentDataDigest())(t)}, testKey("./internal/card", "TestRan")))
	return root, kept
}
