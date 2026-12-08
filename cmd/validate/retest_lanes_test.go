package main

import (
	"bytes"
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
// under its tag, and the real-data lane over the packages the record kept beside the results names; and that each runs
// only what the one rule finds not current: a test whose pass is current is left, and one a landing put off, with no
// result since, is run. The lanes put off had been kept in each landing's run record, moved to the due record and
// merged with what earlier commits owed, and seven findings lived there (SQA-643, 650, 651, 654, 657, 663, 668).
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
	digest := plan.CurrentDataDigest()
	testcheck.NoError(t, plan.RecordTestResults(kept, plan.TestResult{Commit: head, DataDigest: digest}, testKey("./internal/card", "TestRan"), testKey("./internal/real", "TestPlain")))

	var said bytes.Buffer
	suites := testcheck.Must(reachedSuites(t.Context(), &said, root, kept))(t)
	lane := func(name string) SelectedSuite {
		t.Helper()
		at := slices.IndexFunc(suites, func(suite SelectedSuite) bool { return suite.Lane == name })
		if at < 0 {
			t.Fatalf("the re-test runs lanes %v; want %s among them", suites, name)
		}
		return suites[at]
	}
	for _, check := range []struct {
		lane, pkg, test string
		current         bool
	}{
		{"cuda", "./internal/card", "TestRan", true},
		{"cuda", "./internal/card", "TestPutOff", false},
		{landing.RealDataLane, "./internal/real", "TestPlain", true},
		{landing.RealDataLane, "./internal/real", "TestReads", false},
	} {
		if got := lane(check.lane).Current(check.pkg, check.test); got != check.current {
			t.Errorf("the %s lane's %s is current: %t; want %t", check.lane, check.test, got, check.current)
		}
	}
	if !slices.ContainsFunc(lane("cuda").Each, func(step []string) bool { return slices.Contains(step, "./internal/card") }) {
		t.Errorf("the cuda lane runs %v; want the package its test files build under its tag", lane("cuda").Each)
	}
}
