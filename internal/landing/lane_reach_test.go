package landing

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALandingLaneRecordsWhatEachTestExecuted verifies that a card lane's named tests of a package run each in a go
// test of its own under coverage, and that the landing records, under the commit it lands as, what each that passed
// executed, as the re-test runner does (one-rule-decides-what-runs/lane-tests-recorded): the test that calls the
// package's function has it among its functions and the one that calls nothing has none of it, a skipped test leaves
// no record, and a failing test fails the lane with no record of its own.
func TestALandingLaneRecordsWhatEachTestExecuted(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n"+
		"func TestNothing(t *testing.T) { _ = t.Name() }\n\n"+
		"func TestSkips(t *testing.T) { t.Skip(\"elsewhere\") }\n\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	l := &landing{Options: Options{Repo: root, Log: io.Discard}, scratch: t.TempDir()}
	arguments := []string{"test", "-json", "-count=1"}
	if _, err := l.laneTestRuns(t.Context(), arguments, os.Environ(), "./work", []string{"TestDoubles", "TestNothing", "TestSkips"}); err != nil {
		t.Fatalf("the lane's passing tests failed: %v", err)
	}
	if _, err := l.laneTestRuns(t.Context(), arguments, os.Environ(), "./work", []string{"TestFails"}); err == nil {
		t.Fatal("a failing test passed its lane")
	}
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	testcheck.NoError(t, l.recordReaches(kept, "landed"))
	reaches := plan.ReadTestReach(kept)
	doubles, nothing := reaches[plan.PassedTest("fixture/work", "TestDoubles")], reaches[plan.PassedTest("fixture/work", "TestNothing")]
	if doubles.Commit != "landed" || !slices.Contains(doubles.Functions, "work/work.go Double") || nothing.Commit != "landed" || slices.Contains(nothing.Functions, "work/work.go Double") {
		t.Fatalf("the reaches kept read %+v; want TestDoubles to have executed Double and TestNothing not, both at the landed commit", reaches)
	}
	for _, test := range []string{"TestSkips", "TestFails"} {
		if reach, recorded := reaches[plan.PassedTest("fixture/work", test)]; recorded {
			t.Errorf("%s, which did not pass, left a record %+v", test, reach)
		}
	}
}
