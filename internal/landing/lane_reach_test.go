package landing

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

// TestALandingLaneRecordsWhatEachTestExecuted verifies that a card lane's named tests of a package run each in a go
// test of its own under coverage, judged as the re-test judges them (testevidence.RequiredPass), and that the landing
// records, under the commit it lands as, what each that passed executed, as the re-test runner does
// (one-rule-decides-what-runs/lane-tests-recorded): the test that calls the package's function has it among its
// functions; the one that calls nothing leaves no record, a profile naming no function being none of what ran (SQA-678),
// so its package reach judges it; a test that declares itself inapplicable here passes nothing and fails nothing; and a
// skip that declares no reason fails the lane, as a failing test does, with no record of its own. The gate had read go
// test's exit alone, so a skip the re-test failed had passed it.
func TestALandingLaneRecordsWhatEachTestExecuted(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n"+
		"func TestNothing(t *testing.T) { _ = t.Name() }\n\n"+
		"func TestSkips(t *testing.T) { t.Skip(\"elsewhere\") }\n\n"+
		fmt.Sprintf("func TestDeclared(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a card this host lacks")+
		"func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	l := &landing{Options: Options{Repo: root, Log: io.Discard}, scratch: t.TempDir()}
	lane := CycleLane{Command: []string{"test", "-json", "-count=1"}}
	if _, err := l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{"TestDoubles", "TestNothing", "TestDeclared"}); err != nil {
		t.Fatalf("the lane's passing tests failed: %v", err)
	}
	for _, test := range []string{"TestSkips", "TestFails"} {
		if _, err := l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{test}); err == nil || !strings.Contains(err.Error(), test) {
			t.Fatalf("%s passed its lane (%v); want it refused by name", test, err)
		}
	}
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	testcheck.NoError(t, l.recordReaches(kept, "landed"))
	reaches := plan.ReadTestReach(kept)
	if doubles := reaches[plan.PassedTest("fixture/work", "TestDoubles")]; doubles.Commit != "landed" || !slices.Contains(doubles.Functions, "work/work.go Double") {
		t.Fatalf("the reaches kept read %+v; want TestDoubles to have executed Double, at the landed commit", reaches)
	}
	for _, test := range []string{"TestNothing", "TestDeclared", "TestSkips", "TestFails"} {
		if reach, recorded := reaches[plan.PassedTest("fixture/work", test)]; recorded {
			t.Errorf("%s, which executed nothing or did not pass, left a record %+v", test, reach)
		}
	}
}
