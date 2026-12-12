package landing

import (
	"errors"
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
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
)

// TestEveryLaneRunsThroughOneRunner holds the one run of a lane test that the gate's lanes and the re-test share
// (RunLaneTest) to one judgment (testevidence.RequiredPass): a test that passes passes, covered where its module is
// given so its reach names what it executed, and uncovered where none is; one that declares itself inapplicable here
// is neither a pass nor a failure; a skip that declares no reason fails, as a failure does; a lane command without
// -json, as the re-test's, is read by its events all the same; and a package run whole is judged by the tests the
// lane's prefix names alone. The re-test had parsed each step's arguments back to judge it, and the gate had read go
// test's exit alone, so a skip the re-test failed had passed the gate.
func TestEveryLaneRunsThroughOneRunner(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n"+
		"func TestSkips(t *testing.T) { t.Skip(\"elsewhere\") }\n\n"+
		fmt.Sprintf("func TestDeclared(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a card this host lacks")+
		"func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	lane := CycleLane{Name: "models", Command: []string{"test", "-count=1"}}
	run := func(module, test string, lane CycleLane) (LaneTestRun, error) {
		return RunLaneTest(t.Context(), LaneTest{Root: root, Module: module, Scratch: t.TempDir(), Lane: lane, Package: "./work", Test: test, Environment: os.Environ()})
	}
	passed, err := run("fixture", "TestDoubles", lane)
	if err != nil || passed.ReachErr != nil || !slices.Contains(passed.Reach.Functions, "work/work.go Double") {
		t.Fatalf("a passing test ran %+v, %v; want it passed, its reach naming Double", passed.Reach, err)
	}
	if uncovered, err := run("", "TestDoubles", lane); err != nil || uncovered.ReachErr == nil {
		t.Fatalf("a test whose module is not given ran %v with reach error %v; want it passed and uncovered", err, uncovered.ReachErr)
	}
	if _, err := run("fixture", "TestDeclared", lane); !errors.Is(err, testevidence.ErrInapplicable) {
		t.Fatalf("a test declaring itself inapplicable ended %v; want it inapplicable", err)
	}
	for _, test := range []string{"TestSkips", "TestFails"} {
		if _, err := run("fixture", test, lane); err == nil || errors.Is(err, testevidence.ErrInapplicable) || !strings.Contains(err.Error(), test) {
			t.Errorf("%s ended %v; want it failed by name", test, err)
		}
	}
	lane.TestPrefix = "TestDoubles"
	if _, err := run("fixture", "", lane); err != nil {
		t.Fatalf("a package run whole by the lane's prefix ended %v; want its prefixed test passed and the others not run", err)
	}
}

// TestALandingLaneRecordsWhatEachTestExecuted verifies that the landing records, under the commit it lands as, what
// each lane test that passed executed, as the re-test runner does (one-rule-decides-what-runs/lane-tests-recorded):
// the test that calls the package's function has it among its functions; the one that calls nothing keeps the machine
// it ran on alone, a profile naming no function being none of what ran (SQA-678), so its package reach judges it on that
// machine and a driver, toolkit or cuDNN change owes it (SQA-769); and a failing test refuses the lane with no record of
// its own.
func TestALandingLaneRecordsWhatEachTestExecuted(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n"+
		"func TestNothing(t *testing.T) { _ = t.Name() }\n\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	l := &landing{Options: Options{Repo: root, Log: io.Discard}, scratch: t.TempDir()}
	lane := CycleLane{Command: []string{"test", "-json", "-count=1"}}
	if _, err := l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{"TestDoubles", "TestNothing"}, nil); err != nil {
		t.Fatalf("the lane's passing tests failed: %v", err)
	}
	if _, err := l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{"TestFails"}, nil); err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("a failing test passed its lane (%v); want it refused by name", err)
	}
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	l.home = trunkAt(t, kept)
	testcheck.NoError(t, l.recordReaches("landed"))
	reaches := testcheck.Must(plan.ReadTestReach(l.home))(t)
	if doubles := reaches[plan.PassedTest("fixture/work", "TestDoubles")]; doubles.Commit != "landed" || !slices.Contains(slices.Collect(doubles.Functions()), "work/work.go Double") {
		t.Fatalf("the reaches kept read %+v; want TestDoubles to have executed Double, at the landed commit", reaches)
	}
	if nothing := reaches[plan.PassedTest("fixture/work", "TestNothing")]; nothing.Commit != "landed" || nothing.Machine != plan.MachineIdentity() || nothing.Spawns || len(nothing.Executed) > 0 {
		t.Errorf("TestNothing, which executed nothing, left the record %+v; want the machine it ran on alone, at the landed commit", nothing)
	}
	if reach, recorded := reaches[plan.PassedTest("fixture/work", "TestFails")]; recorded {
		t.Errorf("TestFails, which did not pass, left a record %+v", reach)
	}
}
