package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// An ordinary edit schedules nothing. A closing publication must still
// identify the commands, source and runtime of its selected requests.
func TestPublicationRequiresEveryAffectedCell(t *testing.T) {
	// Serial: the fixture cycle sets GOFLAGS and reads OVERGO_DATA_ROOT from the process's environment.
	t.Setenv("GOFLAGS", "-trimpath")
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	// A real publication beside an ordinary step schedules no cells.
	// The closing check still notices a changed runtime.
	cycle := measureFixtureCycle(t)
	ordinary := func() plan.CycleDue {
		t.Helper()
		var answered bytes.Buffer
		testcheck.NoError(t, runArgsIn(t.Context(), cycle.roots, []string{"-cycle-due", "-root", cycle.repo}, &answered))
		var answer plan.CycleDue
		testcheck.NoError(t, json.Unmarshal(answered.Bytes(), &answer))
		if len(answer.Cells) != 0 {
			t.Fatalf("ordinary work scheduled %v", answer.Cells)
		}
		return answer
	}
	cycle.commit(t, "kernels/cuda/ops.cu", "// shared kernel\n")
	testcheck.WriteTextFile(t, cycle.roots.Libraries(), "loaded.so", "rewritten\n")
	ordinary()
	var output bytes.Buffer
	if err := runArgsIn(t.Context(), cycle.roots, []string{"-check-cycle", "-root", cycle.repo}, &output); err == nil || !strings.Contains(err.Error(), "libraries changed") {
		t.Fatalf("closing check missed changed runtime: %v", err)
	}
	testcheck.NoError(t, os.Remove(filepath.Join(cycle.roots.Libraries(), "loaded.so")))
	// A lane test whose code a commit changes is due and named, and starts no cycle: no cell runs that code.
	testcheck.WriteTextFile(t, cycle.repo, "internal/lane/lane_model_test.go", "//go:build modeltest\n\npackage lane\n\nimport \"testing\"\n\nfunc TestLane(t *testing.T) { _ = Value() }\n")
	cycle.commit(t, "internal/lane/lane.go", "package lane\n\n// Value is read by the lane's test.\nfunc Value() int { return 1 }\n")
	lanes := testcheck.Must(cycleSuites(t.Context(), cycle.repo))(t)
	if len(lanes) == 0 {
		t.Fatal("the fixture's checkout has no cycle lane")
	}
	passed := runTestGit(t, cycle.repo, "rev-parse", "HEAD")
	testcheck.NoError(t, plan.RecordEachTestResult(testcheck.Must(processlock.TrunkOf(t.Context(), cycle.repo))(t), map[string]plan.TestResult{
		plan.PassedTest(modulePrefix+"internal/lane", "TestLane"): {Commit: passed, Lane: lanes[0].Name, Ended: time.Now(), Reads: map[string]string{}}}))
	cycle.commit(t, "internal/lane/lane.go", "package lane\n\n// Value is read by the lane's test.\nfunc Value() int { return 2 }\n")
	if tests := ordinary().Tests; len(tests) != 1 || tests[0].Cell != "internal/lane TestLane" || !strings.Contains(tests[0].Why, passed[:12]) ||
		!strings.Contains(tests[0].Why, "package reached by internal/lane/lane.go") {
		t.Fatalf("after a change to the code a lane test runs the tests due are %v; want it alone, with the commit it last passed at", tests)
	}
}
