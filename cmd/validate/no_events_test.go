package main

import (
	"bytes"
	"errors"
	"os"
	"overgo/internal/landing"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAToolchainErrorIsNotAFailedTest verifies that a go test that reports no package and no test, here because the
// go command's work folder was removed between the two tests as a session ending removes its temporary folder, fails no
// test: the second package's test is not kept as failed, the lane is kept as unfinished, and the run ends incomplete,
// so no red verdict blocks the line and its commit stays due (SQA-647: the next queued test was recorded as failed).
func TestAToolchainErrorIsNotAFailedTest(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	work := filepath.Join(t.TempDir(), "go-work")
	testcheck.NoError(t, os.MkdirAll(work, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	sources := map[string]string{
		"first":  "package first\n\nimport \"testing\"\n\nfunc TestEndsTheSession(t *testing.T) {}\n",
		"second": "package second\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n",
	}
	for pkg, source := range sources {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte(source), 0o644))
	}
	// The session ends between the two tests: before the second, the go command's work folder is gone.
	asked := 0
	lanes := Plan{
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./first", "./second"}, Environment: []string{"GOTMPDIR=" + work}}},
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
		Yields: func() (string, bool) {
			if asked++; asked == 2 {
				testcheck.NoError(t, os.RemoveAll(work))
			}
			return "", false
		},
	}
	var out bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !strings.Contains(out.String(), "go test reported nothing") {
		t.Fatalf("a run whose go command lost its work folder ended %v; want ErrIncompleteRun, said\n%s", err, out.String())
	}
	second, kept := results["fixture/second TestRuns"]
	lane := results[plan.LaneTest("models")]
	if first := results["fixture/first TestEndsTheSession"]; first.Commit != head || first.Failed || kept && second.Failed || lane.Failed || !lane.Yielded {
		t.Fatalf("the run kept %+v; want the first test passed, the second not failed and the lane unfinished", results)
	}
}
