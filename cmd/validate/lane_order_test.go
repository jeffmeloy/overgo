package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestCycleLaneOrderRunsOldestFinishedFirst verifies SQA-608: cycle lanes run
// oldest-finished-first (never-run lanes first) across yields, and finished
// test-by-test (Each) lanes record their own plan.LaneTest completion so steady
// landings rotate through every lane rather than starving later ones.
func TestCycleLaneOrderRunsOldestFinishedFirst(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	for _, pkg := range []string{"first", "second", "third"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte("package "+pkg+"\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n"), 0o644))
	}
	kept := t.TempDir()
	suites := []SelectedSuite{
		{Lane: "first", Arguments: []string{"test", "-count=1", "./first"}},
		{Lane: "second", Arguments: []string{"test", "-count=1", "./second"}, Each: [][]string{{"test", "-count=1", "./second"}}},
		{Lane: "third", Arguments: []string{"test", "-count=1", "./third"}},
	}

	// Pre-record first as already finished so second and third (never run) must go ahead of it.
	now := time.Now()
	testcheck.NoError(t, plan.RecordTestResults(kept, plan.TestResult{Commit: "older", Ended: now.Add(-time.Hour)}, plan.LaneTest("first")))

	// Run 1: yield after the first lane finishes; second (never-run Each lane) must run first and record plan.LaneTest("second").
	asked := 0
	var out1 bytes.Buffer
	err := executeRun(t.Context(), &out1, root, "C:/stores/selected", nil, Plan{
		Suites:    suites,
		LanesKept: kept,
		Yields: func() (string, bool) {
			asked++
			return "newer", asked > 1
		},
	}, scopeLanes)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) {
		t.Fatalf("run 1 returned %v; want ErrIncompleteRun\n%s", err, out1.String())
	}
	if !strings.Contains(out1.String(), "cycle lane third yields to newer") || !strings.Contains(out1.String(), "cycle lane first does not run") {
		t.Fatalf("run 1 output did not run second first and yield at third before first:\n%s", out1.String())
	}
	results := plan.ReadTestResults(kept)
	if second := results[plan.LaneTest("second")]; second.Commit != head || second.Failed {
		t.Fatalf("finished Each lane second record = %+v; want passing at %s", second, head)
	}
	if _, ranThird := results[plan.LaneTest("third")]; ranThird {
		t.Fatalf("yielded lane third unexpectedly recorded %+v", results[plan.LaneTest("third")])
	}

	// Run 2: no yield; order must be third (never run), then first (oldest finished), then second (newest finished).
	var out2 bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out2, root, "C:/stores/selected", nil, Plan{
		Suites:    suites,
		LanesKept: kept,
	}, scopeLanes))
	if ran := ranLanes(out2.String()); !slices.Equal(ran, []string{"third", "first", "second"}) {
		t.Fatalf("run 2 executed lanes %v; want [third first second]\n%s", ran, out2.String())
	}

	// Run 3: a multi-package Each lane that runs one step and yields before finishing must
	// record plan.LaneTest as no pass (Failed: true) so never-run lanes sort ahead of it.
	keptYield := t.TempDir()
	yieldSuites := []SelectedSuite{
		{
			Lane:      "models",
			Arguments: []string{"test", "-count=1", "./first", "./second"},
			Each:      [][]string{{"test", "-count=1", "./first"}, {"test", "-count=1", "./second"}},
		},
		{Lane: "needle-reference", Arguments: []string{"test", "-count=1", "./third"}},
	}
	askedYield := 0
	var out3 bytes.Buffer
	err = executeRun(t.Context(), &out3, root, "C:/stores/selected", nil, Plan{
		Suites:    yieldSuites,
		LanesKept: keptYield,
		Yields: func() (string, bool) {
			askedYield++
			return "newer", askedYield > 1
		},
	}, scopeLanes)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) {
		t.Fatalf("run 3 returned %v; want ErrIncompleteRun\n%s", err, out3.String())
	}
	yieldResults := plan.ReadTestResults(keptYield)
	modelsRec, recorded := yieldResults[plan.LaneTest("models")]
	if !recorded || modelsRec.Failed || !modelsRec.Yielded || modelsRec.Commit != head {
		t.Fatalf("yielded models lane record = %+v (recorded=%t); want Yielded=true Failed=false at %s", modelsRec, recorded, head)
	}
	var out4 bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out4, root, "C:/stores/selected", nil, Plan{
		Suites:    yieldSuites,
		LanesKept: keptYield,
	}, scopeLanes))
	if ran := ranLanes(out4.String()); !slices.Equal(ran, []string{"needle-reference", "models"}) {
		t.Fatalf("run 4 executed lanes %v; want [needle-reference models] after models yielded\n%s", ran, out4.String())
	}
}

func ranLanes(output string) []string {
	var lanes []string
	for line := range strings.Lines(output) {
		if lane, ok := strings.CutPrefix(strings.TrimSpace(line), "validate -run cycle lane "); ok {
			lanes = append(lanes, lane)
		}
	}
	return lanes
}
