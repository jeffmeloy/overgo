package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestPilotSolveRequiresFrozenCaptures checks that a host replay cannot launch a new capture or publish a release.
func TestPilotSolveRequiresFrozenCaptures(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	// An incomplete pair cannot define a trial budget. Reject it before opening the release.
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "one.json", `{"captures":[{"attempts":1}]}`)
	if err := runEvaluationCommand("-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native",
		"-pilot-baseline", "baseline", "-pilot-donor", "donor", "-solve-pilots", filepath.Join(dir, "one.json")); err == nil || !strings.Contains(err.Error(), "capture pair") {
		t.Fatalf("incomplete capture pair reached release work: %v", err)
	}
	for _, extra := range [][]string{nil, {"-capture-pilots", "requests"}, {"-publish-release"}} {
		args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-solve-pilots", "receipt.json"}
		if len(extra) > 0 {
			args = append(args, "-pilot-donor", "donor")
			args = append(args, extra...)
		}
		if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "-solve-pilots") {
			t.Fatalf("invalid solve reached release or device work: %v", err)
		}
	}
}

// TestPilotConditioningRequiresAStoredPool checks the replay path before opening the models.
func TestPilotConditioningRequiresAStoredPool(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-condition-pilots", "unrecorded"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "pool input") {
		t.Fatalf("an unbound request reached the release: %v", err)
	}
	for _, other := range []string{"-capture-pilots", "-solve-pilots"} {
		if err := runEvaluationCommand(append(args, other, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("allowed conditioning beside %s: %v", other, err)
		}
	}
}

// TestPilotDrawsRequireFrozenConditioning checks that no bare or ambiguous draw reaches the models.
func TestPilotDrawsRequireFrozenConditioning(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-draw-pilots", "unrecorded"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "projection input") {
		t.Fatalf("an unbound draw reached the release: %v", err)
	}
	for _, other := range []string{"-capture-pilots", "-solve-pilots", "-condition-pilots"} {
		if err := runEvaluationCommand(append(args, other, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("allowed a draw beside %s: %v", other, err)
		}
	}
}
