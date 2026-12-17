package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
)

// TestPilotSolveRequiresFrozenCaptures checks that a host replay cannot launch a new capture or publish a release.
func TestPilotSolveRequiresFrozenCaptures(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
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
