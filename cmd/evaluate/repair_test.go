package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
)

func TestRepairPanelRejectsUnboundHistory(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	for _, arg := range []string{"HEAD", "main", "62d423950", "--all"} {
		if err := runEvaluationCommand("-repair-panel", arg); err == nil || !strings.Contains(err.Error(), "full history commit") {
			t.Fatalf("repair panel must require an immutable history boundary for %q, got %v", arg, err)
		}
	}
	for _, extra := range []string{"-model-path", "-judge", "-publish-release=true", "-replay-repairs"} {
		args := []string{"-repair-panel", strings.Repeat("a", 40), extra}
		if !strings.Contains(extra, "=") {
			args = append(args, "other")
		}
		if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("accepted unrelated mode %s: %v", extra, err)
		}
	}
	if err := runEvaluationCommand("-replay-repairs", "HEAD"); err == nil || !strings.Contains(err.Error(), "repair evidence") {
		t.Fatal("accepted unbound replay", err)
	}
}
