package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestWeightInputsRequireFrozenPackage rejects an unfrozen choice or a
// second operation before reading a model or opening a panel.
func TestWeightInputsRequireFrozenPackage(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "base", "-check-weight-inputs", "teacher"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "frozen weight package") {
		t.Fatalf("weight readiness needs a frozen package, got %v", err)
	}
	for _, flag := range []string{"-package-pilots", "-draw-pilots", "-weight-panel", "-judge", "-pilot-donor"} {
		if err := runEvaluationCommand(append(args, flag, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("combined weight input check with %s: %v", flag, err)
		}
	}
}

// TestPilotExportReloadsBF16AtTheOriginalSite verifies rounding, input
// preservation and deterministic output including the safetensors header.
func TestPilotExportReloadsBF16AtTheOriginalSite(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	m := composition.ThinMap{Left: [][]float64{{1, 1.001}}, Right: [][]float64{{-2.001, 3}}}
	data, loaded, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	again, _, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	if len(data) == 0 || string(data) != string(again) || m.Left[0][1] != 1.001 || len(testcheck.Must(os.ReadDir(root))(t)) != 0 {
		t.Fatal("nonreproducible or destructive export")
	}
	got := testcheck.Must(loaded.Predict([]float64{2, 1}, 0))(t)
	if got[0] != -6 || got[1] != 9 {
		t.Fatal("unexpected reloaded BF16 product", got)
	}
}

// TestWeightDrawsUseCheckedControlInputs refuses an unbound trial before
// touching the model, and checks the ordinary prompt path is available.
func TestWeightDrawsUseCheckedControlInputs(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "base", "-check-weight-inputs", "evidence:sha256:" + strings.Repeat("a", 64), "-draw-weights", "bad"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "frozen weight panel") {
		t.Fatalf("weight draw requires a frozen panel, got %v", err)
	}
	for _, extra := range []string{"-draw-pilots", "-pilot-donor", "-judge", "-weight-panel"} {
		if err := runEvaluationCommand(append(args, extra, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("combined render with %s: %v", extra, err)
		}
	}
	type native interface {
		DrawNative(context.Context) (latentimage.EncodedImage, error)
	}
	g, ok := any(&latentimage.Generator{}).(native)
	if !ok {
		t.Fatal("no native prompt entry for the loaded generator")
	}
	if _, err := g.DrawNative(t.Context()); err == nil {
		t.Fatal("accepted a generator without weights")
	}
}
