package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modeltest"
	"overgo/internal/parity"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/testutil"
)

func TestRxBrainProductionParity(t *testing.T) {
	// Serial: overrides package-level vqaCodeCommit for the synthetic build identity check.
	// Production commands still require the actual clean executable revision.
	resolveCommit := vqaCodeCommit
	t.Cleanup(func() { vqaCodeCommit = resolveCommit })
	vqaCodeCommit = func(string) (string, error) { return strings.Repeat("ef", 20), nil }
	testskip.Short(t)
	if os.Getenv("OVERGO_CUDA_TEST") != "1" {
		testskip.NotApplicable(t, "set OVERGO_CUDA_TEST=1 for real RxBrain parity")
	}
	roots, err := dataroot.Resolve(testutil.RepoRoot(t))
	testcheck.NoError(t, err)
	model := modeltest.Directory(t, "Hy-Embodied-RxBrain-1.0")
	image := filepath.Join(model, "Hy-Embodied-RxBrain-1.0", "demo_cases", "bridgev2_move_toy", "input", "obs_1.jpg")
	l := &campaignContext{
		Campaign: parity.NewCampaign(filepath.Join(t.TempDir(), "rxbrain.log")),
		modelDir: model, fixturesDir: filepath.Join(filepath.Dir(roots.Models), "fixtures"),
	}
	testcheck.NoError(t, verifyActivateVQA(
		l, t.TempDir(), image, "What objects are on the stovetop, and where is the green toy?",
	))
}
