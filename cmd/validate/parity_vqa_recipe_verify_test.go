//go:build modeltest

package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/parity"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

func TestRxBrainProductionParity(t *testing.T) {
	// Serial: overrides package-level vqaCodeCommit for the synthetic build identity check.
	// Production commands still require the actual clean executable revision.
	resolveCommit := vqaCodeCommit
	t.Cleanup(func() { vqaCodeCommit = resolveCommit })
	vqaCodeCommit = func(string) (string, error) { return strings.Repeat("ef", 20), nil }
	testskip.Short(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	privateRoots, privateStore := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	testcheck.NoError(t, privateStore.Close())
	model := overgodbtest.StageModel(t, privateRoots, modeltest.Directory(t, "Hy-Embodied-RxBrain-1.0"))
	image := filepath.Join(model, "Hy-Embodied-RxBrain-1.0", "demo_cases", "bridgev2_move_toy", "input", "obs_1.jpg")
	l := &campaignContext{
		Campaign: parity.NewCampaign(filepath.Join(t.TempDir(), "rxbrain.log")),
		modelDir: model, fixturesDir: referenceFixtures(roots),
	}
	testcheck.NoError(t, verifyActivateVQA(
		l, privateRoots.Store, image, "What objects are on the stovetop, and where is the green toy?",
	))
}
