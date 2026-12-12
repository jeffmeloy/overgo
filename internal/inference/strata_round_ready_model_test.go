//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestFlashNextRoundIsReadyAtOpen holds a round runner's open to what Strata's start-up makes, so a first request
// after load does not: the round's stores with its converted weights and CPU pool. The tier's route counts are the
// first request's, and its PCIe share is fixed (strataRoundPCIeShare); the drafter is the first drafting request's
// (readyStrataRound).
func TestFlashNextRoundIsReadyAtOpen(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model, draft := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draft)
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{Draft: draft, StrataRound: true}, recipe.ResidencyHybridNative))(t)
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	round := heldForTest(runner).strata
	if round == nil || round.cpu == nil || round.bf16 == nil || round.f16 == nil {
		t.Fatalf("the runner opened its round as %+v, want its stores, converted weights and CPU pool made", round)
	}
}
