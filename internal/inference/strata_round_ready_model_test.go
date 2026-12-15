//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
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
	held := heldForTest(runner)
	session := held.qsaSession
	if session == nil || session.capacity != runner.qsaRopeRows() || session.slots != runner.qsaSlots(session.capacity) || session.holders.Load() != 0 {
		t.Fatal("the open did not leave a reusable session at the model context")
	}
	layout := newQSACellLayout(session.capacity, session.slots, runner.qsaLayerCount())
	allocated := testcheck.Must(session.buffer.Value(tensor.MustShape(layout.total / f32Bytes)))(t)
	stats := testcheck.Must(runner.DeviceMemoryStats())(t)
	if allocated.CapacityBytes != layout.total || stats.CurrentBytes < allocated.CapacityBytes || stats.PinnedHostBytes < layout.hostTotal {
		t.Fatalf("session holds %d of %d device bytes, %d pinned, want %d and %d", allocated.CapacityBytes, stats.CurrentBytes, stats.PinnedHostBytes, layout.total, layout.hostTotal)
	}
	if layout.hostTotal != 0 && (session.host == nil || uint64(len(session.host.Host)) != layout.hostTotal) {
		t.Fatalf("host mapping differs from the %d byte layout", layout.hostTotal)
	}
	if err := held.readyQSASession(t.Context()); err != nil || held.qsaSession != session {
		t.Fatalf("a second preparation replaced or refused the session: %v", err)
	}
	round := held.strata
	if round == nil || round.cpu == nil || round.bf16 == nil || round.f16 == nil {
		t.Fatalf("the runner opened its round as %+v, want its stores, converted weights and CPU pool made", round)
	}
}
