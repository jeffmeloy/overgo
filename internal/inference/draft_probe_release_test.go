package inference

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/model"
	"overgo/internal/recipe"
)

// TestOwnDraftJudgementKeepsPlacement checks that even an otherwise eligible layer never probes a Strata runner.
func TestOwnDraftJudgementKeepsPlacement(t *testing.T) {
	runner := attachFixtureProgram(&Runner{preparedModel: preparedModel{
		spec:              model.Spec{CommonSpec: model.CommonSpec{Architecture: "glm4", NextNPredictLayers: 1}},
		weights:           model.Weights{AppendedSingleDraft: []model.AppendedDraftWeights{{}}},
		realizedResidency: recipe.RealizedExpertOffloaded,
	}})
	if !runner.ownDraftLayer() {
		t.Fatal("control has no eligible draft layer")
	}
	runner.card.strataRound = true
	for _, recorded := range []*bool{nil, new(true), new(false)} {
		refused, judged, err := runner.JudgeOwnDrafts(t.Context(), recorded)
		if err != nil || refused || judged || runner.ownDraftsRefused.Load() || !runner.SpeculatesByDefault() {
			t.Fatalf("Strata took an own-layer verdict: refused %t, judged %t, %v", refused, judged, err)
		}
	}
}

// TestARefusedDraftLeavesNothingOnTheDevice holds an open whose own judgement refuses drafting to what an open given the
// recorded refusal holds (draft-probe-release): the drafted probe's speculation, its span slots, its verify spans' kept
// sessions and the speculating mode that binds a prompt's read to a slot, is given back before the open returns, where
// Qwen3.5-4B's had stayed for the runner's life (about 149 MB in 9 allocations). A judgement that keeps drafting keeps
// what its drafted probe made, which its first request drafts through. The card is a runner's own record of what it
// holds there: the probes below make what a plain and a drafted decode of the probe make.
func TestARefusedDraftLeavesNothingOnTheDevice(t *testing.T) {
	t.Parallel()
	const slotBytes = 49 << 20
	plainSession := decodeSessionIdentity{capacity: 256, source: 256, branches: 1, tokenCount: 1, output: deviceOutputPlan{mode: deviceOutputGreedy}}
	spanSession := decodeSessionIdentity{capacity: 256, source: 256, branches: 1, tokenCount: 4, output: deviceOutputPlan{mode: deviceOutputGreedySpan}, checkpoints: [maxSpanCheckpoints]uint32{1, 2, 3}}
	// probe stands in for probeDecodeRate on runner: a plain decode keeps its step's session; a drafted one starts
	// speculating, as startSpeculatingLocked does, and its spans keep their sessions and write their slots.
	probe := func(plainRate, draftedRate float64) func(heldRunner, bool) (float64, bool, error) {
		return func(runner heldRunner, plain bool) (float64, bool, error) {
			if runner.decodeSessions == nil {
				runner.decodeSessions = make(map[decodeSessionIdentity]*deviceDecodeSession)
			}
			if plain {
				runner.decodeSessions[plainSession] = &deviceDecodeSession{}
				return plainRate, false, nil
			}
			runner.speculating = true
			runner.decodeSessions[spanSession] = &deviceDecodeSession{}
			for index := range runner.spanSlots {
				runner.spanSlots[index] = &spanSlot{bytes: slotBytes}
			}
			runner.spanned = spannedState{positions: 4, layers: map[int]uint64{0: slotBytes}}
			return draftedRate, true, nil
		}
	}
	// holds is what the runner holds on the card for its speculation: the slots and their bytes, the sessions it keeps
	// and whether its prompt reads write into a slot.
	type holding struct {
		slots       int
		bytes       uint64
		spans       int
		sessions    int
		speculating bool
	}
	holds := func(runner *Runner) holding {
		held := holding{sessions: len(heldForTest(runner).decodeSessions), speculating: heldForTest(runner).speculating}
		for _, slot := range heldForTest(runner).spanSlots {
			if slot != nil {
				held.slots++
				held.bytes += slot.bytes
			}
		}
		for identity := range heldForTest(runner).decodeSessions {
			if identity.output.span() {
				held.spans++
			}
		}
		return held
	}

	judgedRunner := &Runner{}
	refused, judged, err := judgedRunner.judgeOwnDraftsBy(t.Context(), nil, probe(95, 57))
	if err != nil || !refused || !judged {
		t.Fatalf("a judgement of 57 tok/s drafted against 95 plainly: refused %t, judged %t, %v; want a refusal it judged", refused, judged, err)
	}
	recordedRunner := &Runner{}
	refusal := true
	refused, judged, err = recordedRunner.judgeOwnDraftsBy(t.Context(), &refusal, probe(95, 57))
	if err != nil || !refused || judged {
		t.Fatalf("a recorded refusal: refused %t, judged %t, %v; want it standing unjudged", refused, judged, err)
	}
	if judgedHolds, recordedHolds := holds(judgedRunner), holds(recordedRunner); judgedHolds != recordedHolds || judgedHolds.slots != 0 {
		t.Fatalf("an open that judged its refusal holds %+v, one given the recorded refusal %+v; want the same, no slot", judgedHolds, recordedHolds)
	}
	if !judgedRunner.ownDraftsRefused.Load() || !recordedRunner.ownDraftsRefused.Load() {
		t.Fatal("a refusal left its runner drafting by default")
	}

	keptRunner := &Runner{}
	refused, judged, err = keptRunner.judgeOwnDraftsBy(t.Context(), nil, probe(37, 48))
	if err != nil || refused || !judged {
		t.Fatalf("a judgement of 48 tok/s drafted against 37 plainly: refused %t, judged %t, %v; want drafting kept", refused, judged, err)
	}
	want := holding{slots: spanSlotCount, bytes: spanSlotCount * slotBytes, spans: 1, sessions: 2, speculating: true}
	if kept := holds(keptRunner); kept != want {
		t.Fatalf("an open that kept drafting holds %+v; want its drafted probe's %+v", kept, want)
	}

	// A cache that still holds a slot when the runner stops speculating keeps it, and the judgement says so.
	busy := &Runner{}
	drafted := probe(95, 57)
	_, _, err = busy.judgeOwnDraftsBy(t.Context(), nil, func(held heldRunner, plain bool) (float64, bool, error) {
		rate, windowed, probeErr := drafted(held, plain)
		if !plain {
			held.spanSlots[0].refs++
		}
		return rate, windowed, probeErr
	})
	if !errors.Is(err, errSpanSlotHeld) || !errors.Is(err, errDraftProbeRelease) {
		t.Fatalf("a refused judgement whose slot a cache still held reported %v; want the held slot, named", err)
	}
}

// TestDraftProbesRestorePlacementPolicy holds the runner exclusively across the whole probe sequence, even on failure.
func TestDraftProbesRestorePlacementPolicy(t *testing.T) {
	for _, fail := range []bool{false, true} {
		runner := &Runner{}
		calls := 0
		_, _, err := runner.judgeOwnDraftsBy(t.Context(), nil, func(held heldRunner, plain bool) (float64, bool, error) {
			calls++
			if runner.mu.TryLock() {
				runner.mu.Unlock()
				t.Error("a request can enter during a probe")
			}
			if fail && !plain {
				return 0, false, context.Canceled
			}
			return 1, !plain, nil
		})
		if calls != 2 || fail && !errors.Is(err, context.Canceled) || !fail && err != nil {
			t.Fatalf("failure %t, ran %d probes: %v", fail, calls, err)
		}
		if !runner.mu.TryLock() {
			t.Fatal("the judgement still owns the runner")
		}
		runner.mu.Unlock()
	}
}
