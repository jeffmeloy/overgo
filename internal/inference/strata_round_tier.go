package inference

import (
	"cmp"
	"context"
	"slices"

	"overgo/internal/cuda/device"
	"overgo/internal/modeldevice"
)

// generate.cpp's adaptive tier around the round (Strata at 296b59d2, MIT), at the bench's defaults: the VRAM tier
// follows the conversation - the host experts routed at least twice swap in for the least routed card experts they beat
// by 1.5 routes (--adapt-min-gain), at most 96 swaps a time (--adapt-swaps), the route counts falling to 0.7 of
// themselves after each adaptation (--adapt-decay), the swaps' copies landing before the next window reads the table.
//   - unlike Strata's, which counts every verified row's routes and adapts every 4 windows (--adapt-every), the tier
//     counts the routes of committed tokens alone and adapts each strataAdaptTokens of them, and no window crosses that
//     boundary (strataTier.room): where an expert lies decides its products' bits (the card's against the CPU's), and
//     the draft policy cuts a request into windows by its measured round times, so a count of rejected drafts or a
//     cadence of windows had made the swaps, and so a greedy request's text, follow the machine's speed

// The adaptive tier's settings (generate.cpp's bench defaults).
const (
	strataAdaptEvery   = 4
	strataAdaptSwaps   = 96
	strataAdaptMinUses = 2.0
	strataAdaptMinGain = 1.5
	strataAdaptDecay   = 0.7
)

// strataAdaptTokens is the committed tokens between two adaptations: Strata's windows between them at the most tokens
// an MTP window commits (S_mtp), so the tier adapts no more often than Strata's does.
const strataAdaptTokens = strataAdaptEvery * strataRoundMTPTokens

// strataTier is the adaptive tier's account (drive.d.usage): every expert's routes over the committed tokens,
// [layer][expert], the tokens committed so far, and each layer's routes of the window being verified, held until its
// commit says how many of its tokens stand.
type strataTier struct {
	usage     []float32
	experts   int
	committed int64
	window    [][]int32
}

// newStrataTier is the tier over the round's routed layers, its counts zero.
func newStrataTier[L strataPoolLayer](layers []L) *strataTier {
	experts := 0
	for _, layer := range layers {
		experts = layer.Experts()
	}
	return &strataTier{usage: make([]float32, len(layers)*experts), experts: experts, window: make([][]int32, len(layers))}
}

// route holds a layer's routes of the window being verified, a token's strataPoolRouted after another's.
func (t *strataTier) route(layer int, ids []int32) {
	t.window[layer] = append(t.window[layer][:0], ids...)
}

// commit counts the routes of the window's first kept tokens, the ones it committed, and reports whether the tokens
// committed so far reach an adaptation.
func (t *strataTier) commit(kept int) bool {
	for layer, ids := range t.window {
		for _, e := range ids[:min(len(ids), kept*strataPoolRouted)] {
			if e >= 0 && int(e) < t.experts {
				t.usage[layer*t.experts+int(e)]++
			}
		}
		t.window[layer] = ids[:0]
	}
	t.committed += int64(kept)
	return t.committed%strataAdaptTokens == 0
}

// room is the most tokens the next window holds: those left before the next adaptation, so every token past it is
// verified with its swaps landed.
func (t *strataTier) room() int {
	return strataAdaptTokens - int(t.committed%strataAdaptTokens)
}

// adapt is adapt's choice: each layer's host experts routed at least twice, the most routed first, against its card
// experts, the least routed first, pair by pair while the host expert's routes beat the card expert's by the gain; the
// largest gains across the layers, at most the swaps a time; then the counts decay.
func (t *strataTier) adapt(layers []strataPoolLayer) []modeldevice.ExpertSwap {
	type routed struct {
		uses   float32
		expert int
	}
	type swap struct {
		gain float32
		modeldevice.ExpertSwap
	}
	var swaps []swap
	var candidates, victims []routed
	for l, layer := range layers {
		experts := layer.Experts()
		uses := t.usage[l*experts : (l+1)*experts]
		candidates, victims = candidates[:0], victims[:0]
		for e := range experts {
			if _, onCard := layer.Blob(e); !onCard {
				if uses[e] >= strataAdaptMinUses {
					candidates = append(candidates, routed{uses[e], e})
				}
			} else {
				victims = append(victims, routed{uses[e], e})
			}
		}
		slices.SortStableFunc(candidates, func(a, b routed) int { return cmp.Compare(b.uses, a.uses) })
		slices.SortStableFunc(victims, func(a, b routed) int { return cmp.Compare(a.uses, b.uses) })
		for i := range min(len(candidates), len(victims)) {
			if candidates[i].uses < victims[i].uses+strataAdaptMinGain {
				break
			}
			swaps = append(swaps, swap{candidates[i].uses - victims[i].uses, modeldevice.ExpertSwap{Layer: l, In: candidates[i].expert, Out: victims[i].expert}})
		}
	}
	slices.SortStableFunc(swaps, func(a, b swap) int { return cmp.Compare(b.gain, a.gain) })
	moves := make([]modeldevice.ExpertSwap, 0, min(len(swaps), strataAdaptSwaps))
	for _, s := range swaps[:cap(moves)] {
		moves = append(moves, s.ExpertSwap)
	}
	for index := range t.usage {
		t.usage[index] *= strataAdaptDecay
	}
	return moves
}

// strataAdapt is adapt: the tier's swaps queued, their copies landing before the next window (strataLand).
func (r heldRunner) strataAdapt(ctx context.Context, round *strataRound) error {
	moves := round.tier.adapt(round.pool.layers)
	if len(moves) == 0 {
		return nil
	}
	var queued int
	if err := r.worker.Do(ctx, func(state *device.State) error {
		var err error
		queued, err = r.rawWeights.SwapExperts(ctx, state, moves)
		return err
	}); err != nil {
		return err
	}
	round.swapping = queued > 0
	return nil
}

// strataRefill is the prompt path's refill after its loan (generate.cpp's refill): the experts the prompt read's
// reclaims moved to host memory return to the card in the memory lent back, their copies queued and waited for at once,
// before the request's first token as before Strata's first window, so the windows see the whole expert cache.
func (r heldRunner) strataRefill(ctx context.Context, round *strataRound) error {
	var queued int
	if err := r.worker.Do(ctx, func(state *device.State) error {
		var err error
		queued, err = r.rawWeights.RefillExperts(ctx, state)
		return err
	}); err != nil {
		return err
	}
	if queued == 0 {
		return nil
	}
	round.swapping = true
	return r.strataLand(ctx, round)
}

// strataLand is apply_pending(true): the swaps' copies waited for, their experts on the card, the tables published.
func (r heldRunner) strataLand(ctx context.Context, round *strataRound) error {
	if !round.swapping {
		return nil
	}
	round.swapping = false
	return r.worker.Do(ctx, func(state *device.State) error { return r.rawWeights.LandExperts(ctx, state) })
}
