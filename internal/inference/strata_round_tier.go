package inference

import (
	"cmp"
	"context"
	"slices"

	"overgo/internal/cuda/device"
	"overgo/internal/modeldevice"
)

// generate.cpp's adaptive tier around the round (Strata at 296b59d2, MIT), at the bench's defaults: the VRAM tier
// follows the conversation - every 4 decode windows (--adapt-every) the host experts routed at least twice swap in for
// the least routed card experts they beat by 1.5 routes (--adapt-min-gain), at most 96 swaps a time (--adapt-swaps),
// the route counts falling to 0.7 of themselves after each adaptation (--adapt-decay), the swaps' copies landing before
// the next window reads the table; and the PCIe share from the link's probe. Strata's PcieAuto, which refined the share
// from the CPU pool's measured speed, is not ported (strataRoundPCIeShare).

// The adaptive tier's settings, and the link's rate from which the native pack's share stands (pcie_frac_for_gbps).
const (
	strataAdaptEvery   = 4
	strataAdaptSwaps   = 96
	strataAdaptMinUses = 2.0
	strataAdaptMinGain = 1.5
	strataAdaptDecay   = 0.7
	strataPCIeLinkFull = 20.0
)

// openStrataTier readies the round's tier once: the route counts, and the PCIe share from the link's probe (the native
// pack's 0.55 from 20 GB/s up, in proportion below) unless a check fixes the share.
func (r heldRunner) openStrataTier(ctx context.Context, round *strataRound, layers []modeldevice.ExpertBlobLayer) error {
	if round.usage != nil {
		return nil
	}
	experts := 0
	for _, layer := range layers {
		experts = layer.Experts()
	}
	round.share = strataRoundPCIeShare
	if r.strataTestShare == nil {
		link, err := r.cuda.ProbeLinkGBps(ctx)
		if err != nil {
			return err
		}
		if link > 0 {
			round.share = strataRoundPCIeShare * min(1, link/strataPCIeLinkFull)
		}
	}
	round.usage = make([]float32, len(layers)*experts)
	return nil
}

// strataAdapt is adapt: unless swaps are still in flight, each layer's host experts routed at least twice, the most
// routed first, against its card experts, the least routed first, pair by pair while the host expert's routes beat the
// card expert's by the gain; the largest gains across the layers, at most the swaps a time, queued; then the counts
// decay.
func (r heldRunner) strataAdapt(ctx context.Context, round *strataRound) error {
	if round.swapping {
		return nil
	}
	type routed struct {
		uses   float32
		expert int
	}
	type swap struct {
		gain           float32
		layer, in, out int
	}
	var swaps []swap
	var candidates, victims []routed
	for l, layer := range round.pool.layers {
		experts := layer.Experts()
		uses := round.usage[l*experts : (l+1)*experts]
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
		if len(candidates) == 0 || len(victims) == 0 {
			continue
		}
		slices.SortStableFunc(candidates, func(a, b routed) int { return cmp.Compare(b.uses, a.uses) })
		slices.SortStableFunc(victims, func(a, b routed) int { return cmp.Compare(a.uses, b.uses) })
		for i := range min(len(candidates), len(victims)) {
			if candidates[i].uses < victims[i].uses+strataAdaptMinGain {
				break
			}
			swaps = append(swaps, swap{candidates[i].uses - victims[i].uses, l, candidates[i].expert, victims[i].expert})
		}
	}
	slices.SortStableFunc(swaps, func(a, b swap) int { return cmp.Compare(b.gain, a.gain) })
	swaps = swaps[:min(len(swaps), strataAdaptSwaps)]
	if len(swaps) != 0 {
		moves := make([]modeldevice.ExpertSwap, len(swaps))
		for index, s := range swaps {
			moves[index] = modeldevice.ExpertSwap{Layer: s.layer, In: s.in, Out: s.out}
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
	}
	for index := range round.usage {
		round.usage[index] *= strataAdaptDecay
	}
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
