package inference

import (
	"cmp"
	"context"
	"slices"

	"overgo/internal/binaryschema"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/modeldevice"
	"overgo/internal/runrecord"
)

// generate.cpp's adaptive tier around the round (Strata at 296b59d2, MIT), at the bench's defaults: the VRAM tier
// follows the conversation - the host experts routed at least twice swap in for the least routed card experts they beat
// by 1.5 routes (--adapt-min-gain), at most 96 swaps a time (--adapt-swaps), the route counts falling to 0.7 of
// themselves after each adaptation (--adapt-decay).
//   - unlike Strata's, which counts every verified row's routes and adapts every 4 windows (--adapt-every), the tier
//     counts the routes of committed tokens alone and adapts each strataAdaptTokens of them: where an expert lies
//     decides its products' bits (the card's against the CPU's), and the draft policy cuts a request into windows by
//     its measured round times, so a count of rejected drafts or a cadence of windows had made the swaps, and so a
//     greedy request's text, follow the machine's speed
//   - unlike Strata's, whose swaps' copies land before the next window reads the table, a swap moves its experts at
//     tokens and not at windows: its expert out is the CPU's from the token strataAdaptLead after the adaptation, its
//     expert in the card's from the next adaptation's token on, and a window that holds tokens on both sides of either
//     computes each token's entries where that token finds the expert (strataTier.place). So no window is cut and none
//     waits for a copy: the expert out's card slot keeps its bytes until every token before its move is committed, the
//     copy into it then runs beside the windows before the expert in's move, and the request's end lands what is open.
//     A window cut at each adaptation, the next waiting for the copies, decoded the scorecard's repeat request in 50
//     windows and 27 ms of waits where 47 windows hold it (flash-serving/restore)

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

// strataAdaptLead is the tokens after an adaptation at which its swaps' experts out leave the card: a window commits
// at most strataRoundMaxTokens, so one that began before the adaptation ends before that token, and every window that
// holds it began with the swaps known. The experts in arrive strataAdaptTokens after the adaptation, so the windows
// that hold that token begin at least a window after the copies started.
const strataAdaptLead = strataRoundMaxTokens - 1

// strataTierSwap is a swap the tier opened: its experts, and the card slot the expert out leaves to the expert in.
type strataTierSwap struct {
	modeldevice.ExpertSwap
	slot driver.DevicePtr
}

// strataTier is the adaptive tier's account (drive.d.usage): every expert's routes over the committed tokens,
// [layer][expert], the tokens committed so far, and each layer's routes of the window being verified, held until its
// commit says how many of its tokens stand. open is the last adaptation's swaps, the tables naming both experts of each
// in host memory until they land, adapted the committed tokens at that adaptation, started and settled whether their
// copies have started and have been waited for, and moving each expert's swap among them, [layer][expert], one more
// than its index and 0 for none.
type strataTier struct {
	usage            []float32
	experts          int
	committed        int64
	window           [][]int32
	open             []strataTierSwap
	adapted          int64
	started, settled bool
	moving           []int32
}

// strataTierStep is what a window's commit asks of the tier's swaps: an adaptation among its tokens, whose swaps open
// once the swaps before them have landed.
type strataTierStep struct {
	adapted bool
	swaps   []modeldevice.ExpertSwap
}

// newStrataTier is the tier over the round's routed layers, its counts zero.
func newStrataTier[L strataPoolLayer](layers []L) *strataTier {
	experts := 0
	for _, layer := range layers {
		experts = layer.Experts()
	}
	return &strataTier{
		usage: make([]float32, len(layers)*experts), experts: experts, window: make([][]int32, len(layers)), moving: make([]int32, len(layers)*experts),
	}
}

// route holds a layer's routes of the window being verified, a token's strataPoolRouted after another's.
func (t *strataTier) route(layer int, ids []int32) {
	t.window[layer] = append(t.window[layer][:0], ids...)
}

// record copies the kept prefix of a verified window before the tier reuses
// its per-layer scratch. Strata's 512 experts fit in a 16-bit ID.
func (t *strataTier) record(kept []int32, r *runrecord.StrataRoutes) {
	r.Layers, r.TopK = len(t.window), strataPoolRouted
	r.BytesPerToken = binaryschema.Uint32Bytes + r.Layers*r.TopK*binaryschema.Uint16Bytes
	r.TokenIDs = append(r.TokenIDs, kept...)
	r.ExpertIDs = slices.Grow(r.ExpertIDs, len(kept)*r.Layers*r.TopK)
	for token := range kept {
		for _, layer := range t.window {
			for _, id := range layer[token*r.TopK : (token+1)*r.TopK] {
				r.ExpertIDs = append(r.ExpertIDs, uint16(id))
			}
		}
	}
}

// commit counts the routes of the window's first kept tokens, the ones it committed, a token at a time, so each
// strataAdaptTokens committed adapts over layers from the routes counted through that token, whatever window committed
// it. It answers the adaptation among the tokens, and whether the swaps have work to do now (strataAdapt).
func (t *strataTier) commit(kept []int32, layers []strataPoolLayer, routes *runrecord.StrataRoutes) (strataTierStep, bool) {
	if routes != nil {
		t.record(kept, routes)
	}
	var step strataTierStep
	for token := range kept {
		for layer, ids := range t.window {
			for _, e := range ids[min(len(ids), token*strataPoolRouted):min(len(ids), (token+1)*strataPoolRouted)] {
				if e >= 0 && int(e) < t.experts {
					t.usage[layer*t.experts+int(e)]++
				}
			}
		}
		if t.committed++; t.committed%strataAdaptTokens == 0 {
			step = strataTierStep{true, t.adapt(layers)}
		}
	}
	for layer, ids := range t.window {
		t.window[layer] = ids[:0]
	}
	return step, step.adapted && len(t.open)+len(step.swaps) > 0 || t.starts()
}

// place is where the token of a window's row finds a layer's expert: where the tables have it, blob and onCard, but
// for an open swap's experts, both in host memory by the tables. The expert out is in its card slot for the tokens
// before strataAdaptLead after the adaptation, and the expert in in that slot from the next adaptation's token on.
func (t *strataTier) place(layer, expert, row int, blob driver.DevicePtr, onCard bool) (driver.DevicePtr, bool) {
	index := t.moving[layer*t.experts+expert]
	if index == 0 {
		return blob, onCard
	}
	swap, token := t.open[index-1], t.committed+int64(row)
	if expert == swap.Out && token < t.adapted+strataAdaptLead || expert == swap.In && token >= t.adapted+strataAdaptTokens {
		return swap.slot, true
	}
	return blob, onCard
}

// opened takes the swaps an adaptation opened, slots each one's card slot and zero for a swap the residency refused.
func (t *strataTier) opened(swaps []modeldevice.ExpertSwap, slots []driver.DevicePtr) {
	t.adapted, t.started, t.settled = t.committed-t.committed%strataAdaptTokens, false, false
	for index, swap := range swaps {
		if slots[index] == 0 {
			continue
		}
		t.open = append(t.open, strataTierSwap{swap, slots[index]})
		t.moving[swap.Layer*t.experts+swap.In], t.moving[swap.Layer*t.experts+swap.Out] = int32(len(t.open)), int32(len(t.open))
	}
}

// closed forgets the open swaps, which land: their experts lie where the tables have them.
func (t *strataTier) closed() {
	for _, swap := range t.open {
		t.moving[swap.Layer*t.experts+swap.In], t.moving[swap.Layer*t.experts+swap.Out] = 0, 0
	}
	t.open = t.open[:0]
}

// starts is whether the open swaps' copies start now: every token before their experts out leave is committed, so
// nothing reads the card slots the copies write.
func (t *strataTier) starts() bool {
	return len(t.open) > 0 && !t.started && t.committed >= t.adapted+strataAdaptLead
}

// settles is whether the open swaps' copies are waited for now: the next window may hold a token that finds their
// experts in on the card.
func (t *strataTier) settles() bool {
	return len(t.open) > 0 && t.started && !t.settled && t.committed > t.adapted+strataAdaptTokens-strataRoundMaxTokens
}

// adapt is adapt's choice: each layer's host experts routed at least twice, the most routed first, against its card
// experts, the least routed first, pair by pair while the host expert's routes beat the card expert's by the gain; the
// largest gains across the layers, at most the swaps a time; then the counts decay. An open swap's expert in is on the
// card from this token on.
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
			_, onCard := layer.Blob(e)
			if index := t.moving[l*experts+e]; index != 0 && t.open[index-1].In == e {
				onCard = true
			}
			if !onCard {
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

// strataResidency is the residency as the tier moves its swaps' experts (modeldevice.DeviceWeights on its worker): Swap
// opens swaps, each expert out in host memory by the tables at once and its card slot, which keeps its bytes, written
// to slots, zero for a swap refused; Start starts the copies of the experts in into those slots; Settle waits for
// them, the tables unchanged; Land waits for them and puts the experts in on the card by the tables.
type strataResidency interface {
	Swap(swaps []modeldevice.ExpertSwap, slots []driver.DevicePtr) error
	Start() error
	Settle() error
	Land() error
}

// follow does what a window's commit asks of the swaps (commit), between two windows: at an adaptation the open swaps
// land, their experts in on the card, and its own open, their experts out in host memory by the tables and their card
// slots kept; and the open swaps' copies start once no token reads those slots.
func (t *strataTier) follow(step strataTierStep, residency strataResidency) error {
	if step.adapted && len(t.open) > 0 {
		t.closed()
		if err := residency.Land(); err != nil {
			return err
		}
	}
	if len(step.swaps) > 0 {
		slots := make([]driver.DevicePtr, len(step.swaps))
		if err := residency.Swap(step.swaps, slots); err != nil {
			return err
		}
		t.opened(step.swaps, slots)
	}
	if !t.starts() {
		return nil
	}
	t.started = true
	return residency.Start()
}

// settle waits for the open swaps' copies before a window that may hold a token that finds their experts in on the
// card (settles).
func (t *strataTier) settle(residency strataResidency) error {
	if !t.settles() {
		return nil
	}
	t.settled = true
	return residency.Settle()
}

// end is the request's end for the open swaps: their copies start, beside the next prompt's read, and they are left
// to land before the next request's first window. It answers whether any were open.
func (t *strataTier) end(residency strataResidency) (bool, error) {
	if len(t.open) == 0 {
		return false, nil
	}
	started := t.started
	t.closed()
	if started {
		return true, nil
	}
	return true, residency.Start()
}

// strataDeviceResidency is the runner's residency on its worker.
type strataDeviceResidency struct {
	ctx     context.Context
	state   *device.State
	weights *modeldevice.DeviceWeights
}

// Swap opens the swaps (modeldevice.DeviceWeights.SwapExperts).
func (d strataDeviceResidency) Swap(swaps []modeldevice.ExpertSwap, slots []driver.DevicePtr) error {
	_, err := d.weights.SwapExperts(d.ctx, d.state, swaps, slots)
	return err
}

// Start starts the open swaps' copies (StartExpertCopies).
func (d strataDeviceResidency) Start() error { return d.weights.StartExpertCopies(d.ctx, d.state) }

// Settle waits for the copies and places nothing (SettleExpertCopies).
func (d strataDeviceResidency) Settle() error { return d.weights.SettleExpertCopies(d.ctx, d.state) }

// Land waits for the copies and places their experts on the card (LandExperts).
func (d strataDeviceResidency) Land() error { return d.weights.LandExperts(d.ctx, d.state) }

// strataAdapt has the tier's swaps follow a window's commit (strataTier.follow). A failure leaves what is in flight to
// the next request's first window.
func (r heldRunner) strataAdapt(ctx context.Context, round *strataRound, step strataTierStep) error {
	err := r.worker.Do(ctx, func(state *device.State) error {
		return round.tier.follow(step, strataDeviceResidency{ctx, state, r.rawWeights})
	})
	if err != nil {
		round.tier.closed()
		round.swapping = true
		return err
	}
	return nil
}

// strataClose is the request's end for the tier's swaps (strataTier.end): what was open lands before the next
// request's first window.
func (r heldRunner) strataClose(ctx context.Context, round *strataRound) error {
	if len(round.tier.open) == 0 {
		return nil
	}
	return r.worker.Cleanup(func(state *device.State) error {
		open, err := round.tier.end(strataDeviceResidency{context.WithoutCancel(ctx), state, r.rawWeights})
		round.swapping = round.swapping || open
		return err
	})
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

// strataLand is apply_pending(true) before a window: the copies an earlier request or the refill left in flight waited
// for, their experts on the card, the tables published; or the open swaps' copies waited for where the window may read
// them (strataTier.settle).
func (r heldRunner) strataLand(ctx context.Context, round *strataRound) error {
	if !round.swapping && !round.tier.settles() {
		return nil
	}
	return r.worker.Do(ctx, func(state *device.State) error {
		residency := strataDeviceResidency{ctx, state, r.rawWeights}
		if round.swapping {
			round.swapping = false
			return residency.Land()
		}
		return round.tier.settle(residency)
	})
}
