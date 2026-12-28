package inference

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/hostexpert"
	"overgo/internal/modeldevice"
	"overgo/internal/strataspec"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// strataPlanTestLayer is a routed layer of Flash-Next's experts for the pool's plan: every third expert on the card,
// each a blob address of its own, every host expert's parts zeros of their banks' sizes.
type strataPlanTestLayer struct{ gateUp, down []byte }

func (strataPlanTestLayer) Experts() int { return strataRoundExperts }

func (strataPlanTestLayer) Blob(expert int) (driver.DevicePtr, bool) {
	return driver.DevicePtr(1<<20 + expert), expert%3 == 0
}

func (l strataPlanTestLayer) Host(expert int, parts [][]byte) [][]byte {
	if expert%3 == 0 {
		return parts
	}
	return append(parts, l.gateUp, l.gateUp, l.down)
}

func (l strataPlanTestLayer) Parts() []modeldevice.ExpertBlobPart {
	return []modeldevice.ExpertBlobPart{
		{Name: "gate", Type: dtype.IQ4XS, Bytes: uint64(len(l.gateUp))},
		{Name: "up", Type: dtype.IQ4XS, Offset: uint64(len(l.gateUp)), Bytes: uint64(len(l.gateUp))},
		{Name: "down", Type: dtype.IQ4NL, Offset: 2 * uint64(len(l.gateUp)), Bytes: uint64(len(l.down))},
	}
}

// strataServe serves a window's routes of one layer through the pool, the tokens' inputs x, into out, the CPU's rows,
// and answers the plan the card reads.
func strataServe(t *testing.T, pool *strataRoundPool, layer int, x []float32, window []int32, out []float32) *executor.StrataRoundPlan {
	t.Helper()
	capacity := strataRoundMaxTokens * strataPoolRouted
	sink := &executor.StrataRoundPlan{
		Counts: make([]int32, strataPlanFetches+1), Start: make([]int32, capacity+1), Dst: make([]int32, capacity), Tok: make([]int32, capacity),
		PCIeStart: make([]int32, capacity+1), Pointers: make([]uint64, capacity), PCIe: make([]uint64, capacity),
		Cap: int64(capacity), StagingCap: strataPoolMaxEntries, Publish: func() {}, Fetch: func(int) {},
	}
	testcheck.NoError(t, pool.ServeLayer(layer, x, window, len(window)/strataPoolRouted, sink, out))
	return sink
}

// strataServePlaces serves a window's routes of one layer through the pool and reads where each is computed: the CPU,
// the card's blob or the PCIe share's.
func strataServePlaces(t *testing.T, pool *strataRoundPool, layer int, window []int32) []string {
	t.Helper()
	x := make([]float32, len(window)/strataPoolRouted*strataPoolHidden)
	for index := range x {
		x[index] = float32(index%7) - 3
	}
	sink := strataServe(t, pool, layer, x, window, make([]float32, len(window)*strataPoolHidden))
	where := make([]string, len(window))
	for entry := range where {
		where[entry] = "cpu"
	}
	groups, fetches := sink.Counts[strataPlanGroups], sink.Counts[strataPlanFetches]
	for g := range groups {
		for _, entry := range sink.Dst[sink.Start[g]:sink.Start[g+1]] {
			where[entry] = fmt.Sprintf("card %#x", sink.Pointers[g])
		}
	}
	for q := range fetches {
		for _, entry := range sink.Dst[sink.PCIeStart[q]:sink.PCIeStart[q+1]] {
			where[entry] = fmt.Sprintf("pcie %#x", sink.PCIe[q])
		}
	}
	return where
}

// newStrataPlanTestLayer is the layer with its host experts' banks made.
func newStrataPlanTestLayer(t *testing.T) strataPlanTestLayer {
	bank := func(format dtype.Type, rows, width uint64) []byte {
		return make([]byte, testcheck.Must(format.StorageBytes(rows*width, width))(t))
	}
	return strataPlanTestLayer{
		gateUp: bank(dtype.IQ4XS, strataPoolIntermediate, strataPoolHidden),
		down:   bank(dtype.IQ4NL, strataPoolHidden, strataPoolIntermediate),
	}
}

// TestAStrataRoundPlansByItsRequestAlone holds the round's pool to plan each of a request's routes - the card, the
// PCIe share or the CPU, which decides its products' bits - the same however the draft policy cuts the request into
// windows. The policy cuts them by its measured round times (strata_round_generate.go's Observe), so two runs of one
// request that differ only in the machine's speed take different windows: here the same observations but for their
// times, one run's wide windows cheap and the other's dear. Strata's share of the window's misses together had planned
// a route by the window around it, and a greedy request's text had followed the clock.
func TestAStrataRoundPlansByItsRequestAlone(t *testing.T) {
	t.Parallel()
	const request = 4
	// two runs' policies: the same windows and drafts observed, only the rounds' times differ
	windowOf := func(wideMS float64) strataspec.Pick {
		policy := strataspec.NewDraftPolicy(strataRoundMaxTokens, strataspec.DefaultMargin)
		for range 8 {
			policy.Observe(false, 2, 1, 0, 20)
			policy.Observe(true, request, request-1, 16, wideMS)
		}
		return policy.Choose(2, request-1, 16)
	}
	quick, slow := windowOf(22), windowOf(80)
	if quick == slow || quick.T != request {
		t.Fatalf("the policy's windows do not follow its round times: %+v on a quick machine, %+v on a slow one", quick, slow)
	}
	// the request's routes: ten distinct experts a token, some shared between tokens
	ids := make([]int32, request*strataPoolRouted)
	for token := range request {
		for slot := range strataPoolRouted {
			ids[token*strataPoolRouted+slot] = int32((token*31 + slot*17) % strataRoundExperts)
		}
	}
	layer := newStrataPlanTestLayer(t)
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	pool := testcheck.Must(newStrataRoundPool([]strataPlanTestLayer{layer}, cpu, strataRoundPCIeNum(strataRoundPCIeShare), nil))(t)
	// plan reads where each route of the request is computed when it is decoded in windows of size tokens.
	plan := func(size int) []string {
		places := make([]string, 0, len(ids))
		for from := 0; from < request; from += size {
			tokens := min(size, request-from)
			places = append(places, strataServePlaces(t, pool, 0, ids[from*strataPoolRouted:(from+tokens)*strataPoolRouted])...)
		}
		return places
	}
	wide, narrow := plan(quick.T), plan(slow.T)
	if !slices.Contains(wide, "cpu") || !slices.ContainsFunc(wide, func(place string) bool { return strings.HasPrefix(place, "pcie") }) {
		t.Fatalf("the request's routes take no PCIe share or no CPU: %v", wide)
	}
	for entry := range wide {
		if wide[entry] != narrow[entry] {
			t.Errorf("token %d's route %d (expert %d) is computed on %s in windows of %d and on %s in windows of %d",
				entry/strataPoolRouted, entry%strataPoolRouted, ids[entry], wide[entry], quick.T, narrow[entry], slow.T)
		}
	}
}

// strataTierTestLayer is a routed layer as the tables have it while the tier's swaps move its experts: each expert's
// address, its card slot or its host copy, and whether the card holds it.
type strataTierTestLayer struct {
	strataPlanTestLayer
	onCard  []bool
	pointer []driver.DevicePtr
}

func (l strataTierTestLayer) Blob(expert int) (driver.DevicePtr, bool) {
	return l.pointer[expert], l.onCard[expert]
}

func (l strataTierTestLayer) Host(expert int, parts [][]byte) [][]byte {
	if l.onCard[expert] {
		return parts
	}
	return append(parts, l.gateUp, l.gateUp, l.down)
}

// strataTierTestResidency is the residency the tier's swaps move in (strataResidency): the layers' tables, what each
// card slot holds - the expert whose bytes it has, or strataTierTestCopying while a copy into it is in flight - and the
// experts in flight. Every third expert begins on the card, and one of those in seven has no host copy: no swap moves
// it out.
type strataTierTestResidency struct {
	t       *testing.T
	layers  []strataTierTestLayer
	holds   []map[driver.DevicePtr]int
	flights []strataTierTestFlight
	refused int
}

type strataTierTestFlight struct {
	layer, in int
	slot      driver.DevicePtr
	started   bool
}

const strataTierTestCopying = -1

func strataTierTestHostCopy(expert int) driver.DevicePtr { return driver.DevicePtr(1<<30 + expert) }

func newStrataTierTestResidency(t *testing.T, layers int) *strataTierTestResidency {
	plan := newStrataPlanTestLayer(t)
	residency := &strataTierTestResidency{t: t}
	for range layers {
		layer := strataTierTestLayer{plan, make([]bool, strataRoundExperts), make([]driver.DevicePtr, strataRoundExperts)}
		holds := map[driver.DevicePtr]int{}
		for e := range strataRoundExperts {
			layer.onCard[e], layer.pointer[e] = e%3 == 0, strataTierTestHostCopy(e)
			if layer.onCard[e] {
				layer.pointer[e] = driver.DevicePtr(1<<20 + e)
				holds[layer.pointer[e]] = e
			}
		}
		residency.layers, residency.holds = append(residency.layers, layer), append(residency.holds, holds)
	}
	return residency
}

func (r *strataTierTestResidency) Swap(swaps []modeldevice.ExpertSwap, slots []driver.DevicePtr) error {
	for index, swap := range swaps {
		layer := r.layers[swap.Layer]
		if layer.onCard[swap.In] || !layer.onCard[swap.Out] {
			r.t.Fatalf("the tier swaps layer %d's expert %d (on the card: %t) for its expert %d (on the card: %t), want a host expert for a card one",
				swap.Layer, swap.In, layer.onCard[swap.In], swap.Out, layer.onCard[swap.Out])
		}
		if swap.Out%21 == 0 {
			r.refused++
			continue
		}
		slots[index] = layer.pointer[swap.Out]
		layer.onCard[swap.Out], layer.pointer[swap.Out] = false, strataTierTestHostCopy(swap.Out)
		r.flights = append(r.flights, strataTierTestFlight{swap.Layer, swap.In, slots[index], false})
	}
	return nil
}

func (r *strataTierTestResidency) Start() error {
	for index, flight := range r.flights {
		if !flight.started {
			r.flights[index].started, r.holds[flight.layer][flight.slot] = true, strataTierTestCopying
		}
	}
	return nil
}

func (r *strataTierTestResidency) Settle() error {
	testcheck.NoError(r.t, r.Start())
	for _, flight := range r.flights {
		r.holds[flight.layer][flight.slot] = flight.in
	}
	return nil
}

func (r *strataTierTestResidency) Land() error {
	testcheck.NoError(r.t, r.Settle())
	for _, flight := range r.flights {
		r.layers[flight.layer].onCard[flight.in], r.layers[flight.layer].pointer[flight.in] = true, flight.slot
	}
	r.flights = r.flights[:0]
	return nil
}

// strataTierRun is what a decode of the committed stream showed the tier: each adaptation's swaps, the counts at the
// end, where each layer computed its committed tokens' routes, and how often a window read a moving expert on the
// card: an expert out the tables have in host memory, an expert in before it landed, and windows that computed one
// such expert on the card for one token and off it for another.
type strataTierRun struct {
	adaptations      [][]modeldevice.ExpertSwap
	usage            []float32
	places           [][]string
	outs, ins, split int
}

// TestStrataAdaptFollowsCommittedTokensAlone holds the adaptive tier to the committed tokens: two decodes of the same
// requests' committed stream, cut into different windows and verifying different rejected drafts, as two machines'
// draft policies cut one greedy request by their round times, count the same routes, adapt at the same committed
// tokens to the same swaps, and compute each committed token's routes in the same places, on the card only where the
// slot read holds that expert's bytes. Strata's tier counted every verified row, rejected drafts too, and adapted every
// 4 windows, so the swaps, and where a later token's experts were computed, followed the clock. No window is cut for
// an adaptation: a window holds tokens on both sides of a swap's moves and finds each token its expert where that
// token has it. A window cut at each adaptation cost the repeat request its filed rate (flash-serving/restore).
func TestStrataAdaptFollowsCommittedTokensAlone(t *testing.T) {
	t.Parallel()
	const layers = 2
	// the requests' committed tokens, ending inside and at an adaptation's reach
	requests := []int{150, 37, 5 * strataAdaptTokens, 3, 50}
	// hot is a layer's experts the stream routes, some on the card and most in host memory
	hot := func(layer, index int) int32 { return int32(5*index + 1 + layer) }
	const hotExperts = 2 * strataPoolRouted
	// route is the stream's committed token's slot: ten distinct hot experts a token, the hot experts changing each 40
	// tokens and returning after 200, so the adaptations go on swapping and a swap's experts go on being routed
	route := func(layer, token, slot int) int32 {
		return hot(layer, (3*token+2*slot+layer)%hotExperts+hotExperts*(token/40%5))
	}
	// rejected is a rejected draft's slot, its experts outside the hot ones, differing by run
	rejected := func(run, layer, token, slot int) int32 {
		return int32(5*((run*97+token*11+slot*29+layer*7)%100) + 3)
	}
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	// decode decodes the requests in windows of the sizes wants gives, each keeping the tokens keeps gives, as
	// generateStrataRound drives the tier
	decode := func(run int, wants, keeps []int) (strataTierRun, *strataTierTestResidency) {
		residency := newStrataTierTestResidency(t, layers)
		tierLayers := make([]strataPoolLayer, layers)
		for l := range layers {
			tierLayers[l] = residency.layers[l]
		}
		pool := testcheck.Must(newStrataRoundPool(residency.layers, cpu, strataRoundPCIeNum(strataRoundPCIeShare), nil))(t)
		tier := newStrataTier(residency.layers)
		pool.tier = tier
		seen := strataTierRun{places: make([][]string, layers)}
		swapping, window := false, 0
		for _, request := range requests {
			for asked := 0; asked < request; window++ {
				// strataLand: what an earlier request left lands, or the open swaps' copies settle
				if swapping {
					swapping = false
					testcheck.NoError(t, residency.Land())
				} else {
					testcheck.NoError(t, tier.settle(residency))
				}
				size := min(wants[window%len(wants)], request-asked)
				kept := min(keeps[window%len(keeps)], size)
				for l := range layers {
					ids := make([]int32, size*strataPoolRouted)
					for token := range size {
						for slot := range strataPoolRouted {
							if token < kept {
								ids[token*strataPoolRouted+slot] = route(l, int(tier.committed)+token, slot)
							} else {
								ids[token*strataPoolRouted+slot] = rejected(run, l, window*strataRoundMaxTokens+token, slot)
							}
						}
					}
					x := make([]float32, size*strataPoolHidden)
					sink := strataServe(t, pool, l, x, ids, make([]float32, len(ids)*strataPoolHidden))
					where := make([]string, len(ids))
					for entry := range where {
						where[entry] = "cpu"
					}
					// every entry the card computes reads a slot that holds its expert's bytes
					onCard, offCard := map[int32]bool{}, map[int32]bool{}
					for g := range sink.Counts[strataPlanGroups] {
						for _, entry := range sink.Dst[sink.Start[g]:sink.Start[g+1]] {
							e, slot := ids[entry], driver.DevicePtr(sink.Pointers[g])
							where[entry] = fmt.Sprintf("card %#x", slot)
							if holds, found := residency.holds[l][slot]; !found || holds != int(e) {
								t.Fatalf("run %d: the window after committed token %d reads layer %d's expert %d for its token %d in card slot %#x, which holds %d (%d while a copy is in flight; a slot: %t)",
									run, tier.committed, l, e, entry/strataPoolRouted, slot, holds, strataTierTestCopying, found)
							}
							onCard[e] = true
							if index := tier.moving[l*strataRoundExperts+int(e)]; index != 0 && int(e) == tier.open[index-1].Out {
								seen.outs++
							} else if index != 0 {
								seen.ins++
							}
						}
					}
					for q := range sink.Counts[strataPlanFetches] {
						for _, entry := range sink.Dst[sink.PCIeStart[q]:sink.PCIeStart[q+1]] {
							where[entry] = fmt.Sprintf("pcie %#x", sink.PCIe[q])
						}
					}
					for entry, place := range where {
						if !strings.HasPrefix(place, "card") {
							offCard[ids[entry]] = true
						}
					}
					for e := range onCard {
						if offCard[e] {
							seen.split++
						}
					}
					seen.places[l] = append(seen.places[l], where[:kept*strataPoolRouted]...)
				}
				step, due := tier.commit(make([]int32, kept), tierLayers, nil)
				if step.adapted {
					seen.adaptations = append(seen.adaptations, step.swaps)
				}
				if due {
					testcheck.NoError(t, tier.follow(step, residency))
				}
				asked += kept
			}
			open := testcheck.Must(tier.end(residency))(t)
			swapping = swapping || open
		}
		testcheck.NoError(t, residency.Land())
		seen.usage = tier.usage
		return seen, residency
	}
	wide, residency := decode(0, []int{strataRoundMaxTokens, 3, 5}, []int{4, 1, 2})
	narrow, _ := decode(1, []int{2, 1, 4}, []int{1, 1, 3})
	committed, swapping := 0, 0
	for _, request := range requests {
		committed += request
	}
	for _, swaps := range wide.adaptations {
		if len(swaps) > 0 {
			swapping++
		}
	}
	if len(wide.adaptations) != committed/strataAdaptTokens || swapping < 4 || wide.ins == 0 || wide.split == 0 || residency.refused == 0 {
		t.Fatalf("the stream's %d committed tokens adapted %d times, %d with swaps, %d refused; its windows read an expert in on the card before it landed %d times and split an expert between the card and the host %d times; want one adaptation each %d tokens, several swapping, some refused, and windows that hold a swap's move",
			committed, len(wide.adaptations), swapping, residency.refused, wide.ins, wide.split, strataAdaptTokens)
	}
	// every expert the tables end with on the card is in the slot they name
	for l, layer := range residency.layers {
		for e, onCard := range layer.onCard {
			if holds, found := residency.holds[l][layer.pointer[e]]; onCard && (!found || holds != e) {
				t.Errorf("layer %d's expert %d ends on the card in slot %#x, which holds %d", l, e, layer.pointer[e], holds)
			}
		}
	}
	if len(narrow.adaptations) != len(wide.adaptations) {
		t.Fatalf("one stream adapted %d times in wide windows and %d in narrow ones", len(wide.adaptations), len(narrow.adaptations))
	}
	for index, swaps := range wide.adaptations {
		if !slices.Equal(swaps, narrow.adaptations[index]) {
			t.Errorf("adaptation %d swaps %v in wide windows and %v in narrow ones", index, swaps, narrow.adaptations[index])
		}
	}
	if !slices.Equal(wide.usage, narrow.usage) {
		t.Errorf("the stream's route counts differ by its windows and rejected drafts")
	}
	for l := range layers {
		for entry := range wide.places[l] {
			if wide.places[l][entry] != narrow.places[l][entry] {
				t.Errorf("layer %d computes committed token %d's route %d on %s in wide windows and on %s in narrow ones",
					l, entry/strataPoolRouted, entry%strataPoolRouted, wide.places[l][entry], narrow.places[l][entry])
				break
			}
		}
	}
}

// TestAStrataSwapMovesItsExpertsAtTokens holds a swap's two moves to the tokens every window agrees on, and its copy
// to the time between them. A window that began before the adaptation, the swap unknown to it, read the expert out on
// the card for every token it held, so a window that knows the swap reads it there for those tokens too. While a window
// can read the expert out in its card slot the copy into that slot has not started, and before a window reads the
// expert in there the copy has started and been waited for.
func TestAStrataSwapMovesItsExpertsAtTokens(t *testing.T) {
	t.Parallel()
	const adapted, in, out = 3 * strataAdaptTokens, 7, 9
	slot, host := driver.DevicePtr(1<<20), driver.DevicePtr(1<<30)
	tier := newStrataTier([]strataPlanTestLayer{newStrataPlanTestLayer(t)})
	tier.committed = adapted
	tier.opened([]modeldevice.ExpertSwap{{Layer: 0, In: in, Out: out}, {Layer: 0, In: 11, Out: 12}}, []driver.DevicePtr{slot, 0})
	if len(tier.open) != 1 || tier.moving[11] != 0 || tier.moving[12] != 0 {
		t.Fatalf("a swap the residency refused is open: %+v", tier.open)
	}
	moves := 0
	for began := adapted; began <= adapted+strataAdaptTokens; began++ {
		tier.committed = int64(began)
		starts := tier.starts()
		tier.started = tier.started || starts
		settles := tier.settles()
		tier.settled = tier.settled || settles
		for row := range strataRoundMaxTokens {
			token := began + row
			outSlot, outOnCard := tier.place(0, out, row, host, false)
			inSlot, inOnCard := tier.place(0, in, row, host, false)
			if outOnCard && inOnCard || outOnCard && outSlot != slot || inOnCard && inSlot != slot || !outOnCard && outSlot != host || !inOnCard && inSlot != host {
				t.Fatalf("token %d after the adaptation at %d finds the expert out at %#x (card: %t) and the expert in at %#x (card: %t)",
					token, adapted, outSlot, outOnCard, inSlot, inOnCard)
			}
			// a window that began before the adaptation held tokens through adapted+strataRoundMaxTokens-2
			if token < adapted+strataRoundMaxTokens-1 && !outOnCard {
				t.Errorf("token %d finds the expert out off the card; a window begun at %d, before the adaptation at %d, read it there", token, adapted-1, adapted)
			}
			if outOnCard && tier.started {
				t.Errorf("the window begun at %d reads the expert out in its slot for token %d after the copy into it started", began, token)
			}
			if inOnCard && !(tier.started && tier.settled) {
				t.Errorf("the window begun at %d reads the expert in on the card for token %d, its copy started: %t, waited for: %t", began, token, tier.started, tier.settled)
			}
			if inOnCard {
				moves++
			}
		}
	}
	if !tier.started || !tier.settled || moves == 0 {
		t.Errorf("by the next adaptation the swap's copy started: %t, was waited for: %t, and %d tokens found the expert in on the card", tier.started, tier.settled, moves)
	}
	if _, onCard := tier.place(0, in, 0, host, false); !onCard {
		t.Errorf("the expert in is off the card at the next adaptation's token")
	}
}

// TestStrataTierShareIsFixed holds the round's PCIe share to a constant: a runner without a card chooses it, so no
// probe of the link can move it, and it sits inside a split of every token's misses, so a link a 256th faster or
// slower, as the loads measured it, would split them alike. Strata's share followed a timed copy at each open, and a
// copy that failed made it 0.55.
func TestStrataTierShareIsFixed(t *testing.T) {
	t.Parallel()
	pcieNum := heldRunner{Runner: &Runner{}}.strataPCIeNum()
	if pcieNum != strataRoundPCIeNum(strataRoundPCIeShare) || pcieNum == strataRoundPCIeNum(strataRoundNativeShare) {
		t.Fatalf("a runner without a card shares %d/256 of its misses over the link, want the link's fixed %d/256",
			pcieNum, strataRoundPCIeNum(strataRoundPCIeShare))
	}
	split := func(misses, num int) int { return misses * num >> strataPoolShareShift }
	for misses := 1; misses <= strataPoolRouted; misses++ {
		if split(misses, pcieNum-1) != split(misses, pcieNum) || split(misses, pcieNum+1) != split(misses, pcieNum) {
			t.Errorf("a token's %d misses split differently a 256th either side of the share's %d/256", misses, pcieNum)
		}
	}
}
