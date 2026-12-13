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

// strataTierTestLayer is a routed layer whose experts the tier's swaps move: an expert on the card where onCard holds it.
type strataTierTestLayer struct {
	strataPlanTestLayer
	onCard []bool
}

func (l strataTierTestLayer) Blob(expert int) (driver.DevicePtr, bool) {
	return driver.DevicePtr(1<<20 + expert), l.onCard[expert]
}

func (l strataTierTestLayer) Host(expert int, parts [][]byte) [][]byte {
	if l.onCard[expert] {
		return parts
	}
	return append(parts, l.gateUp, l.gateUp, l.down)
}

// strataTierRun is what a decode of the committed stream showed the tier: each adaptation's committed token, the counts
// it read and the swaps it chose, the counts at the end, and where each layer computed its committed tokens' routes.
type strataTierRun struct {
	adaptations []strataTierAdaptation
	usage       []float32
	places      [][]string
}

type strataTierAdaptation struct {
	committed int64
	usage     []float32
	swaps     []modeldevice.ExpertSwap
}

// TestStrataAdaptFollowsCommittedTokensAlone holds the adaptive tier to the committed tokens: two decodes of the same
// committed stream, cut into different windows and verifying different rejected drafts, as two machines' draft
// policies cut one greedy request by their round times, count the same routes, adapt at the same committed tokens to
// the same swaps, and compute each committed token's routes in the same places. Strata's tier counted every verified
// row, rejected drafts too, and adapted every 4 windows, so the swaps, and where a later token's experts were
// computed, followed the clock.
func TestStrataAdaptFollowsCommittedTokensAlone(t *testing.T) {
	t.Parallel()
	const layers = 2
	committed := 3 * strataAdaptTokens
	// hot is a layer's experts the stream routes, some on the card and most in host memory
	hot := func(layer, index int) int32 { return int32(5*index + 1 + layer) }
	const hotExperts = 2 * strataPoolRouted
	// route is the stream's committed token's slot: ten distinct hot experts a token
	route := func(layer, token, slot int) int32 { return hot(layer, (3*token+2*slot+layer)%hotExperts) }
	// rejected is a rejected draft's slot, its experts outside the hot ones, differing by run
	rejected := func(run, layer, token, slot int) int32 {
		return int32((run*97 + token*11 + slot*29 + layer*7 + 200) % strataRoundExperts)
	}
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	plan := newStrataPlanTestLayer(t)
	// decode decodes the stream in windows of the sizes wants gives, each keeping the tokens keeps gives
	decode := func(run int, wants, keeps []int) strataTierRun {
		tierLayers := make([]strataPoolLayer, layers)
		cards := make([]strataTierTestLayer, layers)
		for l := range layers {
			cards[l] = strataTierTestLayer{plan, make([]bool, strataRoundExperts)}
			for e := range strataRoundExperts {
				cards[l].onCard[e] = e%3 == 0
			}
			tierLayers[l] = cards[l]
		}
		pool := testcheck.Must(newStrataRoundPool(cards, cpu, strataRoundPCIeNum(strataRoundPCIeShare), nil))(t)
		tier := newStrataTier(cards)
		pool.tier = tier
		seen := strataTierRun{places: make([][]string, layers)}
		for window := 0; int(tier.committed) < committed; window++ {
			size := min(wants[window%len(wants)], tier.room())
			kept := min(keeps[window%len(keeps)], size, committed-int(tier.committed))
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
				seen.places[l] = append(seen.places[l], strataServePlaces(t, pool, l, ids)[:kept*strataPoolRouted]...)
			}
			if !tier.commit(kept) {
				continue
			}
			counts := slices.Clone(tier.usage)
			swaps := tier.adapt(tierLayers)
			seen.adaptations = append(seen.adaptations, strataTierAdaptation{tier.committed, counts, swaps})
			// the swaps land before the next window
			for _, swap := range swaps {
				cards[swap.Layer].onCard[swap.In], cards[swap.Layer].onCard[swap.Out] = true, false
			}
		}
		seen.usage = tier.usage
		return seen
	}
	wide := decode(0, []int{strataRoundMaxTokens, 3, 5}, []int{4, 1, 2})
	narrow := decode(1, []int{2, 1, 4}, []int{1, 1, 3})
	if len(wide.adaptations) != committed/strataAdaptTokens || !slices.ContainsFunc(wide.adaptations, func(a strataTierAdaptation) bool {
		return len(a.swaps) > 0
	}) {
		t.Fatalf("the stream's %d committed tokens adapted %d times with swaps %v, want one adaptation each %d tokens, some swapping",
			committed, len(wide.adaptations), wide.adaptations, strataAdaptTokens)
	}
	if len(narrow.adaptations) != len(wide.adaptations) {
		t.Fatalf("one stream adapted %d times in wide windows and %d in narrow ones", len(wide.adaptations), len(narrow.adaptations))
	}
	for index, w := range wide.adaptations {
		n := narrow.adaptations[index]
		if w.committed != n.committed || !slices.Equal(w.usage, n.usage) || !slices.Equal(w.swaps, n.swaps) {
			t.Errorf("adaptation %d: at committed token %d with swaps %v in wide windows, at %d with swaps %v in narrow ones (same counts: %v)",
				index, w.committed, w.swaps, n.committed, n.swaps, slices.Equal(w.usage, n.usage))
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
