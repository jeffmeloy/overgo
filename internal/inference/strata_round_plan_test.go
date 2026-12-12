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
	bank := func(format dtype.Type, rows, width uint64) []byte {
		return make([]byte, testcheck.Must(format.StorageBytes(rows*width, width))(t))
	}
	layer := strataPlanTestLayer{
		gateUp: bank(dtype.IQ4XS, strataPoolIntermediate, strataPoolHidden),
		down:   bank(dtype.IQ4NL, strataPoolHidden, strataPoolIntermediate),
	}
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	pool := testcheck.Must(newStrataRoundPool([]strataPlanTestLayer{layer}, cpu, strataRoundPCIeNum(strataRoundPCIeShare), nil))(t)
	// plan reads where each route of the request is computed when it is decoded in windows of size tokens.
	plan := func(size int) []string {
		places := make([]string, 0, len(ids))
		for from := 0; from < request; from += size {
			tokens := min(size, request-from)
			window := ids[from*strataPoolRouted : (from+tokens)*strataPoolRouted]
			capacity := strataRoundMaxTokens * strataPoolRouted
			sink := &executor.StrataRoundPlan{
				Counts: make([]int32, strataPlanFetches+1), Start: make([]int32, capacity+1), Dst: make([]int32, capacity), Tok: make([]int32, capacity),
				PCIeStart: make([]int32, capacity+1), Pointers: make([]uint64, capacity), PCIe: make([]uint64, capacity),
				Cap: int64(capacity), StagingCap: strataPoolMaxEntries, Publish: func() {}, Fetch: func(int) {},
			}
			x := make([]float32, tokens*strataPoolHidden)
			for index := range x {
				x[index] = float32(index%7) - 3
			}
			out := make([]float32, len(window)*strataPoolHidden)
			testcheck.NoError(t, pool.ServeLayer(0, x, window, tokens, sink, out))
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
			places = append(places, where...)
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
