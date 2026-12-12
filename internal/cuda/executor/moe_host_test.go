package executor

import (
	"slices"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// routedExperts is an expert owner a group's plan reads only as present: planHostExperts reads the group's sources and
// host bytes from the blas state.
type routedExperts struct{ ExpertBanks }

// TestAPromptGroupsHostExpertsFollowItsRoutesAlone: which of a prompt group's experts in host memory the CPU computes,
// and which the card computes after a copy, is a function of the group's routes alone, for the two compute an expert to
// different bits: the CPU takes every expert wholly in host memory of at most hostExpertSlotsMost slots, the card the
// rest, and two executors plan the same group alike. A limit measured at each load (MachineCosts) came out 13, 14 or 15
// slots on one machine, and a greedy request on Flash-Next decoded to one of three texts by the load it met
// (strata-output-repeatable).
func TestAPromptGroupsHostExpertsFollowItsRoutesAlone(t *testing.T) {
	t.Parallel()
	const topK = 2
	// Flash-Next's widths and one of its layers' formats.
	g := moeMatrixGeometry{hidden: 2560, intermediate: 640}
	banks := []*tensor.Tensor{{Type: dtype.IQ4XS}, {Type: dtype.IQ4XS}, {Type: dtype.IQ4NL}}
	a := tensor.MoEAttributes{Gated: true, Activation: tensor.MoEActivationSiLU, TopK: topK}
	// Expert e is routed e slots (the last two past the limit), every one in host memory but the card's: a host
	// expert of each count from one to past the limit, a card expert under it, an expert with one bank on the card,
	// and an expert no slot routes to.
	slots := make([]uint32, 0, hostExpertSlotsMost+2)
	for count := range uint32(hostExpertSlotsMost + 2) {
		slots = append(slots, count)
	}
	const onCard, partly = 3, 5
	g.experts = uint64(len(slots))
	plan := func() (hostExperts, bool) {
		b := &blasState{moeOffsets: make([]uint32, len(slots)+1), moeHosted: make([][]byte, len(banks)*len(slots))}
		for expert, count := range slots {
			b.moeOffsets[expert+1] = b.moeOffsets[expert] + count
			for bank := range banks {
				if expert != onCard && (expert != partly || bank != 1) {
					b.moeHosted[bank*len(slots)+expert] = []byte{1}
				}
			}
		}
		count := b.moeOffsets[len(slots)] / topK
		b.stagingBytes = g.stagingBytes(count, topK)
		return b.planHostExperts(a, banks, g, count, false, routedExperts{})
	}
	got, ok := plan()
	if !ok {
		t.Fatal("no expert was planned for the CPU")
	}
	var want []uint32
	var wantSlots uint32
	for expert, count := range slots {
		if count > 0 && count <= hostExpertSlotsMost && expert != onCard && expert != partly {
			want, wantSlots = append(want, uint32(expert)), wantSlots+count
		}
	}
	if !slices.Equal(got.experts, want) || got.slots != wantSlots {
		t.Fatalf("the CPU takes experts %v of %d slots, want %v of %d", got.experts, got.slots, want, wantSlots)
	}
	for expert := range slots {
		if got.onCPU[expert] != slices.Contains(want, uint32(expert)) {
			t.Fatalf("expert %d on the CPU is %v", expert, got.onCPU[expert])
		}
	}
	if again, _ := plan(); !slices.Equal(again.experts, got.experts) || again.slots != got.slots {
		t.Fatalf("a second executor's CPU takes experts %v, the first's %v", again.experts, got.experts)
	}
}
