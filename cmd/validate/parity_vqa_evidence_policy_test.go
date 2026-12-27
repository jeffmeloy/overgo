package main

import (
	"math"
	"testing"

	"overgo/internal/parity"
)

func TestCampaignEvidenceCoversTypedContracts(t *testing.T) {
	t.Parallel()
	if len(campaignEvidence().Acceptance) != len(acceptanceClasses) || len(campaignEvidence().Measurement) != len(measurementStages) {
		t.Fatalf("evidence coverage = %d acceptance, %d measurement", len(campaignEvidence().Acceptance), len(campaignEvidence().Measurement))
	}
	for _, class := range acceptanceClasses {
		_ = acceptance(class)
	}
	for _, stage := range measurementStages {
		_ = measurement(stage)
	}
}

func TestProbeValuesCheckUsesEvidenceContract(t *testing.T) {
	t.Parallel()
	contract := acceptance(acceptNorm)
	reference := []float64{1}
	limit := contract.Absolute + contract.Relative*reference[0]
	if _, err := probeValuesCheck("accepted", []float32{float32(reference[0] + limit/2)}, reference, acceptNorm); err != nil {
		t.Fatal(err)
	}
	if _, err := probeValuesCheck("refused", []float32{float32(reference[0] + 2*limit)}, reference, acceptNorm); err == nil {
		t.Fatal("probe outside evidence contract accepted")
	}
}

// TestEveryProbeMeetsItsOwnLimit pairs each difference with its own
// reference magnitude, even when a larger absolute error is acceptable.
func TestEveryProbeMeetsItsOwnLimit(t *testing.T) {
	t.Parallel()
	c := acceptance(acceptNorm)
	large := 4 * c.Absolute / c.Relative
	near := float32(large + 3*c.Absolute)
	miss := float32(2 * c.Absolute)
	for _, p := range []struct {
		got  []float32
		want []float64
	}{
		{[]float32{near, miss}, []float64{large, 0}},
		{[]float32{miss, near}, []float64{0, large}},
		{[]float32{float32(math.NaN())}, []float64{0}},
		{[]float32{0}, []float64{math.NaN()}},
		{[]float32{0}, []float64{math.Inf(-1)}},
		{[]float32{float32(math.Inf(1))}, []float64{math.Inf(1)}},
		{nil, nil}, {nil, []float64{0}}, {[]float32{0}, nil},
	} {
		if _, err := probeValuesCheck("normalization", p.got, p.want, acceptNorm); err == nil {
			t.Errorf("accepted %v against %v", p.got, p.want)
		}
	}
	ref := parity.Tensor{Shape: []int{2}, ProbeIndex: []int{1, 0}, ProbeValue: []float64{-large, 0}}
	if _, err := probeCheck("reordered", []float32{0, -near}, ref, acceptNorm); err != nil {
		t.Fatal(err)
	}
	if _, err := probeCheck("reordered", []float32{miss, -near}, ref, acceptNorm); err == nil {
		t.Error("a valid probe hid an invalid one")
	}
	if _, err := probeCheck("too long", []float32{0, -near, 0}, ref, acceptNorm); err == nil {
		t.Error("accepted the wrong tensor size with valid sampled positions")
	}

	// Each implementation must match the complete sparse and ranked
	// reference, including a runner-up that cannot change the top token.
	type terminal interface {
		compareTerminal([]float32, []float32, int) (float64, error)
	}
	logits := logitsGolden{Shape: []int{3}, ProbeIndex: []int{0}, ProbeValue: []float64{-1}, TopIndex: []int{1, 2}, TopValue: []float64{1, 0}}
	compare, ok := any(logits).(terminal)
	if !ok {
		t.Fatal("missing paired terminal comparison")
	}
	good := []float32{-1, 1, 0}
	if delta, err := compare.compareTerminal(good, good, len(good)); err != nil || delta != 0 {
		t.Fatal("exact reference failed", delta, err)
	}
	for _, bad := range [][]float32{nil, good[:2], {-1, 1, -1}, {float32(math.NaN()), 1, 0}} {
		for _, pair := range [][2][]float32{{good, bad}, {bad, good}, {bad, bad}} {
			if _, err := compare.compareTerminal(pair[0], pair[1], len(good)); err == nil {
				t.Errorf("accepted terminal pair %v", pair)
			}
		}
	}
}

func TestMeasureUsesEvidenceBudget(t *testing.T) {
	t.Parallel()
	budget := measurement(measureTerminal)
	runs := 0
	if _, err := measure(budget, func() error { runs++; return nil }); err != nil {
		t.Fatal(err)
	}
	if want := budget.Warmup + budget.Samples; runs != want {
		t.Fatalf("runs = %d, want %d", runs, want)
	}
}
