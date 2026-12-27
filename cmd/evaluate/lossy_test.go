package main

import (
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestLossyDeltaAgainstRepeat(t *testing.T) {
	t.Parallel()
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindDatasetShard, []byte("example")))(t)
	targets := []tokenizer.TokenID{1, 0}
	a := []float32{0, 1, 2, 0}
	var d lossyDelta
	testcheck.NoError(t, d.observe(id, targets, 2, a, a))
	if d.Positions != 2 || d.Agreed != 2 || d.MeanKL != 0 || d.MeanNLLChange != 0 || d.FirstDifference != nil {
		t.Fatal(d)
	}
	b := []float32{0, 1, 0, 2}
	testcheck.NoError(t, d.observe(id, targets, 2, a, b))
	first := greedyDifference{id, 2, 0, 1, 2}
	if d.Positions != 4 || d.Agreed != 3 || d.FirstDifference == nil || *d.FirstDifference != first || d.MeanNLLChange != 0.5 || math.Abs(d.MeanKL-math.Tanh(1)/2) > roundoff.F64Epsilon {
		t.Fatalf("one changed position in four: %+v", d)
	}
	for _, bad := range [][]float32{b[:3], {0, 1, 0, float32(math.NaN())}} {
		if err := d.observe(id, targets, 2, a, bad); err == nil {
			t.Fatalf("accepted invalid logits %v", bad)
		}
	}
}
