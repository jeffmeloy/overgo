package hostmath

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestSelectedLogProbIntoMatchesMaterialized(t *testing.T) {
	const rows, input, output = 2, 3, 4
	x := []float32{0.5, -1, 2, 1.5, 0.25, -0.5}
	weight := []float32{1, 0, -1, 0.5, 1, 0, -0.5, 0.25, 1, 1, -1, 0.5}
	bias := []float32{0.25, -0.5, 0.75, 0}
	targets := []int{2, 0}
	selected := []bool{true, true}
	got := make([]float64, rows)
	testcheck.NoError(t, SelectedLogProbInto(got, x, weight, bias, targets, selected, rows, input, output, make([]float32, input)))
	logits := make([]float32, rows*output)
	Linear(logits, x, weight, rows, input, output)
	for row := range rows {
		AddBias(logits[row*output:(row+1)*output], bias)
		SoftmaxInPlace(logits[row*output : (row+1)*output])
		want := math.Log(float64(logits[row*output+targets[row]]))
		// Both paths round each logit into float32 (its dot stored, the bias added: two roundings on its terms); an
		// absolute error in the logits moves a log probability by at most twice the largest. The materialized path
		// then stores the exponential and the probability (two roundings, relative: absolute in the log). The
		// float64 dots, log-sum-exp and log on both sides.
		var logitMagnitude float64
		for column := range output {
			var terms float64
			for inner := range input {
				terms += math.Abs(float64(x[row*input+inner]) * float64(weight[column*input+inner]))
			}
			logitMagnitude = max(logitMagnitude, terms+math.Abs(float64(bias[column])))
		}
		testcheck.RequireRounded(t, "log probability", got[row:row+1], []float64{want}, 2*2+2, 2*(input+output+4), 1+2*logitMagnitude)
	}
}

func TestSelectedLogProbBackwardFiniteDifference(t *testing.T) {
	const rows, input, output = 1, 2, 3
	x := []float32{0.75, -0.25}
	weight := []float32{0.5, 1, -1, 0.25, 0.75, -0.5}
	targets := []int{1}
	selected := []bool{true}
	dX := make([]float32, len(x))
	dWeight := make([]float32, len(weight))
	testcheck.NoError(t, SelectedLogProbBackward(dX, dWeight, nil, x, weight, nil, targets, selected, []float64{1}, rows, input, output, make([]float32, output), false))
	dXOnly := make([]float32, len(x))
	testcheck.NoError(t, SelectedLogProbBackward(dXOnly, nil, nil, x, weight, nil, targets, selected, []float64{1}, rows, input, output, make([]float32, output), false))
	if !slices.Equal(dXOnly, dX) {
		t.Fatalf("activation-only gradient=%v want=%v", dXOnly, dX)
	}
	// The selected log probability sums input products per logit in float32 (input+1 roundings with the store) on the
	// largest logit's terms, then takes the log-sum-exp over output logits in float64; dWeight is (p-onehot)*x stored
	// in float32, its softmax's output+3 roundings on max|x|.
	var logitMagnitude float64
	for column := range output {
		var terms float64
		for i := range input {
			terms += math.Abs(float64(x[i]) * float64(weight[column*input+i]))
		}
		logitMagnitude = max(logitMagnitude, terms)
	}
	loss := func() float64 {
		got := make([]float64, rows)
		testcheck.NoError(t, SelectedLogProbInto(got, x, weight, nil, targets, selected, rows, input, output, make([]float32, output)))
		return got[0]
	}
	testcheck.RequireGradient(t, "dWeight", loss, weight, dWeight, 1.0/8,
		testcheck.MixedRoundingBound(2*(input+1), output+4, 1+2*logitMagnitude), testcheck.MixedRoundingBound(output+3, 0, 2*absoluteMax(x)))
}

func TestSelectedLogProbRejectsInvalidContract(t *testing.T) {
	if err := SelectedLogProbInto(make([]float64, 1), []float32{1}, []float32{1}, nil, []int{1}, []bool{true}, 1, 1, 1, []float32{0}); err == nil {
		t.Fatal("accepted target beyond projection")
	}
	if err := SelectedLogProbInto(make([]float64, 1), []float32{1}, []float32{1}, nil, []int{0}, []bool{true}, 1, 1, 1, nil); err == nil {
		t.Fatal("accepted absent workspace")
	}
}
