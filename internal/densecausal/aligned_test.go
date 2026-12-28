package densecausal

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestMaskedResumeAcrossVariableWindows(t *testing.T) {
	t.Parallel()
	batches := [][]int{maskedTokens[:5], maskedTokens, maskedTokens[:6]}
	flags := [][]bool{maskedTrained[:5], maskedTrained, maskedTrained[:6]}
	whole, resumed := tinyMuonModel(t), tinyMuonModel(t)
	rate := derivedTestLearningRate(t, whole)
	want, _, err := whole.TrainWith(batches, rate, 0.9, nil, nil, TrainOptions{Trained: flags})
	testcheck.NoError(t, err)
	first, state, err := resumed.TrainWith(batches[:1], rate, 0.9, nil, nil, TrainOptions{Trained: flags[:1]})
	testcheck.NoError(t, err)
	later, _, err := resumed.TrainWith(batches[1:], rate, 0.9, &state, nil, TrainOptions{Trained: flags[1:]})
	testcheck.NoError(t, err)
	if !slices.Equal(want, append(first, later...)) {
		t.Fatal("loss changed after resume")
	}
	for name, w := range whole.Weights {
		if !slices.Equal(w, resumed.Weights[name]) {
			t.Fatalf("resumed weights differ for %q", name)
		}
	}
}
