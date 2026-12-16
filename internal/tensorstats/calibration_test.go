package tensorstats

import "testing"

// TestQuantileInterpolation records where the generic quantile differs
// from the nearest-rank and middle-pair rules in combine_sharegpt.
func TestQuantileInterpolation(t *testing.T) {
	t.Parallel()
	// media/alignment.py quantile_threshold and slop/topics.py quantile take the k-th smallest, k = ceil(f n): of
	// [1 2 3 4] at one half, 2. Quantile interpolates between order statistics: 2.5.
	if got := Quantile([]float64{1, 2, 3, 4}, 0.5); got != 2.5 {
		t.Errorf("Quantile([1 2 3 4], 0.5) = %v, want 2.5, which the reference's nearest-rank 2 is not", got)
	}
	// numpy's median (dedup/related.py's scale) is the mean of the middle two, (a + b)/2; Quantile at one half is
	// a + (b - a)/2, which differs from it in the last place: of [0.1 0.7], 0.4 against 0.39999999999999997.
	middle := []float64{0.1, 0.7}
	if got, numpy := Quantile(middle, 0.5), (middle[0]+middle[1])/2; got != 0.4 || numpy == got {
		t.Errorf("Quantile([0.1 0.7], 0.5) = %v against numpy's %v, want 0.4 and a difference", got, numpy)
	}
}
