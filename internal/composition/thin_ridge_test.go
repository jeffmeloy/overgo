package composition

import (
	"math"
	"testing"

	"overgo/internal/testcheck"
)

// TestThinRidgeMatchesAffineMoments compares predictions on and off a rank-deficient source span.
func TestThinRidgeMatchesAffineMoments(t *testing.T) {
	t.Parallel()
	x, y := bridgeRows()
	x, y = x[:5], y[:5]
	g := crossProduct(x, x, ones(len(x)), weightedCenter(x, ones(len(x))), weightedCenter(x, ones(len(x))))
	for i, row := range x {
		x[i] = []float64{row[0], row[1], row[0], 1, row[1], 0, 0}
	}
	f := testcheck.Must(FitThinRidge(x, y))(t)
	if len(f.Values) != 2 {
		t.Fatalf("rank %d", len(f.Values))
	}
	tol := solveTolerance(condition(g)*centering(x, f.SourceCenter), len(x), len(f.SourceCenter))
	for _, ridge := range []float64{0, f.Mean, 3} {
		full := affineFit(t, x, y, nil, FitSpec{Ridge: ridge})
		for _, row := range append(x, []float64{2, -1, 3, 2, 0, 1, 6}) {
			want := product([][]float64{row}, full.Map)[0]
			for i := range want {
				want[i] += full.Bias[i]
			}
			got := testcheck.Must(f.Predict(row, ridge))(t)
			closeMatrix(t, "row Gram ridge", [][]float64{got}, [][]float64{want}, tol)
		}
	}
	for _, bad := range [][][]float64{nil, x[1:], make([][]float64, len(x))} {
		if _, err := FitThinRidge(bad, y); err == nil {
			t.Fatal("invalid rows")
		}
	}
	x[0][0] = math.NaN()
	if _, err := FitThinRidge(x, y); err == nil {
		t.Fatal("nonfinite source")
	}
}
