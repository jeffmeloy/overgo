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
	f := testcheck.Must(FitThinRidge(x, y, nil))(t)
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
		if _, err := FitThinRidge(bad, y, nil); err == nil {
			t.Fatal("invalid rows")
		}
	}
	x[0][0] = math.NaN()
	if _, err := FitThinRidge(x, y, nil); err == nil {
		t.Fatal("nonfinite source")
	}
}

// TestThinControlsMatchWeightedAndOrthogonalReferences compares the supported
// factors with the independent full moment solutions on a rectangular map.
func TestThinControlsMatchWeightedAndOrthogonalReferences(t *testing.T) {
	t.Parallel()
	x, y := bridgeRows()
	y[5][0] += 40
	for i, row := range x {
		x[i] = []float64{row[0], row[1], row[0], 1}
	}
	base := testcheck.Must(FitThinRidge(x, y, nil))(t)
	m := testcheck.Must(NewAffineMoments(len(x[0]), len(y[0])))(t)
	for i := range x {
		testcheck.NoError(t, m.Add(x[i], y[i], 1))
	}
	orthogonal := testcheck.Must(scaledProcrustes(testcheck.Must(m.operands())(t), true))(t)
	thin := testcheck.Must(base.Procrustes())(t)
	prior := affineFit(t, x, y, nil, FitSpec{Ridge: 0.01 * base.Mean})
	var residual, energy []float64
	for i, row := range x {
		p := predict(prior, row)
		residual = append(residual, math.Hypot(p[0]-y[i][0], p[1]-y[i][1]))
		var norm float64
		for j, v := range row {
			norm += math.Pow(v-prior.SourceCenter[j], 2)
		}
		energy = append(energy, norm)
	}
	w := robustWeights(prior, x, y, median(residual), median(energy))
	robust := testcheck.Must(base.RobustRidge(x, y))(t)
	full := affineFit(t, x, y, w, FitSpec{Ridge: robust.Mean})
	// The supported plane has two axes, one repeated. Use its Gram to
	// measure the conditioning of the reference comparison.
	plane, _ := bridgeRows()
	unit := ones(len(x))
	center := weightedCenter(plane, unit)
	tol := solveTolerance(condition(crossProduct(plane, plane, unit, center, center))*centering(x, base.SourceCenter), len(x), len(x[0]))
	closeMatrix(t, "scale", [][]float64{{thin.Scale}}, [][]float64{{orthogonal.Scale}}, tol)
	if len(thin.Values) != orthogonal.Rank || len(robust.Values) != full.SupportedRank {
		t.Fatalf("unsupported directions: %v, %v", thin.Values, robust.Values)
	}
	for _, row := range append(x, []float64{1, 0, -1, 100}) {
		closeMatrix(t, "orthogonal", [][]float64{testcheck.Must(thin.Predict(row, 0))(t)}, [][]float64{predict(orthogonal, row)}, tol)
		closeMatrix(t, "robust", [][]float64{testcheck.Must(robust.Predict(row, robust.Mean))(t)}, [][]float64{predict(full, row)}, tol)
	}
	for _, weights := range [][]float64{w[1:], make([]float64, len(x))} {
		if _, err := FitThinRidge(x, y, weights); err == nil {
			t.Fatal("accepted incomplete weights")
		}
	}
	// A supported source with zero cross product has no scale to fit.
	zero := testcheck.Must(FitThinRidge([][]float64{{-1}, {1}, {-1}, {1}}, [][]float64{{1}, {1}, {-1}, {-1}}, nil))(t)
	if _, err := zero.Procrustes(); err == nil {
		t.Fatal("invented a rotation at zero covariance")
	}
}

// TestValueBasisSeparatesNativeRetentionFromDonorRecovery checks both
// projections against a translated orthogonal plane and an unseen axis.
func TestValueBasisSeparatesNativeRetentionFromDonorRecovery(t *testing.T) {
	t.Parallel()
	fit := [][]float64{{10, 1, 2}, {4, -7, 2}, {5, -1.5, 2}, {9, -4.5, 2}}
	basis := testcheck.Must(FitThinRidge(fit, fit, nil))(t)
	project, ok := any(basis).(interface {
		ValueErrors(native, prediction []float64) ([]float64, error)
	})
	if !ok {
		t.Fatal("the native fit cannot measure reconstruction independently of donor prediction")
	}
	// The native displacement is (3,4,0) + (-4,3,0) + (0,0,2).
	// Perfect prediction of supported axes cannot recover the last one.
	target := []float64{6, 4, 4}
	for _, tc := range []struct{ prediction, squared []float64 }{
		{target, []float64{54, 29, 4}},
		{[]float64{8, 2.5, -50}, []float64{54, 29, 10.25}},
		{[]float64{4, -7, 2}, []float64{54, 129, 129}},
		{basis.SourceCenter, []float64{54, 54, 54}},
	} {
		got := testcheck.Must(project.ValueErrors(target, tc.prediction))(t)
		closeMatrix(t, "prefix error", [][]float64{got}, [][]float64{tc.squared}, solveTolerance(4, len(fit), len(target)))
	}
	for _, bad := range [][]float64{nil, {0, 0}, {0, math.NaN(), 0}} {
		if _, err := project.ValueErrors(target, bad); err == nil {
			t.Fatal("accepted invalid prediction")
		}
		if _, err := project.ValueErrors(bad, target); err == nil {
			t.Fatal("accepted invalid native value")
		}
	}
}
