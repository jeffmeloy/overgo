package composition

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

// The candidates below have no command caller yet and stay beside their test: planokeys-pilot/select compares the
// scaled Procrustes and robust fits with ridge on matched development records, and weight-space-pilot/compile fits the
// uncentered residual of a projection under a rank and a protected span. Each moves to production with that caller.

// procrustesSolver is the scaled rectangular Procrustes solve: the thin SVD of the cross-product on the supported
// source span, from the eigendecomposition of its row Gram.
const procrustesSolver FitSolver = "scaled-procrustes/jacobi-svd"

// residualOperands are the uncentered operands of a residual fit: a projection's inputs and the residual its fixed
// base leaves, fitted with no bias slot.
func residualOperands(moments PairedMoments) fitOperands {
	gram := moments.fullGram()
	scale := 0.0
	for index := range gram {
		scale = max(scale, gram[index][index])
	}
	return fitOperands{gram: gram, moment: moments.Moment, energy: moments.TargetEnergy, scale: scale}
}

// scaledProcrustes fits the partial isometry R = U Yᵀ of the thin SVD C = U Σ Yᵀ of the cross-product on the source
// span the capture supports, its singular directions above their rounding floor; scaled, the map carries the global
// scale tr(Σ)/tr(Rᵀ G R) that best fits the rows, and unscaled it is the bare isometry.
func scaledProcrustes(operands fitOperands, scaled bool) (LinearFit, error) {
	values, vectors, err := supportedSpan(operands.gram, operands.scale)
	if err != nil {
		return LinearFit{}, err
	}
	sourceWidth, targetWidth := len(operands.gram), len(operands.moment[0])
	supported := make([][]float64, sourceWidth)
	for row := range supported {
		supported[row] = make([]float64, targetWidth)
	}
	for _, vector := range vectors {
		for column := range targetWidth {
			along := 0.0
			for row, weight := range vector {
				along += weight * operands.moment[row][column]
			}
			for row, weight := range vector {
				supported[row][column] += weight * along
			}
		}
	}
	rowGram := make([][]float64, sourceWidth)
	for i := range rowGram {
		rowGram[i] = make([]float64, sourceWidth)
		for j := range rowGram[i] {
			rowGram[i][j] = dot(supported[i], supported[j])
		}
	}
	squared, left, err := eigen(rowGram)
	if err != nil {
		return LinearFit{}, err
	}
	fitted := LinearFit{
		Solver: procrustesSolver, Centered: operands.sourceCenter != nil,
		SourceCenter: operands.sourceCenter, TargetCenter: operands.targetCenter,
		SupportedRank: len(values), Scale: 1, Map: make([][]float64, sourceWidth),
	}
	for row := range fitted.Map {
		fitted.Map[row] = make([]float64, targetWidth)
	}
	singularSum := 0.0
	for direction, vector := range left {
		if squared[direction] <= roundingFloor(squared[0], sourceWidth) {
			break
		}
		fitted.Rank++
		singular := math.Sqrt(squared[direction])
		singularSum += singular
		// y = Cᵀu/σ, and R gains u yᵀ.
		for column := range targetWidth {
			along := 0.0
			for row, weight := range vector {
				along += weight * supported[row][column]
			}
			for row, weight := range vector {
				fitted.Map[row][column] += weight * along / singular
			}
		}
	}
	if scaled {
		quadratic := 0.0
		for i, row := range fitted.Map {
			for column, value := range row {
				for j, gram := range operands.gram[i] {
					quadratic += value * gram * fitted.Map[j][column]
				}
			}
		}
		fitted.Scale = singularSum / quadratic
	}
	operands.finish(&fitted)
	return fitted, nil
}

// robustWeights are the weights of one Huber reweighting with a leverage cap, both declared by the caller in final
// weight units: a pair whose residual norm under the fit exceeds the cutoff is weighted down to the cutoff over that
// norm, and no pair's weighted contribution w·‖x − center‖² to the source Gram exceeds the cap.
func robustWeights(fitted LinearFit, source, target [][]float64, cutoff, leverageCap float64) []float64 {
	weights := make([]float64, len(source))
	for index := range source {
		predicted := predict(fitted, source[index])
		residual, leverage := 0.0, 0.0
		for column, value := range target[index] {
			residual += (value - predicted[column]) * (value - predicted[column])
		}
		for column, value := range source[index] {
			leverage += (value - fitted.SourceCenter[column]) * (value - fitted.SourceCenter[column])
		}
		weights[index] = 1
		if norm := math.Sqrt(residual); norm > cutoff {
			weights[index] = cutoff / norm
		}
		if weights[index]*leverage > leverageCap {
			weights[index] = leverageCap / leverage
		}
	}
	return weights
}

// predict is the target a fit gives a source row.
func predict(fitted LinearFit, source []float64) []float64 {
	result := make([]float64, len(fitted.Map[0]))
	copy(result, fitted.Bias)
	for row, value := range source {
		for column, weight := range fitted.Map[row] {
			result[column] += fitted.Scale * value * weight
		}
	}
	return result
}

// affineFit streams weighted rows into affine moments and fits them under the spec.
func affineFit(t *testing.T, source, target [][]float64, weights []float64, spec FitSpec) LinearFit {
	t.Helper()
	moments := testcheck.Must(NewAffineMoments(len(source[0]), len(target[0])))(t)
	for index := range source {
		weight := 1.0
		if weights != nil {
			weight = weights[index]
		}
		testcheck.NoError(t, moments.Add(source[index], target[index], weight))
	}
	return testcheck.Must(moments.Fit(spec))(t)
}

// The references below are closed forms on matrices of two columns, computed in float64 from the rows themselves and
// none of the solver's code: two-pass weighted centers, the 2×2 inverse, the 2×2 Cholesky factor and the leading
// eigenvector of a 2×2 symmetric matrix.

func weightedCenter(rows [][]float64, weights []float64) []float64 {
	center, total := make([]float64, len(rows[0])), 0.0
	for index, row := range rows {
		total += weights[index]
		for column, value := range row {
			center[column] += weights[index] * value
		}
	}
	for column := range center {
		center[column] /= total
	}
	return center
}

// crossProduct is Σ w (a − ā)ᵀ(b − b̄) over the rows.
func crossProduct(left, right [][]float64, weights []float64, leftCenter, rightCenter []float64) [][]float64 {
	result := make([][]float64, len(left[0]))
	for i := range result {
		result[i] = make([]float64, len(right[0]))
		for j := range result[i] {
			for index := range left {
				result[i][j] += weights[index] * (left[index][i] - leftCenter[i]) * (right[index][j] - rightCenter[j])
			}
		}
	}
	return result
}

func inverse2(matrix [][]float64) [][]float64 {
	determinant := matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
	return [][]float64{{matrix[1][1] / determinant, -matrix[0][1] / determinant}, {-matrix[1][0] / determinant, matrix[0][0] / determinant}}
}

func product(left, right [][]float64) [][]float64 {
	result := make([][]float64, len(left))
	for i := range left {
		result[i] = make([]float64, len(right[0]))
		for j := range result[i] {
			for k := range right {
				result[i][j] += left[i][k] * right[k][j]
			}
		}
	}
	return result
}

func plusRidge(matrix [][]float64, ridge float64) [][]float64 {
	result := [][]float64{slices.Clone(matrix[0]), slices.Clone(matrix[1])}
	result[0][0] += ridge
	result[1][1] += ridge
	return result
}

func transposed2(matrix [][]float64) [][]float64 {
	return [][]float64{{matrix[0][0], matrix[1][0]}, {matrix[0][1], matrix[1][1]}}
}

// rankOneUnderRidge is the best rank-one map under the ridge objective: with G + λI = L Lᵀ, L⁻ᵀ times the rank-one
// truncation of L⁻¹C, by the closed-form Cholesky factor and the leading eigenvector of the 2×2 (L⁻¹C)(L⁻¹C)ᵀ.
func rankOneUnderRidge(gram, moment [][]float64, ridge float64) [][]float64 {
	regularized := plusRidge(gram, ridge)
	a := math.Sqrt(regularized[0][0])
	b := regularized[1][0] / a
	c := math.Sqrt(regularized[1][1] - b*b)
	lower := [][]float64{{a, 0}, {b, c}}
	whitened := product(inverse2(lower), moment)
	rowGram := product(whitened, transposed2(whitened))
	trace, determinant := rowGram[0][0]+rowGram[1][1], rowGram[0][0]*rowGram[1][1]-rowGram[0][1]*rowGram[1][0]
	leading := (trace + math.Sqrt(trace*trace-4*determinant)) / 2
	vector := []float64{rowGram[0][1], leading - rowGram[0][0]}
	norm := math.Hypot(vector[0], vector[1])
	projector := [][]float64{
		{vector[0] * vector[0] / (norm * norm), vector[0] * vector[1] / (norm * norm)},
		{vector[1] * vector[0] / (norm * norm), vector[1] * vector[1] / (norm * norm)},
	}
	return product(transposed2(inverse2(lower)), product(projector, whitened))
}

// relativeResidual is ‖T − prediction‖ over ‖T − center‖ (or ‖T‖ with no center) on the rows.
func relativeResidual(fitted LinearFit, source, target [][]float64, center []float64) float64 {
	unexplained, energy := 0.0, 0.0
	for index := range source {
		var predicted []float64
		if fitted.Centered {
			predicted = predict(fitted, source[index])
		} else {
			predicted = make([]float64, len(target[0]))
			for row, value := range source[index] {
				for column, weight := range fitted.Map[row] {
					predicted[column] += value * weight
				}
			}
		}
		for column, value := range target[index] {
			unexplained += (value - predicted[column]) * (value - predicted[column])
			deviation := value
			if center != nil {
				deviation -= center[column]
			}
			energy += deviation * deviation
		}
	}
	return math.Sqrt(unexplained / energy)
}

// closeMatrix fails when a matrix differs from its reference by more than the tolerance relative to the reference's
// largest entry, or to one.
func closeMatrix(t *testing.T, label string, got, want [][]float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s has %d rows, want %d", label, len(got), len(want))
	}
	scale := 1.0
	for _, row := range want {
		for _, value := range row {
			scale = max(scale, math.Abs(value))
		}
	}
	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("%s row %d has %d columns, want %d", label, i, len(got[i]), len(want[i]))
		}
		for j := range want[i] {
			if math.Abs(got[i][j]-want[i][j]) > tolerance*scale {
				t.Fatalf("%s = %v, want %v", label, got, want)
			}
		}
	}
}

// condition is the condition number of a 2×2 symmetric positive definite matrix, its eigenvalues' ratio.
func condition(gram [][]float64) float64 {
	trace := gram[0][0] + gram[1][1]
	spread := math.Sqrt(trace*trace - 4*(gram[0][0]*gram[1][1]-gram[0][1]*gram[1][0]))
	return (trace + spread) / (trace - spread)
}

// solveTolerance bounds the float64 forward error of a fit against its closed form: the unit roundoff, accumulated
// over the pairs a Gram sums and the width a solve eliminates, amplified by the condition number of the problem.
func solveTolerance(conditionNumber float64, pairs, width int) float64 {
	return roundoff.F64Epsilon * float64(pairs*width) * conditionNumber
}

// centering is the cancellation a fit's centering suffers: the rows' energy over their energy about the center, by
// which the rounding of the raw sums the moments hold grows once the center's share is taken out of them.
func centering(rows [][]float64, center []float64) float64 {
	raw, centered := 0.0, 0.0
	for _, row := range rows {
		for column, value := range row {
			raw += value * value
			centered += (value - center[column]) * (value - center[column])
		}
	}
	return raw / centered
}

// residualTolerance bounds the error of a relative residual r read from the energy a map leaves: an energy error of
// the solve's tolerance, relative to the target's, moves r by that tolerance over 2r.
func residualTolerance(solve, residual float64) float64 {
	return solve / (2 * residual)
}

func ones(count int) []float64 {
	result := make([]float64, count)
	for index := range result {
		result[index] = 1
	}
	return result
}

// bridgeRows are paired rows whose source is far from the origin and whose target is an affine map of it with a
// little noise: a fit that does not center both sides, or puts the source's mean into the map, misses them.
func bridgeRows() (source, target [][]float64) {
	const pairs = 24
	source = seamSamples(pairs, 2, 41)
	noise := seamSamples(pairs, 2, 43)
	for index, row := range source {
		row[0], row[1] = row[0]+3, row[1]-2
		target = append(target, []float64{
			7 + 1.5*row[0] - 0.5*row[1] + noise[index][0]/10,
			-4 + 0.25*row[0] + 2*row[1] + noise[index][1]/10,
		})
	}
	return source, target
}

// TestBridgeAndResidualFitsRespectRankBasisAndCentering pins the ridge solve against closed forms computed from the
// rows: a bridge fit centers both sides and carries the target's offset in its bias; the ridge and the rank are
// independent settings, the rank-one map the best one under the ridge objective; a source direction the capture does
// not support, exactly dependent or below the rounding floor, gets no weight, leaving the minimum-norm map; an
// uncentered residual fit has no bias and sends every protected direction to nothing; and one Huber reweighting with a
// leverage cap is the weighted least-squares fit at those weights.
func TestBridgeAndResidualFitsRespectRankBasisAndCentering(t *testing.T) {
	t.Parallel()
	source, target := bridgeRows()
	unit := ones(len(source))
	sourceCenter, targetCenter := weightedCenter(source, unit), weightedCenter(target, unit)
	gram := crossProduct(source, source, unit, sourceCenter, sourceCenter)
	moment := crossProduct(source, target, unit, sourceCenter, targetCenter)
	leastSquares := product(inverse2(gram), moment)
	tolerance := solveTolerance(condition(gram)*centering(source, sourceCenter), len(source), len(gram))
	residualScale := tolerance * centering(target, targetCenter)

	t.Run("centered", func(t *testing.T) {
		t.Parallel()
		fitted := affineFit(t, source, target, nil, FitSpec{})
		closeMatrix(t, "the bridge map", fitted.Map, leastSquares, tolerance)
		bias := slices.Clone(targetCenter)
		for column := range bias {
			bias[column] -= sourceCenter[0]*leastSquares[0][column] + sourceCenter[1]*leastSquares[1][column]
		}
		closeMatrix(t, "the bridge bias", [][]float64{fitted.Bias}, [][]float64{bias}, tolerance)
		closeMatrix(t, "the centers", [][]float64{fitted.SourceCenter, fitted.TargetCenter}, [][]float64{sourceCenter, targetCenter}, tolerance)
		if fitted.Solver != SupportedRidgeSolver || !fitted.Centered || fitted.Scale != 1 || fitted.Ridge != 0 ||
			fitted.SupportedRank != 2 || fitted.Rank != 2 || len(fitted.Protected) != 0 {
			t.Fatalf("the bridge fit records %+v; want the ridge solver, centered, unit scale, no ridge, full rank and nothing protected", fitted)
		}
		if want := relativeResidual(fitted, source, target, targetCenter); math.Abs(fitted.Residual-want) > residualTolerance(residualScale, want) {
			t.Fatalf("the bridge fit's residual is %v; the rows give %v", fitted.Residual, want)
		}
	})

	// The ridge is the Gram's mean eigenvalue, large enough to move the map well off least squares.
	ridge := (gram[0][0] + gram[1][1]) / 2
	t.Run("ridge", func(t *testing.T) {
		t.Parallel()
		fitted := affineFit(t, source, target, nil, FitSpec{Ridge: ridge})
		closeMatrix(t, "the ridge map", fitted.Map, product(inverse2(plusRidge(gram, ridge)), moment), tolerance)
		if fitted.Ridge != ridge || fitted.Rank != 2 {
			t.Fatalf("the ridge fit records ridge %v and rank %d; want %v and 2", fitted.Ridge, fitted.Rank, ridge)
		}
	})
	t.Run("rank", func(t *testing.T) {
		t.Parallel()
		for _, penalty := range []float64{0, ridge} {
			fitted := affineFit(t, source, target, nil, FitSpec{Ridge: penalty, Rank: 1})
			closeMatrix(t, "the rank-one map", fitted.Map, rankOneUnderRidge(gram, moment, penalty), tolerance)
			if fitted.Rank != 1 || fitted.SupportedRank != 2 || fitted.Ridge != penalty {
				t.Fatalf("the rank-one fit records rank %d of %d supported, ridge %v; want 1 of 2, ridge %v", fitted.Rank, fitted.SupportedRank, fitted.Ridge, penalty)
			}
		}
	})

	t.Run("supported span", func(t *testing.T) {
		t.Parallel()
		// The third source column is a combination of the first two, exactly or with a perturbation far under the
		// rounding floor: the map is the minimum-norm one, Kᵀ(KKᵀ)⁻¹ of the two-column fit for S₃ = S₂K. This
		// combination leaves the dependent direction a positive rounding eigenvalue, which only the floor keeps out.
		basis := [][]float64{{1, 0, 3}, {0, 1, -7}}
		basisTransposed := [][]float64{{1, 0}, {0, 1}, {3, -7}}
		minimumNorm := product(basisTransposed, product(inverse2(product(basis, basisTransposed)), leastSquares))
		weak := seamSamples(len(source), 1, 47)
		widenedTolerance := solveTolerance(condition(gram)*condition(product(basis, basisTransposed))*centering(source, sourceCenter), len(source), len(basis[0]))
		for _, perturbation := range []float64{0, 1e-13} {
			widened := make([][]float64, len(source))
			for index, row := range source {
				widened[index] = []float64{row[0], row[1], 3*row[0] - 7*row[1] + perturbation*weak[index][0]}
			}
			fitted := affineFit(t, widened, target, nil, FitSpec{})
			closeMatrix(t, "the rank-deficient map", fitted.Map, minimumNorm, widenedTolerance)
			if fitted.SupportedRank != 2 || fitted.Rank != 2 {
				t.Fatalf("a source of rank two read as %d supported directions, rank %d", fitted.SupportedRank, fitted.Rank)
			}
		}
	})

	t.Run("protected residual", func(t *testing.T) {
		t.Parallel()
		inputs := seamSamples(len(source), 3, 53)
		residuals := applyLinearMap(inputs, [][]float64{{1, -2}, {0.5, 1}, {-1, 0.25}}, func(row, column int) float64 {
			return target[row][column] / 100
		})
		moments := testcheck.Must(NewPairedMoments(3, 2))(t)
		for index := range inputs {
			testcheck.NoError(t, moments.Add(inputs[index], residuals[index]))
		}
		protected := []float64{1, -1, 0}
		fitted := testcheck.Must(residualOperands(moments).fit(FitSpec{Protected: [][]float64{protected}}))(t)
		// The reference fits over the complement's basis {(1,1,0)/√2, (0,0,1)} and maps back.
		complement := [][]float64{{1 / math.Sqrt2, 0}, {1 / math.Sqrt2, 0}, {0, 1}}
		reduced := product(inputs, complement)
		zero := []float64{0, 0}
		reducedGram := crossProduct(reduced, reduced, unit, zero, zero)
		reducedFit := product(inverse2(reducedGram), crossProduct(reduced, residuals, unit, zero, zero))
		residualFitTolerance := solveTolerance(condition(reducedGram), len(inputs), len(complement))
		closeMatrix(t, "the protected residual map", fitted.Map, product(complement, reducedFit), residualFitTolerance)
		for column := range 2 {
			if along := fitted.Map[0][column] - fitted.Map[1][column]; math.Abs(along) > residualFitTolerance {
				t.Fatalf("the residual map sends the protected direction to %v in column %d", along, column)
			}
		}
		closeMatrix(t, "the recorded protected span", fitted.Protected, [][]float64{{1 / math.Sqrt2, -1 / math.Sqrt2, 0}}, residualFitTolerance)
		if fitted.Centered || fitted.Bias != nil || fitted.SourceCenter != nil || fitted.SupportedRank != 2 {
			t.Fatalf("the residual fit records %+v; want uncentered, no bias and the two unprotected directions", fitted)
		}
		if want := relativeResidual(fitted, inputs, residuals, nil); math.Abs(fitted.Residual-want) > residualTolerance(residualFitTolerance, want) {
			t.Fatalf("the residual fit's residual is %v; the rows give %v", fitted.Residual, want)
		}
	})

	t.Run("robust", func(t *testing.T) {
		t.Parallel()
		corrupted := make([][]float64, len(target))
		for index, row := range target {
			corrupted[index] = slices.Clone(row)
		}
		corrupted[5][0] += 40
		ordinary := affineFit(t, source, corrupted, nil, FitSpec{})
		// The fit-side cutoffs: the median residual norm, and the median leverage, under the ordinary fit.
		norms, leverages := make([]float64, len(source)), make([]float64, len(source))
		for index := range source {
			predicted := predict(ordinary, source[index])
			norms[index] = math.Hypot(corrupted[index][0]-predicted[0], corrupted[index][1]-predicted[1])
			leverages[index] = math.Pow(source[index][0]-ordinary.SourceCenter[0], 2) + math.Pow(source[index][1]-ordinary.SourceCenter[1], 2)
		}
		cutoff, leverageCap := median(norms), median(leverages)
		weights := robustWeights(ordinary, source, corrupted, cutoff, leverageCap)
		for index := range weights {
			want := min(1, cutoff/norms[index])
			want = min(want, leverageCap/leverages[index])
			if math.Abs(weights[index]-want) > tolerance {
				t.Fatalf("pair %d is weighted %v; the declared cutoff and cap give %v", index, weights[index], want)
			}
		}
		robust := affineFit(t, source, corrupted, weights, FitSpec{})
		weightedSource, weightedTarget := weightedCenter(source, weights), weightedCenter(corrupted, weights)
		weightedGram := crossProduct(source, source, weights, weightedSource, weightedSource)
		reference := product(inverse2(weightedGram), crossProduct(source, corrupted, weights, weightedSource, weightedTarget))
		weightedTolerance := solveTolerance(condition(weightedGram)*centering(source, weightedSource), len(source), len(weightedGram))
		closeMatrix(t, "the reweighted map", robust.Map, reference, weightedTolerance)
		closeMatrix(t, "the reweighted centers", [][]float64{robust.SourceCenter, robust.TargetCenter}, [][]float64{weightedSource, weightedTarget}, weightedTolerance)
		distance := func(fitted LinearFit) float64 {
			total := 0.0
			for row := range leastSquares {
				for column := range leastSquares[row] {
					total += math.Pow(fitted.Map[row][column]-leastSquares[row][column], 2)
				}
			}
			return total
		}
		if distance(robust) >= distance(ordinary) {
			t.Fatalf("the reweighted map is %v from the clean fit, the ordinary one %v; the outlier kept its pull", distance(robust), distance(ordinary))
		}
	})

	t.Run("refusals", func(t *testing.T) {
		t.Parallel()
		empty := testcheck.Must(NewAffineMoments(2, 2))(t)
		if _, err := empty.Fit(FitSpec{}); err == nil {
			t.Fatal("moments of no pairs fitted")
		}
		moments := testcheck.Must(NewAffineMoments(2, 2))(t)
		if err := moments.Add(source[0], target[0], -1); err == nil {
			t.Fatal("a negative weight was streamed")
		}
		for index := range source {
			testcheck.NoError(t, moments.Add(source[index], target[index], 1))
		}
		for _, spec := range []FitSpec{{Ridge: -1}, {Rank: -1}, {Protected: [][]float64{{1, 0, 0}}}, {Protected: [][]float64{{1, 1}, {2, 2}}}} {
			if _, err := moments.Fit(spec); err == nil {
				t.Fatalf("the fit accepted %+v", spec)
			}
		}
	})
}

func median(values []float64) float64 {
	sorted := slices.Sorted(slices.Values(values))
	middle := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return sorted[middle]
	}
	return (sorted[middle-1] + sorted[middle]) / 2
}

// TestProcrustesFitRespectsSupportedSpanAndScale pins the scaled Procrustes candidate against a closed form: a target
// that is a scaled rotation of a source confined to a plane of its three coordinates fits to that rotation on the plane
// and nothing on the direction the capture never varied, with the rotation's scale recorded beside it; unscaled, the
// map is the same isometry at unit scale and leaves the scale in its residual.
func TestProcrustesFitRespectsSupportedSpanAndScale(t *testing.T) {
	t.Parallel()
	const angle, scale = 0.7, 2.5
	rotation := [][]float64{{math.Cos(angle), math.Sin(angle)}, {-math.Sin(angle), math.Cos(angle)}}
	plane := seamSamples(24, 2, 59)
	source, target := make([][]float64, len(plane)), make([][]float64, len(plane))
	sourceOffset, targetOffset := []float64{3, -2, 5}, []float64{7, -4}
	for index, row := range plane {
		source[index] = []float64{row[0] + sourceOffset[0], row[1] + sourceOffset[1], sourceOffset[2]}
		rotated := product([][]float64{row}, rotation)[0]
		target[index] = []float64{targetOffset[0] + scale*rotated[0], targetOffset[1] + scale*rotated[1]}
	}
	moments := testcheck.Must(NewAffineMoments(3, 2))(t)
	for index := range source {
		testcheck.NoError(t, moments.Add(source[index], target[index], 1))
	}
	operands := testcheck.Must(moments.operands())(t)
	isometry := [][]float64{rotation[0], rotation[1], {0, 0}}
	unit := ones(len(source))
	sourceCenter := weightedCenter(source, unit)
	planeCenter := weightedCenter(plane, unit)
	targetCenter := weightedCenter(target, unit)
	tolerance := solveTolerance(condition(crossProduct(plane, plane, unit, planeCenter, planeCenter))*centering(source, sourceCenter), len(source), len(source[0]))
	residualScale := tolerance * centering(target, targetCenter)

	scaled := testcheck.Must(scaledProcrustes(operands, true))(t)
	closeMatrix(t, "the Procrustes map", scaled.Map, isometry, tolerance)
	closeMatrix(t, "the Procrustes scale", [][]float64{{scaled.Scale}}, [][]float64{{scale}}, tolerance)
	bias := slices.Clone(targetCenter)
	for column := range bias {
		for row := range isometry {
			bias[column] -= scale * sourceCenter[row] * isometry[row][column]
		}
	}
	closeMatrix(t, "the Procrustes bias", [][]float64{scaled.Bias}, [][]float64{bias}, tolerance)
	// The residual reads its unexplained energy as the target's less what the map explains, so an exact fit leaves the
	// rounding of that difference: its square, not the residual itself, is within the solve's tolerance.
	if scaled.Solver != procrustesSolver || !scaled.Centered || scaled.SupportedRank != 2 || scaled.Rank != 2 || scaled.Residual*scaled.Residual > residualScale {
		t.Fatalf("the scaled Procrustes fit records %+v; want its solver, centered, two supported directions and no residual", scaled)
	}

	unscaled := testcheck.Must(scaledProcrustes(operands, false))(t)
	closeMatrix(t, "the unscaled Procrustes map", unscaled.Map, isometry, tolerance)
	if want := relativeResidual(unscaled, source, target, targetCenter); unscaled.Scale != 1 ||
		math.Abs(unscaled.Residual-want) > residualTolerance(residualScale, want) || math.Abs(want-(scale-1)/scale) > tolerance {
		t.Fatalf("the unscaled fit records scale %v and residual %v; want unit scale and the rows' %v, (s−1)/s of an exact scaled rotation",
			unscaled.Scale, unscaled.Residual, want)
	}
}
