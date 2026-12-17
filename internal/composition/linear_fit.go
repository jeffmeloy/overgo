package composition

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/roundoff"
	"overgo/internal/tensorstats"
)

// FitSolver names the numerical method a fit's map came from, so two maps are compared knowing how each was solved.
type FitSolver string

// SupportedRidgeSolver is the ridge solve on the source Gram's supported span: the Gram's Jacobi eigendecomposition,
// the directions above its rounding floor, and, for a declared rank, the SVD of the cross-product whitened by the
// regularized Gram.
const SupportedRidgeSolver FitSolver = "supported-span-ridge/jacobi"

// FitSpec declares a linear fit's settings, each chosen apart from the others: the ridge penalty on the map's squared
// norm, the rank the map is limited to under the ridge objective (zero limits it to nothing short of what the capture
// supports), and the source directions the map must send to nothing.
type FitSpec struct {
	Ridge     float64     `json:"ridge"`
	Rank      int         `json:"rank,omitempty"`
	Protected [][]float64 `json:"protected,omitempty"`
}

// LinearFit is a fitted linear map with every setting that shaped it: the solver; whether the rows were centered, and
// on which centers; the ridge; the source directions the capture supported; the rank the map is limited to; the
// orthonormal protected directions it sends to nothing; its scale and map; and its relative residual on the fit rows.
// A source predicts TargetCenter + Scale·(source − SourceCenter)·Map, which Bias folds into one offset; a fit of
// uncentered rows has no centers and no bias.
type LinearFit struct {
	Solver        FitSolver   `json:"solver"`
	Centered      bool        `json:"centered"`
	SourceCenter  []float64   `json:"source_center,omitempty"`
	TargetCenter  []float64   `json:"target_center,omitempty"`
	Ridge         float64     `json:"ridge"`
	SupportedRank int         `json:"supported_rank"`
	Rank          int         `json:"rank"`
	Protected     [][]float64 `json:"protected,omitempty"`
	Scale         float64     `json:"scale"`
	Map           [][]float64 `json:"map"`
	Bias          []float64   `json:"bias,omitempty"`
	Residual      float64     `json:"residual"`
}

// AffineMoments are the operands of a centered fit, streamed one weighted pair at a time: the paired moments of the
// rows each scaled by its weight's root, the total weight, and the weighted source and target sums, from which the
// centers and the centered Gram, cross-product and target energy follow.
type AffineMoments struct {
	moments              PairedMoments
	weight               float64
	sourceSum, targetSum []float64
}

// NewAffineMoments starts the affine moments of pairs of the given source and target widths.
func NewAffineMoments(sourceWidth, targetWidth int) (AffineMoments, error) {
	moments, err := NewPairedMoments(sourceWidth, targetWidth)
	if err != nil {
		return AffineMoments{}, err
	}
	return AffineMoments{moments: moments, sourceSum: make([]float64, sourceWidth), targetSum: make([]float64, targetWidth)}, nil
}

// Add streams one pair with its nonnegative weight; a pair the paired moments refuse, or a weight that is negative or
// not finite, is refused and adds nothing.
func (affine *AffineMoments) Add(source, target []float64, weight float64) error {
	if !(weight >= 0) || math.IsInf(weight, 0) {
		return fmt.Errorf("composition: a pair's weight %v is not a finite nonnegative number", weight)
	}
	root := math.Sqrt(weight)
	scaled := func(row []float64) []float64 {
		result := make([]float64, len(row))
		for index, value := range row {
			result[index] = root * value
		}
		return result
	}
	if err := affine.moments.Add(scaled(source), scaled(target)); err != nil {
		return err
	}
	for index, value := range source {
		affine.sourceSum[index] += weight * value
	}
	for index, value := range target {
		affine.targetSum[index] += weight * value
	}
	affine.weight += weight
	return nil
}

// Fit is the centered ridge fit of the moments under the spec: the map and bias of the weighted least-squares affine
// fit, penalized by the ridge, on the source directions the centered rows support and outside the protected ones.
func (affine AffineMoments) Fit(spec FitSpec) (LinearFit, error) {
	operands, err := affine.operands()
	if err != nil {
		return LinearFit{}, err
	}
	return operands.fit(spec)
}

// fitOperands are a fit's normal-equation operands: the full source Gram, the cross-product and the target energy, of
// rows centered on the centers when those are present; and the scale of the uncentered Gram the moments accumulated,
// whose rounding floors every direction a fit reads.
type fitOperands struct {
	gram, moment               [][]float64
	energy, scale              float64
	sourceCenter, targetCenter []float64
}

// operands centers the moments on their weighted means.
func (affine AffineMoments) operands() (fitOperands, error) {
	if !(affine.weight > 0) {
		return fitOperands{}, errors.New("composition: a centered fit requires pairs of positive total weight")
	}
	raw := affine.moments.fullGram()
	operands := fitOperands{
		moment: make([][]float64, len(raw)), energy: affine.moments.TargetEnergy,
		sourceCenter: make([]float64, len(affine.sourceSum)), targetCenter: make([]float64, len(affine.targetSum)),
	}
	for index, sum := range affine.sourceSum {
		operands.sourceCenter[index] = sum / affine.weight
		operands.scale = max(operands.scale, raw[index][index])
	}
	for index, sum := range affine.targetSum {
		operands.targetCenter[index] = sum / affine.weight
		operands.energy -= sum * operands.targetCenter[index]
	}
	centeredGram := make([][]float64, len(raw))
	for i, row := range raw {
		centeredGram[i] = make([]float64, len(row))
		operands.moment[i] = make([]float64, len(operands.targetCenter))
		for j := range row {
			centeredGram[i][j] = row[j] - affine.sourceSum[i]*operands.sourceCenter[j]
		}
		for j, center := range operands.targetCenter {
			operands.moment[i][j] = affine.moments.Moment[i][j] - affine.sourceSum[i]*center
		}
	}
	operands.gram = centeredGram
	return operands, nil
}

// fullGram is the source Gram with its lower triangle filled from the upper one the moments hold.
func (moments PairedMoments) fullGram() [][]float64 {
	gram := make([][]float64, len(moments.Gram))
	for i := range gram {
		gram[i] = make([]float64, len(moments.Gram))
		for j := range gram[i] {
			gram[i][j] = moments.Gram[min(i, j)][max(i, j)]
		}
	}
	return gram
}

// roundingFloor is the energy below which a direction of a Gram of the given scale and width is rounding and nothing
// else: the accumulated float rounding of its scale over its width.
func roundingFloor(scale float64, width int) float64 {
	return scale * roundoff.F64Epsilon * float64(width)
}

// eigen is the eigendecomposition of a symmetric matrix, largest value first.
func eigen(symmetric [][]float64) ([]float64, [][]float64, error) {
	width := len(symmetric)
	flat := make([]float64, 0, width*width)
	for _, row := range symmetric {
		flat = append(flat, row...)
	}
	values, vectors, ok := tensorstats.SymmetricEigen(flat, width)
	if !ok {
		return nil, nil, errors.New("composition: a fit's Gram is not square")
	}
	return values, vectors, nil
}

// supportedSpan is the eigendecomposition of a Gram cut to the directions above the rounding floor of the given scale,
// largest first.
func supportedSpan(gram [][]float64, scale float64) ([]float64, [][]float64, error) {
	return spanAbove(gram, roundingFloor(scale, len(gram)))
}

// spanAbove uses the source channel rounding floor for either orientation of the Gram.
func spanAbove(gram [][]float64, floor float64) ([]float64, [][]float64, error) {
	values, vectors, err := eigen(gram)
	if err != nil {
		return nil, nil, err
	}
	supported := 0
	for supported < len(values) && values[supported] > floor {
		supported++
	}
	if supported == 0 {
		return nil, nil, errors.New("composition: the capture supports no source direction")
	}
	return values[:supported], vectors[:supported], nil
}

// orthonormal is an orthonormal basis of the given directions by modified Gram-Schmidt, refusing a direction of
// another width, or one the earlier ones already span to within its rounding floor.
func orthonormal(directions [][]float64, width int) ([][]float64, error) {
	basis := make([][]float64, 0, len(directions))
	for _, direction := range directions {
		if len(direction) != width {
			return nil, fmt.Errorf("composition: a protected direction is %d wide, not the source's %d", len(direction), width)
		}
		vector := append([]float64(nil), direction...)
		original := dot(vector, vector)
		for _, unit := range basis {
			projection := dot(vector, unit)
			for index := range vector {
				vector[index] -= projection * unit[index]
			}
		}
		norm := dot(vector, vector)
		if !(norm > roundingFloor(original, width)) {
			return nil, errors.New("composition: a protected direction is zero or spanned by the others")
		}
		for index := range vector {
			vector[index] /= math.Sqrt(norm)
		}
		basis = append(basis, vector)
	}
	return basis, nil
}

func dot(left, right []float64) float64 {
	total := 0.0
	for index, value := range left {
		total += value * right[index]
	}
	return total
}

// withoutProtected is a matrix of source rows with the protected directions taken out of every column.
func withoutProtected(matrix [][]float64, protected [][]float64) [][]float64 {
	result := make([][]float64, len(matrix))
	for i, row := range matrix {
		result[i] = append([]float64(nil), row...)
	}
	for column := range result[0] {
		for _, unit := range protected {
			projection := 0.0
			for row := range result {
				projection += unit[row] * result[row][column]
			}
			for row := range result {
				result[row][column] -= projection * unit[row]
			}
		}
	}
	return result
}

// fit solves the ridge objective ‖T − S·Map‖² + Ridge·‖Map‖² on the supported span outside the protected directions.
// With the supported Gram G = V Λ Vᵀ, the whitened cross-product B = (Λ + Ridge)^-½ Vᵀ C has the map
// V (Λ + Ridge)^-½ B, and the best map of a declared rank under the same objective truncates B to that rank by its SVD,
// leaving the ridge and the rank independent settings.
func (operands fitOperands) fit(spec FitSpec) (LinearFit, error) {
	if !(spec.Ridge >= 0) || math.IsInf(spec.Ridge, 0) || spec.Rank < 0 {
		return LinearFit{}, fmt.Errorf("composition: ridge %v and rank %d are not a finite nonnegative penalty and rank", spec.Ridge, spec.Rank)
	}
	if !(operands.energy > 0) {
		return LinearFit{}, errors.New("composition: target seam activations carry no energy")
	}
	sourceWidth, targetWidth := len(operands.gram), len(operands.moment[0])
	protected, err := orthonormal(spec.Protected, sourceWidth)
	if err != nil {
		return LinearFit{}, err
	}
	// P G P and P C, P the projector off the protected directions: those directions carry no energy, so they fall
	// below the floor with every unsupported one, and no map row is fitted along them.
	gram := withoutProtected(transpose(withoutProtected(operands.gram, protected)), protected)
	values, vectors, err := supportedSpan(gram, operands.scale)
	if err != nil {
		return LinearFit{}, err
	}
	moment := withoutProtected(operands.moment, protected)
	whitened := make([][]float64, len(values))
	for direction, vector := range vectors {
		whitened[direction] = make([]float64, targetWidth)
		root := math.Sqrt(values[direction] + spec.Ridge)
		for row, weight := range vector {
			for column := range targetWidth {
				whitened[direction][column] += weight * moment[row][column] / root
			}
		}
	}
	rank := min(len(values), targetWidth)
	if spec.Rank > 0 && spec.Rank < rank {
		rank = spec.Rank
		whitened, err = truncated(whitened, rank)
		if err != nil {
			return LinearFit{}, err
		}
	}
	fitted := LinearFit{
		Solver: SupportedRidgeSolver, Centered: operands.sourceCenter != nil,
		SourceCenter: operands.sourceCenter, TargetCenter: operands.targetCenter,
		Ridge: spec.Ridge, SupportedRank: len(values), Rank: rank, Protected: protected, Scale: 1,
		Map: make([][]float64, sourceWidth),
	}
	for row := range sourceWidth {
		fitted.Map[row] = make([]float64, targetWidth)
		for direction, vector := range vectors {
			weight := vector[row] / math.Sqrt(values[direction]+spec.Ridge)
			for column := range targetWidth {
				fitted.Map[row][column] += weight * whitened[direction][column]
			}
		}
	}
	operands.finish(&fitted)
	return fitted, nil
}

// truncated is the best approximation of the given rank to a matrix: its projection on the leading left singular
// vectors, the leading eigenvectors of its row Gram.
func truncated(matrix [][]float64, rank int) ([][]float64, error) {
	rowGram := make([][]float64, len(matrix))
	for i := range matrix {
		rowGram[i] = make([]float64, len(matrix))
		for j := range matrix {
			rowGram[i][j] = dot(matrix[i], matrix[j])
		}
	}
	_, left, err := eigen(rowGram)
	if err != nil {
		return nil, err
	}
	result := make([][]float64, len(matrix))
	for i := range matrix {
		result[i] = make([]float64, len(matrix[0]))
		for _, vector := range left[:rank] {
			for j := range matrix {
				weight := vector[i] * vector[j]
				for column, value := range matrix[j] {
					result[i][column] += weight * value
				}
			}
		}
	}
	return result, nil
}

func transpose(matrix [][]float64) [][]float64 {
	result := make([][]float64, len(matrix[0]))
	for column := range result {
		result[column] = make([]float64, len(matrix))
		for row := range matrix {
			result[column][row] = matrix[row][column]
		}
	}
	return result
}

// finish sets a fitted map's relative residual on its operands, ‖T‖² − 2·Scale·tr(MapᵀC) + Scale²·tr(MapᵀG·Map) of
// ‖T‖², which holds for any map, and its bias when its rows were centered.
func (operands fitOperands) finish(fitted *LinearFit) {
	var crossed, quadratic float64
	for i, row := range fitted.Map {
		for column, value := range row {
			crossed += value * operands.moment[i][column]
			for j, gram := range operands.gram[i] {
				quadratic += value * gram * fitted.Map[j][column]
			}
		}
	}
	residual := operands.energy - 2*fitted.Scale*crossed + fitted.Scale*fitted.Scale*quadratic
	fitted.Residual = math.Sqrt(max(residual, 0) / operands.energy)
	if !fitted.Centered {
		return
	}
	fitted.Bias = append([]float64(nil), operands.targetCenter...)
	for row, center := range operands.sourceCenter {
		for column, value := range fitted.Map[row] {
			fitted.Bias[column] -= fitted.Scale * center * value
		}
	}
}
