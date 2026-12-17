package composition

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/representation"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type residualSolver interface {
	CaptureResidual(artifact.ID, artifact.ID, []representation.ProjectionReading) (artifact.Content, error)
	CompileResidual(artifact.Content) (ThinMap, error)
	ResidualError(artifact.Content) (float64, error)
}

func weightFixture(t *testing.T) (ThinMap, artifact.ID, artifact.ID, representation.ProjectionReading) {
	t.Helper()
	f := ThinMap{SourceCenter: make([]float64, 3), TargetCenter: make([]float64, 2), Values: []float64{1, 1}, Left: [][]float64{{1, 0, 1}, {0, 1, 0}}, Right: [][]float64{{3, 1}, {1, 2}}}
	p := representation.ProjectionReading{Site: "out", Program: testutil.ArtifactID(t, artifact.KindProfile, "program"), Rows: 3, Inputs: 3, Outputs: 2, Input: []float32{1, 1, 0, 1, 2, 1, -1, -1, 0}, WeightBF16: make([]byte, 12)}
	return f, testutil.ArtifactID(t, artifact.KindRecipe, "base"), testutil.ArtifactID(t, artifact.KindFile, "adapter"), p
}

func residuals(t *testing.T, f ThinMap) residualSolver {
	t.Helper()
	r, ok := any(f).(residualSolver)
	if !ok {
		t.Fatal("missing teacher residual capture and lower-rank compiler")
	}
	return r
}

// TestWeightFitBindsProjectionInputsAndTeacherResidual rejects changed weights, projection geometry and incomplete rows.
func TestWeightFitBindsProjectionInputsAndTeacherResidual(t *testing.T) {
	t.Parallel()
	f, base, teacher, p := weightFixture(t)
	solver := residuals(t, f)
	capture := func(p ...representation.ProjectionReading) (artifact.Content, error) {
		return solver.CaptureResidual(base, teacher, p)
	}
	original := testcheck.Must(capture(p))(t)
	for _, change := range []func(*representation.ProjectionReading){
		func(q *representation.ProjectionReading) { q.Site = "elsewhere" },
		func(q *representation.ProjectionReading) {
			q.WeightBF16 = slices.Clone(p.WeightBF16)
			q.WeightBF16[0] = 1
		},
		func(q *representation.ProjectionReading) { q.Input = q.Input[1:] },
		func(q *representation.ProjectionReading) {
			q.Input = slices.Clone(p.Input)
			q.Input[0] = float32(math.Inf(1))
		},
	} {
		q := p
		change(&q)
		if _, err := capture(p, q); err == nil {
			t.Fatal("mixed or malformed captures")
		}
	}
	p.Input[0]++
	if testcheck.Must(capture(p))(t).Descriptor.ID == original.Descriptor.ID {
		t.Fatal("changed activations did not change capture")
	}
	f.Right[0][0]++
	if _, err := solver.CompileResidual(original); err == nil {
		t.Fatal("accepted changed teacher")
	}
}

// TestCompiledResidualPreservesBaseAndVerifiesExport checks a nonaxis-aligned rank-one example against its explicit product.
func TestCompiledResidualPreservesBaseAndVerifiesExport(t *testing.T) {
	t.Parallel()
	f, base, teacher, p := weightFixture(t)
	original := slices.Clone(p.WeightBF16)
	solver := residuals(t, f)
	capture := testcheck.Must(solver.CaptureResidual(base, teacher, []representation.ProjectionReading{p}))(t)
	g := testcheck.Must(solver.CompileResidual(capture))(t)
	if len(g.Values) != 1 || !slices.Equal(original, p.WeightBF16) {
		t.Fatal("changed native weight or failed to reduce rank")
	}
	tol := solveTolerance(1, p.Rows, p.Inputs)
	closeMatrix(t, "compiled residual", [][]float64{testcheck.Must(g.Predict([]float64{1, 2, 1}, 0))(t)}, [][]float64{{8, 6}}, tol)
	if e := testcheck.Must(residuals(t, g).ResidualError(capture))(t); e > tol {
		t.Fatal("failed teacher reconstruction", e)
	}
	g.Right[0][1]++
	if e := testcheck.Must(residuals(t, g).ResidualError(capture))(t); e <= tol {
		t.Fatal("failed to detect changed export")
	}
	p.Input[0]++
	full := testcheck.Must(solver.CaptureResidual(base, teacher, []representation.ProjectionReading{p}))(t)
	if _, err := solver.CompileResidual(full); err == nil {
		t.Fatal("full-rank capture reported a reduction")
	}
}

// TestAdapterErrorIncludesUnobservedDirections compares the full products
// even when the fit reconstructs every observed teacher output exactly.
func TestAdapterErrorIncludesUnobservedDirections(t *testing.T) {
	t.Parallel()
	f, base, teacher, p := weightFixture(t)
	p.Rows, p.Input = 1, []float32{1, 0, 0}
	capture := testcheck.Must(f.CaptureResidual(base, teacher, []representation.ProjectionReading{p}))(t)
	g := testcheck.Must(f.CompileResidual(capture))(t)
	if e := testcheck.Must(g.ResidualError(capture))(t); e != 0 {
		t.Fatal("nonzero error on the only observed direction", e)
	}
	measure := func(candidate, reference ThinMap) (float64, error) {
		m, ok := any(candidate).(interface {
			AdapterError(ThinMap) (float64, error)
		})
		if !ok {
			t.Fatal("the capture hides an omitted teacher direction")
		}
		return m.AdapterError(reference)
	}
	check := func(candidate ThinMap) {
		t.Helper()
		got := product(transpose(candidate.Left), candidate.Right)
		want := product(transpose(f.Left), f.Right)
		var loss, energy float64
		for i, row := range want {
			for j, v := range row {
				d := got[i][j] - v
				loss += d * d
				energy += v * v
			}
		}
		if e := testcheck.Must(measure(candidate, f))(t); e != math.Sqrt(loss/energy) {
			t.Fatal("wrong full projection error", e, loss, energy)
		}
	}
	check(g)
	check(f)
	near, _, _, _ := weightFixture(t)
	near.Right[0][0] = math.Nextafter(near.Right[0][0], math.Inf(1))
	check(near)
	for _, change := range []func(*ThinMap){
		func(m *ThinMap) { m.SourceCenter[0] = 1 },
		func(m *ThinMap) { m.Left[0] = m.Left[0][1:] },
		func(m *ThinMap) { m.Right[0][0] = math.Inf(1) },
		func(m *ThinMap) { m.Left[0][0] = math.NaN() },
		func(m *ThinMap) { m.TargetCenter, m.Right = []float64{0}, [][]float64{{1}, {2}} },
	} {
		bad, _, _, _ := weightFixture(t)
		change(&bad)
		if _, err := measure(g, bad); err == nil {
			t.Fatal("accepted malformed teacher")
		}
		if _, err := measure(bad, g); err == nil {
			t.Fatal("accepted malformed candidate")
		}
	}
	zero, _, _, _ := weightFixture(t)
	zero.Left[1], zero.Right[1] = zero.Left[0], []float64{-3, -1}
	if _, err := measure(g, zero); err == nil {
		t.Fatal("normalized by a zero teacher product")
	}
}
