package evaluation

import (
	"context"
	"math"
	"reflect"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/overgodbtest"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotFitUsesOnlyAlignedFitContent isolates template, negative, development and foreign positions.
func TestPilotFitUsesOnlyAlignedFitContent(t *testing.T) {
	t.Parallel()
	q := QualifiedRelease{donorWidth: 1, nativeWidth: 1}
	request := func(name string, view composition.SearchView) pilotPair {
		id := testutil.ArtifactID(t, artifact.KindEvidence, name)
		q.slice.Declaration.Families = append(q.slice.Declaration.Families, SliceFamily{Family: name, View: view.View(), Cases: []artifact.ID{id}})
		s := pilotSequence{IDs: []int{1, 2, 3}}
		return pilotPair{Case: id, Donor: s, Native: s, TokenAlignment: composition.TokenAlignment{Pairs: [][2]int{{0, 0}, {1, 1}, {2, 2}}, Content: []bool{false, true, false}}}
	}
	q.baseline = testutil.ArtifactID(t, artifact.KindProfile, "baseline")
	r := pilotRequests{Baseline: q.baseline, Fit: []pilotPair{request("a", composition.FitView), request("b", composition.FitView)}, Development: []pilotPair{request("c", composition.DevelopmentView)}}
	r.Negative.Donor, r.Negative.Native = r.Fit[0].Donor, r.Fit[0].Native
	rows := func(base float32) captureRows {
		var out captureRows
		for i := range 4 {
			out.Matrices = append(out.Matrices, binaryschema.LittleEndian.Float32s([]float32{-1, base + float32(i), -2}))
		}
		return out
	}
	x, y := rows(0), rows(10)
	fit, dev, err := q.splitRows(r, x, y)
	testcheck.NoError(t, err)
	if len(fit.source) != 2 || fit.source[0][0] != 1 || fit.target[1][0] != 12 || len(dev.source) != 1 || dev.source[0][0] != 3 || dev.families[0] != "c" {
		t.Fatal("incorrect roles or positions", fit, dev)
	}
	r.Fit[0], r.Development[0] = r.Development[0], r.Fit[0]
	if _, _, err := q.splitRows(r, x, y); err == nil {
		t.Fatal("accepted foreign rows")
	}
	r.Fit[0], r.Development[0] = r.Development[0], r.Fit[0]
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	env := planEnvironment(t, "cpu")
	testcheck.NoError(t, env.Publish(ctx, store, "pilot"))
	d := &q.slice.Declaration
	d.Native.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "native")
	d.Control.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "control")
	d.Kernels = testutil.ArtifactID(t, artifact.KindFile, "kernels")
	input := testcheck.Must(artifact.JSONContent(requestContract, r))(t)
	q.requests = input.Descriptor.ID
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "pilot", Contents: []artifact.Content{input}, Artifacts: []artifact.Descriptor{{ID: d.Native.Recipe}, {ID: d.Control.Recipe}}}))(t)
	encode := func(offset float32) captureEncoder {
		return func(_ context.Context, ids [][]int) ([][]float32, uint64, time.Duration, error) {
			var values [][]float32
			for i := range ids {
				values = append(values, []float32{-1, offset + float32(i), -2})
			}
			return values, 1, time.Nanosecond, nil
		}
	}
	captured := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, encode(0), encode(10)))(t)
	donor, native := captured[0].Stage, captured[1].Stage
	if _, err := q.SolvePilot(ctx, store, planTestCommit, native, donor); err == nil {
		t.Fatal("admitted swapped stages")
	}
	report := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, donor, native))(t)
	if report.Rank != 1 || report.FitRows != 2 || len(report.Trials) != 12 || report.Best != 0 || report.Families["c"].Rows != 1 {
		t.Fatalf("bad ridge sweep %+v", report)
	}
	for _, trial := range report.Trials {
		// Unit slope on the centered rows gives shrinkage 1/(1+alpha).
		want := trial.Alpha / (1 + trial.Alpha)
		// Each factor and the prediction sum two products. Restoring the
		// mean and subtracting it magnifies the absolute rounding error by
		// the target magnitude relative to its centered deviation.
		magnitude := dev.target[0][0]
		deviation := magnitude - (fit.target[0][0]+fit.target[1][0])/2
		tolerance := roundoff.F64Epsilon * float64(3*len(fit.source)) * magnitude / deviation
		if trial.Penalty != trial.Alpha/2 || math.Abs(trial.Residual-want) > tolerance || math.Abs(trial.Score-(1-0.1*want*want)) > tolerance {
			t.Fatalf("wrong development error %+v", trial)
		}
	}
	again := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, donor, native))(t)
	if !reflect.DeepEqual(report, again) {
		t.Fatal("replay lost fit or cost")
	}
	other := testcheck.Must(q.CapturePilots(ctx, store, "1123456789abcdef0123456789abcdef01234567", env, encode(0), encode(10)))(t)
	if _, err := q.SolvePilot(ctx, store, planTestCommit, donor, other[1].Stage); err == nil {
		t.Fatal("mixed builds")
	}
}
