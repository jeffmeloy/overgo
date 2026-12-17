package evaluation

import (
	"context"
	"errors"
	"math"
	"reflect"
	"slices"
	"strconv"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/overgodbtest"
	"overgo/internal/roundoff"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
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
	store, env := pilotStore(t, &q, r)
	d := &q.slice.Declaration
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
	if _, err := q.SolvePilot(ctx, store, planTestCommit, []PilotCapture{captured[1], captured[0]}); err == nil {
		t.Fatal("admitted swapped stages")
	}
	pool := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captured))(t)
	report := pool.Pool[slices.Index(d.Protocol.Pool, "ridge")]
	if report.Rank != 1 || pool.FitRows != 2 || len(report.Trials) != 12 || report.Best != 0 || report.Families["c"].Rows != 1 {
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
	captured[0].Reused = true
	again := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captured))(t)
	if !reflect.DeepEqual(pool, again) || len(pool.Captures) != 2 || pool.Captures[0].Device != time.Nanosecond || pool.Captures[1].Device != time.Nanosecond {
		t.Fatal("replay lost fit or cost")
	}
	claim := slices.Clone(captured)
	claim[1].Device = 0
	if _, err := q.SolvePilot(ctx, store, planTestCommit, claim); err == nil {
		t.Fatal("replay discarded capture expense")
	}
	other := testcheck.Must(q.CapturePilots(ctx, store, "1123456789abcdef0123456789abcdef01234567", env, encode(0), encode(10)))(t)
	if _, err := q.SolvePilot(ctx, store, planTestCommit, []PilotCapture{captured[0], other[1]}); err == nil {
		t.Fatal("mixed builds")
	}
}

func pilotStore(t *testing.T, q *QualifiedRelease, r pilotRequests) (artifact.Repository, runrecord.Environment) {
	t.Helper()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	env := planEnvironment(t, "cpu")
	testcheck.NoError(t, env.Publish(ctx, store, "pilot"))
	d := &q.slice.Declaration
	var declaration ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &declaration))
	d.Protocol = declaration.Protocol
	d.Native.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "native")
	d.Control.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "control")
	d.Kernels = testutil.ArtifactID(t, artifact.KindFile, "kernels")
	input := testcheck.Must(artifact.JSONContent(requestContract, r))(t)
	q.requests = input.Descriptor.ID
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "pilot", Contents: []artifact.Content{input}, Artifacts: []artifact.Descriptor{{ID: d.Native.Recipe}, {ID: d.Control.Recipe}}}))(t)

	return store, env
}

type pilotWriteFixture struct {
	artifact.Repository
	written int
}

func (f *pilotWriteFixture) Commit(ctx context.Context, b artifact.Batch) (artifact.CommitID, error) {
	for _, c := range b.Contents {
		if c.Descriptor.Schema != poolFactors.Schema {
			continue
		}
		if len(b.Contents) != 1 || len(b.Aliases) != 0 {
			return artifact.CommitID{}, errors.New("factor maps share a frame or move an alias")
		}
		if f.written != 0 {
			return artifact.CommitID{}, errPublicationFixture
		}
		f.written++
	}
	return f.Repository.Commit(ctx, b)
}

// TestPilotPoolKeepsFamiliesAndCostsSeparate checks the frozen pool against a
// family derangement, includes a zero-covariance failure and replays every ID.
func TestPilotPoolKeepsFamiliesAndCostsSeparate(t *testing.T) {
	t.Parallel()
	fit := pilotInputs{source: [][]float64{{-1}, {1}, {-1}, {1}}, target: [][]float64{{1}, {1}, {-1}, {-1}}, families: []string{"a", "b", "a", "c"}}
	dev := pilotInputs{source: [][]float64{{1}, {2}, {-1}}, target: [][]float64{{1}, {1}, {-1}}, families: []string{"d", "e", "d"}}
	q := QualifiedRelease{donorWidth: 1, nativeWidth: 1, baseline: testutil.ArtifactID(t, artifact.KindProfile, "baseline")}
	token := pilotSequence{IDs: []int{1}}
	r := pilotRequests{Baseline: q.baseline, Negative: pilotPair{Native: token, Donor: token, TokenAlignment: composition.TokenAlignment{Pairs: [][2]int{{0, 0}}, Content: []bool{false}}}}
	x, y := [][]float32{{0}}, [][]float32{{0}}
	for _, part := range []struct {
		rows  pilotInputs
		view  composition.SearchView
		pairs *[]pilotPair
	}{{fit, composition.FitView, &r.Fit}, {dev, composition.DevelopmentView, &r.Development}} {
		for i, name := range part.rows.families {
			id := testutil.ArtifactID(t, artifact.KindEvidence, name+strconv.Itoa(i))
			q.slice.Declaration.Families = append(q.slice.Declaration.Families, SliceFamily{Family: name, View: part.view.View(), Cases: []artifact.ID{id}})
			*part.pairs = append(*part.pairs, pilotPair{Case: id, Donor: token, Native: token, TokenAlignment: composition.TokenAlignment{Pairs: [][2]int{{0, 0}}, Content: []bool{true}}})
			x = append(x, []float32{float32(part.rows.source[i][0])})
			y = append(y, []float32{float32(part.rows.target[i][0])})
		}
	}
	ctx := t.Context()
	store, env := pilotStore(t, &q, r)
	names := q.slice.Declaration.Protocol.Pool
	encoder := func(rows [][]float32) captureEncoder {
		return func(context.Context, [][]int) ([][]float32, uint64, time.Duration, error) {
			return rows, 1, time.Nanosecond, nil
		}
	}
	captured := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, encoder(x), encoder(y)))(t)
	fault := &pilotWriteFixture{Repository: store}
	partial, err := q.SolvePilot(ctx, fault, planTestCommit, captured)
	if !errors.Is(err, errPublicationFixture) || fault.written != 1 || !partial.Input.Valid() {
		t.Fatalf("want interruption after one map without a pool: %v, written %d", err, fault.written)
	}
	if _, found, err := runrecord.ResolveStageReceipt(ctx, store, partial.Input, "pilot-pool"); err != nil || found {
		t.Fatalf("interrupted maps published a stage: %t %v", found, err)
	}
	p := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captured))(t)
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, p.Input, "pilot-pool")
	if err != nil || !found || p.Input != partial.Input {
		t.Fatalf("missing recovered pool: %v", err)
	}
	ids := stage.Outputs[0].Artifacts[1:]
	if len(p.Pool) != len(names) || len(ids) >= len(names)-2 {
		t.Fatalf("lost native or failed arm: %+v", p.Pool)
	}
	seen := map[int]bool{}
	for i, j := range p.Shuffle {
		if seen[j] || fit.families[i] == fit.families[j] {
			t.Fatal("not a family derangement", p.Shuffle)
		}
		seen[j] = true
	}
	for i, arm := range p.Pool {
		if arm.Name != names[i] || arm.Eligible != (arm.Name == "ridge" || arm.Name == "robust") {
			t.Fatal("wrong order or eligible control", arm)
		}
		switch arm.Name {
		case "native":
			if arm.Factors.Valid() {
				t.Fatal("replaced native")
			}
		case "scaled-procrustes":
			if arm.Failure == "" || arm.Factors.Valid() {
				t.Fatal("lost unsupported fit", arm)
			}
		default:
			if arm.Families["d"].Rows != 2 || arm.Families["e"].Rows != 1 || arm.Trials[arm.Best].Rows != 3 {
				t.Fatal("wrong denominators", arm)
			}
		}
	}
	check := func() error { return p.checkPool(t.Context(), store, names, fit, dev, ids) }
	testcheck.NoError(t, check())
	p.Pool[1].Eligible = true
	if check() == nil {
		t.Fatal("admitted donor")
	}
	p.Pool[1].Eligible = false
	p.Shuffle[0] = 0
	if check() == nil {
		t.Fatal("admitted a changed shuffle")
	}
	fit.families[1] = "a"
	if _, err := fit.unrelatedTargets(); err == nil {
		t.Fatal("an impossible derangement passed")
	}
}
