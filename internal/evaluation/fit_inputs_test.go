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

func pilotFixture(t *testing.T) (QualifiedRelease, pilotRequests) {
	t.Helper()
	q := QualifiedRelease{donorWidth: 1, nativeWidth: 1}
	request := func(name string, view composition.SearchView) pilotPair {
		id := testutil.ArtifactID(t, artifact.KindEvidence, name)
		q.slice.Declaration.Families = append(q.slice.Declaration.Families, SliceFamily{Family: name, View: view.View(), Cases: []artifact.ID{id}})
		s := pilotSequence{IDs: []int{1, 2, 3}, Ends: []int{1, 2, 3}}
		return pilotPair{Case: id, Donor: s, Native: s, TokenAlignment: composition.TokenAlignment{Pairs: [][2]int{{0, 0}, {1, 1}, {2, 2}}, Content: []bool{false, true, false}}}
	}
	q.baseline = testutil.ArtifactID(t, artifact.KindProfile, "baseline")
	r := pilotRequests{Baseline: q.baseline, Fit: []pilotPair{request("a", composition.FitView), request("b", composition.FitView)}, Development: []pilotPair{request("c", composition.DevelopmentView)}}
	r.Negative = r.Fit[0]
	r.Negative.Case, r.Negative.Content = artifact.ID{}, make([]bool, 3)
	return q, r
}

func pilotOffset(offset float32) captureEncoder {
	return func(_ context.Context, ids [][]int) ([][]float32, uint64, time.Duration, error) {
		var values [][]float32
		for i := range ids {
			values = append(values, []float32{-1, offset + float32(i), -2})
		}
		return values, 1, time.Nanosecond, nil
	}
}

// TestPilotFitUsesOnlyAlignedFitContent isolates template, negative, development and foreign positions.
func TestPilotFitUsesOnlyAlignedFitContent(t *testing.T) {
	t.Parallel()
	q, r := pilotFixture(t)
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
	captured := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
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
	other := testcheck.Must(q.CapturePilots(ctx, store, "1123456789abcdef0123456789abcdef01234567", env, pilotOffset(0), pilotOffset(10)))(t)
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
		if c.Descriptor.Schema != poolFactors.Schema && c.Descriptor.Schema != projectionOutput.Schema {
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
	token := pilotSequence{IDs: []int{1}, Ends: []int{1}}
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

// TestPilotConditioningReplaysEveryPosition checks the stored draw inputs
// against the native rows and an independent scalar ridge prediction.
func TestPilotConditioningReplaysEveryPosition(t *testing.T) {
	t.Parallel()
	q, r := pilotFixture(t)
	for _, pairs := range [][][2]int{
		{{0, 0}, {1, 1}}, {{0, 0}, {1, 1}, {1, 1}}, {{0, 0}, {1, 1}, {2, 3}},
	} {
		bad := r
		bad.Negative.Pairs = pairs
		if _, _, err := q.splitRows(bad, captureRows{}, captureRows{}); err == nil {
			t.Fatal("accepted malformed negative control", pairs)
		}
	}
	ctx := t.Context()
	store, env := pilotStore(t, &q, r)
	captured := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
	pool := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captured))(t)
	var seen [][]float32
	check := func(index int, ids []int, hidden []float32) error {
		if index != 3*(len(seen)%2) || !slices.Equal(ids, []int{1, 2, 3}) || len(hidden) != 3 {
			t.Fatalf("fit leak or incomplete sequence at %d: %v %v", index, ids, hidden)
		}
		seen = append(seen, hidden)
		return nil
	}
	storeFault := &pilotWriteFixture{Repository: store}
	partial, err := q.ConditionPilots(ctx, storeFault, planTestCommit, pool.Input, check)
	if !errors.Is(err, errPublicationFixture) || storeFault.written != 1 {
		t.Fatalf("missing projection interruption %v", err)
	}
	if _, found, err := runrecord.ResolveStageReceipt(ctx, store, partial.Input, projectionNode); found || err != nil {
		t.Fatalf("partial projection became visible %v", err)
	}
	seen = nil
	result := testcheck.Must(q.ConditionPilots(ctx, store, planTestCommit, pool.Input, check))(t)
	if result.Input != partial.Input || result.Positions != 6 || result.Development != 1 || result.Width != 1 ||
		len(result.Arms) != len(pool.Pool) || len(seen) != 2*len(pool.Pool) || !slices.Equal(seen[0], []float32{-1, 10, -2}) || !slices.Equal(seen[1], []float32{-1, 13, -2}) {
		t.Fatalf("incorrect native rows or coverage %v %+v", seen, result)
	}
	for i, arm := range pool.Pool {
		if result.Arms[i].Name != arm.Name || !result.Arms[i].Rows.Valid() {
			t.Fatal("lost arm", arm.Name)
		}
		if arm.Name != "ridge" {
			continue
		}
		alpha := arm.Trials[arm.Best].Alpha
		for j, x := range []float64{0, 3} {
			for k, v := range []float64{-1, x, -2} {
				want := float32(11.5 + (v-1.5)/(1+alpha))
				if seen[2*i+j][k] != want {
					t.Fatalf("ridge index %d position %d got %v want %v", j, k, seen[2*i+j][k], want)
				}
			}
		}
	}
	data := testcheck.Must(q.completedPool(ctx, store, pool.Input))(t)
	verify, ok := any(data).(interface {
		checkProjections(context.Context, artifact.Reader, PilotConditioning) ([]string, error)
	})
	if !ok {
		t.Fatal("cannot reproduce packaged pilot inputs")
	}
	if matched := testcheck.Must(verify.checkProjections(ctx, store, result))(t); !slices.Equal(matched, q.slice.Declaration.Protocol.Pool) {
		t.Fatal("calibration missed an arm", matched)
	}
	swapped := result
	swapped.Arms = slices.Clone(result.Arms)
	swapped.Arms[1].Rows = swapped.Arms[0].Rows
	if _, err := verify.checkProjections(ctx, store, swapped); err == nil {
		t.Fatal("calibration accepted native rows in place of the donor")
	}
	first := seen
	seen = nil
	again := testcheck.Must(q.ConditionPilots(ctx, storeFault, planTestCommit, pool.Input, check))(t)
	if !reflect.DeepEqual(result, again) || !reflect.DeepEqual(first, seen) {
		t.Fatal("changed rows, costs or identities on replay")
	}
	reject := func(int, []int, []float32) error { return errPublicationFixture }
	if _, err := q.ConditionPilots(ctx, store, planTestCommit, pool.Input, reject); !errors.Is(err, errPublicationFixture) {
		t.Fatal("replay bypassed the serving input check", err)
	}
	q.baseline = testutil.ArtifactID(t, artifact.KindProfile, "replacement")
	if _, err := q.ConditionPilots(ctx, store, planTestCommit, pool.Input, check); err == nil {
		t.Fatal("replayed under a new baseline")
	}
}

// TestPilotValuesReplayFitOnlyRanks checks the original pool, exact costs,
// rank limits and the veto of a single family on an aggregate success.
func TestPilotValuesReplayFitOnlyRanks(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	q, requests := pilotFixture(t)
	store, env := pilotStore(t, &q, requests)
	captures := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
	pool := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captures))(t)
	v := testcheck.Must(q.MeasurePilotValues(ctx, store, planTestCommit, pool.Input))(t)
	again := testcheck.Must(q.MeasurePilotValues(ctx, store, planTestCommit, pool.Input))(t)
	if !reflect.DeepEqual(v, again) || !v.Receipt.Valid() || v.Wall <= 0 || v.Pool != pool.Input || v.Fit != 2 || v.Rank != 1 ||
		v.Overall.Rows != 1 || !reflect.DeepEqual(v.Overall, *v.Families["c"]) || len(v.Families) != 1 {
		t.Fatalf("changed diagnostic or denominators %+v", v)
	}
	c := v.Overall
	if len(c.Native) != 2 || c.Native[0] != 1 || c.Native[1] > roundoff.F64Epsilon || c.Matched[1] != c.Full || c.Shuffled[1] <= 1 ||
		!slices.Equal(v.Retained, []int{1}) || !slices.Equal(v.Recovered, []int{1}) || v.Candidate != 0 || v.Decline == "" {
		t.Fatalf("unexpected full-rank result %+v", v)
	}
	q.baseline = testutil.ArtifactID(t, artifact.KindProfile, "different")
	if _, err := q.MeasurePilotValues(ctx, store, planTestCommit, pool.Input); err == nil {
		t.Fatal("replayed on a different baseline")
	}
	overall := valueCurve{Full: .5, Native: []float64{1, .4, .2}, Matched: []float64{1, .5, .4}, Shuffled: []float64{1, .6, .6}}
	worse := overall
	worse.Matched = []float64{1, .6, .4}
	v = PilotValues{Rank: 3, Overall: overall, Families: map[string]*valueCurve{"worse": &worse}}
	v.selectRanks()
	if !slices.Equal(v.Retained, []int{1, 2}) || !slices.Equal(v.Recovered, []int{2}) || v.Candidate != 2 || v.Decline != "" {
		t.Fatal("lost protected family or accepted equal shuffle", v)
	}
}
