package pilot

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

var errPublicationFixture = errors.New("fixture publication failure")

const planTestCommit = "0123456789abcdef0123456789abcdef01234567"

func planEnvironment(t testing.TB, name string) runrecord.Environment {
	t.Helper()
	return testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Host: name, OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture",
	}))(t)
}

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

// TestPlatoKeysFitsMatchReferenceOnIdenticalRows compares the actual pilot grid
// and predictors with Nynxz/ComfyUI-PlatoKeys 0749065bca41213d0a3c54b3ce8b887e346cf029.
// SufficientStats.update, fit_ridge(val_x, val_y), fit_procrustes(scale_mode="ls")
// and apply_tensor ran on CPU with torch 2.14.1. Use the first 3 donor and 4 native
// channels of the paired F32 captures, in zero-based row order.
// Donor 13ec6567e2eee170157dc1b4d2443a6a75bfa63c2e930227c977e0602b55da8c.
// Native 388059990b8d183a05335c69962236185ea3d676e609bae0cd44c0b2c82613bb.
func TestPlatoKeysFitsMatchReferenceOnIdenticalRows(t *testing.T) {
	t.Parallel()
	// Fit rows 10,16,18,31 and 54,60,62,79 include both template ends.
	fit := pilotInputs{source: [][]float64{
		{23.625, 5.28125, -1},
		{6.6875, 18.875, -13.5625},
		{3.5, 12.4375, -8.5},
		{0.46484375, -3.96875, -4.6875},
		{23.625, 5.3125, -1.046875},
		{-1.4140625, 3.75, -14.75},
		{2.46875, 13.8125, -10.25},
		{0.140625, -3.84375, -4.875},
	}, target: [][]float64{
		{-0.251953125, 2.484375, 2.71875, 0.421875},
		{0.29296875, -0.2890625, 4.15625, -1.546875},
		{-1.578125, -1.78125, 2.03125, 1.0234375},
		{0.7421875, 2.046875, 3.40625, -2.859375},
		{-0.251953125, 2.484375, 2.71875, 0.421875},
		{-2.765625, 0.0908203125, 1.1796875, 1.734375},
		{0.30078125, -3.90625, 2.546875, -0.91796875},
		{0.90625, 2, 3.140625, -3.109375},
	}, families: []string{"a", "a", "a", "a", "b", "b", "b", "b"}}
	// Predict the empty prompt's rows 0 and 9, but select alpha only on
	// the four development rows 466,472,474,486.
	inputs := [][]float64{
		{23.75, 5.3125, -1.015625},
		{3.625, 0.416015625, -5.5625},
		{23.625, 5.28125, -1},
		{-0.06982421875, 13.5, -10.125},
		{8.75, 17, -13.6875},
		{0.73046875, -4.03125, -5.40625},
	}
	dev := pilotInputs{source: inputs[2:], target: [][]float64{
		{-0.251953125, 2.484375, 2.71875, 0.421875},
		{-1.5703125, -3.3125, 2.15625, 1.4453125},
		{1.0625, -0.51953125, 4.78125, -1.9453125},
		{0.8828125, 2.046875, 3.359375, -2.953125},
	}, families: []string{"c", "c", "c", "c"}}
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	var pool PilotSolve
	testcheck.Must(pool.fitPool(ctx, store, []string{"native", "ridge", "scaled-procrustes"}, fit, dev))(t)
	check := func(name string, f composition.ThinMap, trial ridgeTrial, alpha float64, want [][]float32) {
		t.Helper()
		if trial.Alpha != alpha || trial.Rows != len(dev.source) || len(f.Values) != 3 {
			t.Fatalf("%s rank %d, selected %+v, want rank 3 and alpha %g on four development positions", name, len(f.Values), trial, alpha)
		}
		for i, x := range inputs {
			got := testcheck.Must(f.Predict(x, trial.Penalty))(t)
			// FP32 centers, subtraction, weight, three products and sums, then
			// translation. The largest |W| (|x| + |mu_x|) + |mu_y| is below 6.
			testcheck.RequireRounded(t, name+" row "+strconv.Itoa(i), got, want[i], 2*len(x)+5, 0, 6)
		}
	}
	var grid []float64
	for _, trial := range pool.Pool[1].Trials {
		grid = append(grid, trial.Alpha)
	}
	for i, ref := range []struct {
		alpha float64
		want  [][]float32
	}{
		{1, [][]float32{
			{-0.10717742, 1.738749, 2.8626351, -0.16898489},
			{-0.22859983, 0.80456531, 2.6974897, -0.98594576},
			{-0.10668507, 1.7347507, 2.8620341, -0.17518055},
			{-0.48095447, -0.83630204, 2.7251561, -0.59605694},
			{-0.59673613, -0.77344441, 2.7521858, -0.056127787},
			{-0.1897797, 1.056149, 2.6563745, -1.2432818},
		}},
		{0, [][]float32{
			{0.23189247, 2.2583575, 3.2466879, 0.9717108},
			{-0.27365744, 0.76140743, 2.5605893, -1.5875788},
			{0.23400438, 2.250967, 3.24523, 0.95452571},
			{-0.35415366, -1.1447177, 2.7883966, -0.77451909},
			{-0.75655234, -0.86202598, 2.7871747, 0.61560595},
			{-0.37225038, 0.97499621, 2.3550668, -2.2938838},
		}},
	} {
		arm := pool.Pool[i+1]
		if arm.Failure != "" {
			t.Fatal(arm.Failure)
		}
		f := testcheck.Must(artifact.RequireJSON[composition.ThinMap](ctx, store, poolFactors, arm.Factors))(t)
		check(arm.Name, f, arm.Trials[arm.Best], ref.alpha, ref.want)
	}
	// scripts/calibrate.py downweights the shared prefix in FP32 and
	// retains the suffix in the solve. The negative control stays out.
	prefix := float64(float32(0.05))
	f := testcheck.Must(composition.FitThinRidge(fit.source, fit.target, []float64{prefix, 1, 1, 1, prefix, 1, 1, 1}))(t)
	arm := testcheck.Must(dev.measure(f, f.TargetCenter, grid))(t)
	check("weighted ridge", f, arm.Trials[arm.Best], 0.3, [][]float32{
		{1.4501806, 1.7668369, 4.2053056, -2.6492641},
		{0.15159377, 0.9736135, 2.9217544, -1.7463019},
		{1.4473313, 1.7617879, 4.1996279, -2.6495194},
		{-0.54486448, -1.6564417, 2.6670485, -0.44597131},
		{-0.63768697, -1.5171509, 2.9547684, -0.042052031},
		{0.065123379, 1.5257325, 2.7323844, -1.8952153},
	})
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
