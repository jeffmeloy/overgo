package pilot

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMOSSComparisonReplaysDistinctChoicesAndCountsFailures uses real stored
// fits and an independent panel, including an unsuccessful draw.
func TestMOSSComparisonReplaysDistinctChoicesAndCountsFailures(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	q, r := pilotFixture(t)
	store, env := pilotStore(t, &q, r)
	q.native.Environment = env.ID
	captures := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
	pool := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captures))(t)
	cases := []SliceCase{{Name: "up", Swaps: "down", Seed: 8, Protected: true}, {Name: "down", Swaps: "up", Seed: 8, Protected: true}}
	q.slice.search = map[composition.SearchView][]SliceCase{composition.ComparisonView: cases}
	search := testutil.ArtifactID(t, artifact.KindEvidence, "frozen")
	template := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "image/v1"), map[string]any{"seed": 1, "prompt": "earlier"}))(t)
	in := pilotComparison{Search: search, Build: planTestCommit, Template: template.Descriptor.ID, Negative: r.Negative, Arms: []string{"native", "ridge"}}
	for _, c := range cases {
		pair := r.Development[0]
		pair.Case = testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t)
		in.Pairs = append(in.Pairs, pair)
		in.Draws = append(in.Draws, DevelopmentDraw{Family: "pair", Seed: c.Seed})
		in.Requests = append(in.Requests, []byte(`{"prompt":"`+c.Name+`","seed":8}`))
	}
	profile := testcheck.Must(artifact.JSONContent(comparisonContract, in))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "fresh", Contents: []artifact.Content{profile, template}, Artifacts: []artifact.Descriptor{{ID: search}, {ID: q.slice.Declaration.Protocol.NativeReceipt}}}))(t)
	comp := PilotComparison{ComparisonInputs: ComparisonInputs{Input: profile.Descriptor.ID, Search: search}, release: q, input: in,
		search:  PilotSearch{Receipt: search, Cap: 20, Fixed: pilotChoice{Arm: "ridge", pilotCost: pilotCost{Device: 20}}, Combined: pilotChoice{Arm: "ridge", pilotCost: pilotCost{Device: 15}}},
		pool:    PilotSolve{Input: pool.Input, Pool: []PilotArm{pool.Pool[0], pool.Pool[4]}},
		witness: PilotDraw{Run: testutil.ArtifactID(t, artifact.KindRun, "witness")}}
	if comp.pool.Pool[1].Name != "ridge" || !comp.pool.Pool[1].Eligible {
		t.Fatal("fixture lost its fit")
	}
	raw, _, _, err := media.EncodeUnitRGBPNG([]float32{1, 0, 0}, 1, 1)
	testcheck.NoError(t, err)
	img := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "test/png"}).ContentBytes(raw))(t)
	drawn := 0
	draw := func(_ context.Context, p PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		drawn++
		if p.Total != 4 || p.Index != drawn || len(p.Positive.Hidden) != 3 {
			t.Fatal("incorrect panel or repeated witness", p)
		}
		if p.Index == 3 {
			return artifact.Content{}, 123, time.Nanosecond, errors.New("lost image")
		}
		return img, 123, time.Nanosecond, nil
	}
	check := func(i int, ids []int, rows []float32) error {
		if i < 0 || i > len(cases) || len(ids) != len(rows) {
			return errors.New("fit input leaked")
		}
		return nil
	}
	out := testcheck.Must(comp.Draw(ctx, store, planTestCommit, env, check, pilotOffset(0), pilotOffset(10), draw))(t)
	if drawn != 4 || out.Projection != comp.Input || out.Witness != comp.witness || out.Draws[2].Failure == "" {
		t.Fatal("lost parity, failure or membership", out)
	}
	again := testcheck.Must(comp.Draw(ctx, store, planTestCommit, env, check, nil, nil, draw))(t)
	if drawn != 4 || !reflect.DeepEqual(out, again) {
		t.Fatal("redrew a comparison")
	}
	if _, err := comp.Draw(ctx, store, "1111111111111111111111111111111111111111", env, check, pilotOffset(0), pilotOffset(10), draw); err == nil || drawn != 4 {
		t.Fatal("spent comparison twice", err)
	}
	panel, req, err := comp.comparisonPanel(ctx, store, planTestCommit, env, check, nil, nil, false)
	testcheck.NoError(t, err)
	testcheck.NoError(t, panel.confirmDraws(ctx, store, req, out))
	again.Draws[0].Seed++
	if err := panel.confirmDraws(ctx, store, req, again); err == nil {
		t.Fatal("changed seed accepted")
	}
	overhead := testcheck.Must(panel.preparation(ctx, store))(t)
	if overhead.Device != 2*time.Nanosecond || overhead.Wall <= 0 {
		t.Fatal("failed to separate fit and comparison costs", overhead)
	}
	judged := PilotJudgments{Projection: out.Projection}
	for i, arm := range in.Arms {
		reading := PilotReading{Arm: arm, Plan: testutil.ArtifactID(t, artifact.KindProfile, arm), Report: testutil.ArtifactID(t, artifact.KindEvaluation, arm), Device: time.Nanosecond, Wall: time.Second}
		for _, d := range out.Draws[i*2 : i*2+2] {
			reading.Cases = append(reading.Cases, PilotVerdict{Run: d.Run, Case: d.Case, Family: "pair", Failure: d.Failure})
			if d.Failure != "" {
				reading.Failed++
			}
		}
		judged.Arms = append(judged.Arms, reading)
	}
	result := testcheck.Must(comp.result(out, judged, overhead))(t)
	if result.Comparison.Device != 8*time.Nanosecond || result.Comparison.Failures != 1 || result.Decision != "keep fixed" || result.Saved != 5 || result.Joint.Media != 1 {
		t.Fatal("hidden failure, unsupported gain or duplicate cost", result)
	}
	for name, change := range map[string]func(*PilotReading){
		"total":                 func(r *PilotReading) { r.Joint++ },
		"producer":              func(r *PilotReading) { r.Cases[0].Run = out.Draws[0].Run },
		"failure":               func(r *PilotReading) { r.Cases[0].Failure = "" },
		"arm":                   func(r *PilotReading) { r.Arm = "native" },
		"missing plan":          func(r *PilotReading) { r.Plan = artifact.ID{} },
		"changed shared charge": func(r *PilotReading) { r.Plan = judged.Arms[0].Plan; r.CPU++ },
	} {
		before := judged.Arms[1]
		judged.Arms[1].Cases = slices.Clone(before.Cases)
		change(&judged.Arms[1])
		if _, err := comp.result(out, judged, overhead); err == nil {
			t.Errorf("comparison accepted changed %s", name)
		}
		judged.Arms[1] = before
	}
}
