package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWeightDrawsBindPairSourceBudgetAndReplay checks the shared picture,
// order, immutable build and the cost of a resumed partial pass.
func TestWeightDrawsBindPairSourceBudgetAndReplay(t *testing.T) {
	t.Parallel()
	type renderer interface {
		renderWeights(context.Context, artifact.Repository, artifact.ID, artifact.ID, string, runrecord.Environment, time.Duration, pilotRenderer) (PilotDraws, error)
	}
	ctx := t.Context()
	q, r := pilotFixture(t)
	store, env := pilotStore(t, &q, r)
	n := evaluation.GroupedGainRule().FewestFamilies
	sample := TIFASample{Cases: 1, Eligible: 1 + 2*n}
	for i := range sample.Eligible {
		name := fmt.Sprintf("family-%d", i)
		sample.Items = append(sample.Items, evaluation.TIFAItem{ID: name, Caption: "picture " + name, Questions: []evaluation.TIFAQuestion{{Question: "really?", Choices: []string{"yes", "no"}, Answer: "yes"}}})
	}
	sample.Items, sample.remaining = sample.Items[:1], sample.Items[1:]
	template := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "native-input"), map[string]any{"prompt": "development", "seed": 42, "width": 1024}))(t)
	makeDoc := func(name string) artifact.Content {
		return testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "fixture"), name))(t)
	}
	base, pack := makeDoc("base"), makeDoc("package")
	estimator := testutil.ArtifactID(t, artifact.KindFile, "estimator")
	p := weightPanel{Base: q.slice.Declaration.Native.Recipe, Template: template.Descriptor.ID, Package: pack.Descriptor.ID}
	p.Control = testutil.ArtifactID(t, artifact.KindProfile, "control")
	p.Scorecard = testutil.ArtifactID(t, artifact.KindProfile, "other")
	p.Graph = testutil.ArtifactID(t, artifact.KindProfile, "graph")
	p.Teacher = testutil.ArtifactID(t, artifact.KindFile, "teacher")
	p.Adapter = testutil.ArtifactID(t, artifact.KindFile, "candidate")
	p.Build = planTestCommit
	p.Judge = evaluation.MediaRuntime{Model: testutil.ArtifactID(t, artifact.KindModel, "judge"), Recipe: q.slice.Declaration.Control.Recipe, Projection: q.slice.Declaration.Native.Recipe}
	var err error
	p.Depth, p.Retention, p.SourceSeeds, err = sample.weightDraws(sample.remaining)
	testcheck.NoError(t, err)
	panel := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindProfile, "overgo/pilot-weight-panel/v1"), p))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "weight-fixture", Contents: []artifact.Content{panel, template, pack, base}}))(t)
	render, ok := any(p).(renderer)
	if !ok {
		t.Fatal("no paired weight renderer")
	}
	pairs := slices.Concat(p.Depth, p.Retention)
	var sources []artifact.ID
	calls := 0
	draw := func(_ context.Context, pic PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		calls++
		var v struct {
			Prompt, Adapter string
			Seed            uint64
			Width           int
			Control         *struct{ Picture string }
		}
		testcheck.NoError(t, json.Unmarshal(pic.Request, &v))
		if pic.Total != 5*n || pic.Index != calls || v.Width != 1024 {
			t.Fatal("lost order or settings", pic.Index, calls)
		}
		i := calls - 1
		if i < n {
			if v.Prompt != p.Depth[i].Item.Caption || v.Seed != p.SourceSeeds[i] || v.Adapter != "" || v.Control != nil {
				t.Fatal("changed native source", i)
			}
		} else {
			pair := (i - n) / 2
			arm := []string{"moss-control", "compiled"}[(i-n+pair)%2]
			if v.Prompt != sample.remaining[pair].Caption || v.Seed != pairs[pair].Seed || v.Adapter != arm {
				t.Fatal("unpaired", i, v)
			}
			if pair < n && (v.Control == nil || v.Control.Picture != sources[pair].String()) || pair >= n && v.Control != nil {
				t.Fatal("wrong depth reference", i)
			}
			if i == n+1 {
				return artifact.Content{}, 2, time.Nanosecond, errors.New("miss")
			}
		}
		raw, _, _, err := media.EncodeUnitRGBPNG([]float32{float32(calls) / float32(pic.Total), 1, 0}, 1, 1)
		testcheck.NoError(t, err)
		image := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "test/png"}).ContentBytes(raw))(t)
		if i < n {
			sources = append(sources, image.Descriptor.ID)
		}
		return image, 2, time.Nanosecond, nil
	}
	run := func(build string, depth artifact.ID, limit time.Duration, draw pilotRenderer) (PilotDraws, error) {
		return render.renderWeights(ctx, store, base.Descriptor.ID, depth, build, env, limit, draw)
	}
	if _, err := run(planTestCommit, estimator, time.Second, nil); err == nil {
		t.Fatal("fabricated replay")
	}
	other := p
	other.SourceSeeds = slices.Clone(p.SourceSeeds)
	other.SourceSeeds[0] = p.Depth[0].Seed
	if _, err := any(other).(renderer).renderWeights(ctx, store, base.Descriptor.ID, estimator, planTestCommit, env, time.Second, draw); err == nil || calls != 0 {
		t.Fatal("opened a trial with reused noise")
	}
	sub, cancel := context.WithCancel(ctx)
	defer cancel()
	partial, err := render.renderWeights(sub, store, base.Descriptor.ID, estimator, planTestCommit, env, time.Second, func(ctx context.Context, pic PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		if pic.Index == n {
			cancel()
		}
		return draw(ctx, pic)
	})
	if !errors.Is(err, context.Canceled) || len(partial.Draws) != n || calls != n {
		t.Fatal("lost prefix", calls, err)
	}
	if _, err := run(strings.Repeat("b", 40), estimator, time.Second, draw); err == nil || calls != n {
		t.Fatal("reopened with a new build")
	}
	if _, err := run(planTestCommit, testutil.ArtifactID(t, artifact.KindFile, "other"), time.Second, draw); err == nil || calls != n {
		t.Fatal("reopened with a new estimator")
	}
	if _, err := run(planTestCommit, estimator, 2*time.Second, draw); err == nil || calls != n {
		t.Fatal("increased the cap")
	}
	result := testcheck.Must(run(planTestCommit, estimator, time.Second, draw))(t)
	if calls != 5*n || len(result.Draws) != calls || result.Draws[n+1].Failure != "miss" ||
		result.Draws[n].Case != result.Draws[n+1].Case || result.Draws[n].Request == result.Draws[n+1].Request {
		t.Fatal("changed pair or lost miss", calls)
	}
	replay := testcheck.Must(run(planTestCommit, estimator, time.Second, nil))(t)
	if !reflect.DeepEqual(result, replay) {
		t.Fatal("changed replay")
	}
	limited := makeDoc("different budget")
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "cap-fixture", Contents: []artifact.Content{limited}}))(t)
	calls = 0
	for range 2 {
		got, err := render.renderWeights(ctx, store, limited.Descriptor.ID, estimator, planTestCommit, env, time.Nanosecond, draw)
		if err == nil || !strings.Contains(err.Error(), "budget") || calls != 1 || len(got.Draws) != 1 {
			t.Fatal("ignored incurred costs", calls, err)
		}
	}
	noSource := makeDoc("failed native source")
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "missing-source", Contents: []artifact.Content{noSource}}))(t)
	loseFirst := func(ctx context.Context, pic PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		if pic.Index == 1 {
			return artifact.Content{}, 2, time.Nanosecond, errors.New("no source")
		}
		var req struct{ Prompt string }
		testcheck.NoError(t, json.Unmarshal(pic.Request, &req))
		if req.Prompt == p.Depth[0].Item.Caption {
			t.Fatal("replaced a missing source with an uncontrolled draw")
		}
		return testcheck.Must(artifact.RequireTypedContent(ctx, store, sources[1]))(t), 2, time.Nanosecond, nil
	}
	missing := testcheck.Must(render.renderWeights(ctx, store, noSource.Descriptor.ID, estimator, planTestCommit, env, time.Second, loseFirst))(t)
	if len(missing.Draws) != 5*n-2 || missing.Draws[0].Failure != "no source" {
		t.Fatal("a failed native draw excludes exactly its two dependent requests")
	}
	// Every retained source and controlled output deliberately has the
	// same pixels. The two runs must name the right producer anyway.
	for _, d := range missing.Draws[n : n+2] {
		run := testcheck.Must(runrecord.RequireExactRun(ctx, store, d.Run))(t)
		if d.Image != missing.Draws[1].Image || !slices.Contains(run.Inputs, missing.Draws[1].Run) {
			t.Fatal("lost the source of a byte-identical result", d.Run)
		}
	}
}
