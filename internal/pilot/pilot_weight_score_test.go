package pilot

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"reflect"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWeightDepthCountsFamiliesAndProtectsEveryPanel checks exact ordinal
// tails with tied pixels and protects each family even when the net improves.
func TestWeightDepthCountsFamiliesAndProtectsEveryPanel(t *testing.T) {
	t.Parallel()
	x := []float64{0, 0, 1, 1}
	y := []float64{1, 1, 0, 0}
	n := evaluation.GroupedGainRule().FewestFamilies
	a := WeightAudit{Cap: time.Second}
	for i := range n {
		id := fmt.Sprint(i)
		d := testcheck.Must(rankPreview(id, [3][]float64{x, y, x}))(t)
		if d.Pixels != len(x) || d.Tau != [2]float64{-1, 1} || d.Missing != "" {
			t.Fatal("wrong depth order", d)
		}
		a.Depth = append(a.Depth, d)
		a.Retention = append(a.Retention, retainedPair{Family: "other-" + id, Count: 2, Accepted: [2][]bool{{true, false}, {true, true}}})
	}
	a.verdict()
	if a.Decision != "paired gain within measured limits" || a.Order.Tail != 1/float64(int(1)<<n) || a.Order.Wins != n || a.Answers.Wins != n || a.Answers.Ties != n {
		t.Fatal("wrong grouped signs", a.Order, a.Answers, a.Decision)
	}
	// Start each refusal from the same qualifying pair so an earlier
	// failure cannot mask a later guard.
	for _, test := range []struct {
		edit func(*WeightAudit)
		want string
	}{
		{func(v *WeightAudit) { v.Serving[1].Device++ }, "serving cost increased"},
		{func(v *WeightAudit) { v.Serving[1].Peak++ }, "serving cost increased"},
		{func(v *WeightAudit) { v.Depth[0].Tau[0] = 1 }, "inconclusive depth change"},
		{func(v *WeightAudit) {
			for i := range v.Depth {
				v.Depth[i].Tau = [2]float64{1, -1}
			}
		}, "depth loss"},
		{func(v *WeightAudit) { v.Depth[0].Missing = "constant" }, "incomplete paired evidence"},
		{func(v *WeightAudit) { v.Retention[0].Accepted[1] = []bool{false, false} }, "retention loss"},
		{func(v *WeightAudit) { v.Retention[0].Accepted[1] = nil }, "incomplete paired evidence"},
		{func(v *WeightAudit) { v.Cost.Failures++ }, "incomplete paired evidence"},
		{func(v *WeightAudit) { v.Cost.Device = v.Cap + 1 }, "device budget exceeded"},
	} {
		v := a
		v.Depth, v.Retention = slices.Clone(a.Depth), slices.Clone(a.Retention)
		test.edit(&v)
		v.verdict()
		if v.Decision != test.want {
			t.Fatal(test.want, v.Decision)
		}
	}
	constant := testcheck.Must(rankPreview("flat", [3][]float64{x, y, make([]float64, len(x))}))(t)
	if constant.Missing == "" {
		t.Fatal("constant map ranked as a tie")
	}
	if _, err := rankPreview("crop", [3][]float64{x, y, x[1:]}); err == nil {
		t.Fatal("compared a crop")
	}
}

type weightResolver struct {
	pilotAnswerFixture
	refs map[string]evaluation.MediaInput
}

func (r weightResolver) ResolveMedia(_ context.Context, _ evaluation.MediaKind, name string) (evaluation.MediaInput, error) {
	in, ok := r.refs[name]
	if !ok {
		return in, fmt.Errorf("unknown render %s", name)
	}
	return in, nil
}

// TestWeightReplayUsesEveryQuestionAndEveryPixel runs the actual choice
// scorer and preview recorder, then disables both producers for replay.
func TestWeightReplayUsesEveryQuestionAndEveryPixel(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	var desc []artifact.Descriptor
	id := func(kind artifact.Kind, s string) artifact.ID {
		key := testutil.ArtifactID(t, kind, s)
		desc = append(desc, artifact.Descriptor{ID: key})
		return key
	}
	judge := evaluation.MediaRuntime{Model: id(artifact.KindModel, "model"), Recipe: id(artifact.KindRecipe, "judge"), Projection: id(artifact.KindRecipe, "projection")}
	env := planEnvironment(t, "cpu")
	identity := modelrecipe.ProgramIdentity{Model: judge.Model, Definition: id(artifact.KindModelDefinition, "judge"), Recipe: judge.Projection}
	label := testcheck.Must(artifact.JSONID(artifact.KindProfile, judge))(t)
	resolver := weightResolver{pilotAnswerFixture: pilotAnswerFixture{judge: label.String()}, refs: map[string]evaluation.MediaInput{}}
	request := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "template"), map[string]int{"width": 2, "height": 2}))(t)
	p := weightPanel{Base: id(artifact.KindRecipe, "renderer"), Template: request.Descriptor.ID, Judge: judge}
	var pairs [][2]PilotDraw
	var items []evaluation.TIFAItem
	references := map[string]string{}
	for index := range 2 {
		name := fmt.Sprint(index)
		item := evaluation.TIFAItem{ID: name, Caption: name}
		for j := range 1 + 2*index {
			question := fmt.Sprintf("shape-%d?", j)
			if j == 1 {
				question = "sunrise?"
			}
			item.Questions = append(item.Questions, evaluation.TIFAQuestion{Question: question, Choices: []string{"yes", "no"}, Answer: "yes"})
		}
		items = append(items, item)
		p.Retention = append(p.Retention, DevelopmentDraw{Family: name, Item: item})
		var pair [2]PilotDraw
		for k := range pair {
			tag := fmt.Sprintf("%d-%d", index, k)
			d := PilotDraw{Arm: []string{"moss-control", "compiled"}[k], Run: id(artifact.KindRun, tag), Image: id(artifact.KindOutput, tag), Request: id(artifact.KindFile, tag), Case: id(artifact.KindEvidence, tag)}
			resolver.refs[d.Run.DigestHex()] = evaluation.MediaInput{Runtime: judge, Request: d.Request, Content: d.Image, Producer: d.Run, Decode: evaluation.MediaDecode{Format: "image"}}
			pair[k] = d
		}
		pairs = append(pairs, pair)
		references[name] = pair[0].Run.DigestHex()
	}
	stage := id(artifact.KindEvidence, "frozen")
	source := PilotDraw{Arm: "native", Run: id(artifact.KindRun, "source"), Image: id(artifact.KindOutput, "source"), Case: pairs[0][0].Case}
	p.Depth = []DevelopmentDraw{{Family: "depth"}}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture", Artifacts: desc, Contents: []artifact.Content{request}}))(t)
	testcheck.NoError(t, env.Publish(ctx, store, "preview"))
	campaign := testcheck.Must(evaluation.NewCampaign(store, resolver, identity, env, planTestCommit))(t).WithPrompting(evaluation.PromptingChatTemplate)
	suite := testcheck.Must(evaluation.BuildTIFAQuestions(items, references, label.String()))(t)
	baseline := testcheck.Must(campaign.CompileSuite(ctx, testcheck.Must(json.Marshal(suite))(t)))(t).Plan().Bindings()
	judgments, previews := 0, 0
	ask := func(_ context.Context, run func() error) (time.Duration, uint64, error) {
		judgments++
		return 1, 2, run()
	}
	preview := func(_ context.Context, pic PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		previews++
		gray := image.NewGray(image.Rect(0, 0, 2, 2))
		copy(gray.Pix, []byte{0, 0, 255, 255})
		if pic.Index == 2 {
			copy(gray.Pix, []byte{255, 255, 0, 0})
		}
		var data bytes.Buffer
		testcheck.NoError(t, png.Encode(&data, gray))
		return testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "test/preview"}).ContentBytes(data.Bytes()))(t), 1, 1, nil
	}
	run := func(meter judgeMeter, draw pilotRenderer) WeightAudit {
		a := WeightAudit{Build: planTestCommit, Cap: time.Second, Draws: PilotDraws{Draws: []PilotDraw{source}}}
		testcheck.NoError(t, a.judgeRetention(ctx, campaign, baseline, p, pairs, meter))
		testcheck.NoError(t, a.judgeDepth(ctx, store, p, stage, pairs[:1], env, draw))
		return a
	}
	live := run(ask, preview)
	cold := run(nil, nil)
	if !reflect.DeepEqual(live, cold) || judgments != 2 || previews != 3 || live.Cost.Device != 5 || live.Depth[0].Tau != [2]float64{-1, 1} ||
		!reflect.DeepEqual(live.Retention[1].Accepted, [2][]bool{{true, false, true}, {true, false, true}}) {
		t.Fatal("lost a judgment, pixel or charge", live.Depth, live.Retention, live.Cost)
	}
}
