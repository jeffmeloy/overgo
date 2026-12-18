package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

type pilotAnswerFixture struct {
	evaluation.Runtime
	judge string
	input evaluation.MediaInput
}

func (f pilotAnswerFixture) Judge() string { return f.judge }

func (pilotAnswerFixture) ChoiceTokens([]string) ([]tokenizer.TokenID, error) {
	return []tokenizer.TokenID{0, 1}, nil
}

func (pilotAnswerFixture) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: 2})
	choice := modelapi.TokenEvent{Piece: "A", Logits: []float32{1, 0}}
	if strings.Contains(prompt, "sunrise?") {
		choice = modelapi.TokenEvent{Piece: "B", Logits: []float32{0, 1}}
	}
	return make([]tokenizer.TokenID, 3), "", options.OnToken(choice)
}

func (f pilotAnswerFixture) ResolveMedia(context.Context, evaluation.MediaKind, string) (evaluation.MediaInput, error) {
	return f.input, nil
}

// TestPilotPanelChargesFailuresAndBindsJudgments runs the independent choice
// scorer, checks that an absent picture still counts and replays without a turn.
func TestPilotPanelChargesFailuresAndBindsJudgments(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	judge := evaluation.MediaRuntime{Model: testutil.ArtifactID(t, artifact.KindModel, "judge"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "judge"), Projection: testutil.ArtifactID(t, artifact.KindRecipe, "projector")}
	var panel MOSSDevelopment
	var draws []PilotDraw
	for _, item := range []evaluation.TIFAItem{
		{ID: "fox", Caption: "a red fox", Questions: []evaluation.TIFAQuestion{
			{Question: "fox?", Choices: []string{"yes", "no"}, Answer: "yes"},
			{Question: "red?", Choices: []string{"yes", "no"}, Answer: "yes"}}},
		{ID: "boat", Caption: "a boat at sunrise", Questions: []evaluation.TIFAQuestion{
			{Question: "boat?", Choices: []string{"yes", "no"}, Answer: "yes"},
			{Question: "sunrise?", Choices: []string{"yes", "no"}, Answer: "yes"}}},
	} {
		panel.Draws = append(panel.Draws, DevelopmentDraw{Family: "test", Item: item})
		draws = append(draws, PilotDraw{Arm: "ridge", Case: testutil.ArtifactID(t, artifact.KindEvidence, item.ID), Run: testutil.ArtifactID(t, artifact.KindRun, item.ID), Request: testutil.ArtifactID(t, artifact.KindFile, item.ID), pilotExpense: pilotExpense{Device: time.Second}})
	}
	draws[0].Failure = "no output"
	draws[1].Image = testutil.ArtifactID(t, artifact.KindOutput, "boat")
	in := evaluation.MediaInput{Content: draws[1].Image, Request: draws[1].Request, Producer: draws[1].Run, Runtime: judge, Decode: evaluation.MediaDecode{Format: "image"}}
	identity := modelrecipe.ProgramIdentity{Model: judge.Model, Definition: testutil.ArtifactID(t, artifact.KindModelDefinition, "judge"), Recipe: judge.Projection}
	var descriptors []artifact.Descriptor
	for _, id := range []artifact.ID{identity.Model, identity.Definition, identity.Recipe, judge.Recipe, in.Request, in.Content, in.Producer} {
		descriptors = append(descriptors, artifact.Descriptor{ID: id})
	}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "judging", Artifacts: descriptors}))(t)
	label := testcheck.Must(artifact.JSONID(artifact.KindProfile, judge))(t)
	runtime := pilotAnswerFixture{judge: label.String(), input: in}
	campaign := testcheck.Must(evaluation.NewCampaign(store, runtime, identity, planEnvironment(t, "cpu"), planTestCommit))(t).WithPrompting(evaluation.PromptingChatTemplate)
	reading, suite, err := panel.questions(draws, judge)
	testcheck.NoError(t, err)
	if len(suite.Cases) != 2 || len(reading.Cases) != 2 || reading.Failed != 1 || reading.Cases[0].Failure == "" {
		t.Fatal("changed failed denominator", reading)
	}
	compiled := testcheck.Must(campaign.CompileSuite(ctx, testcheck.Must(json.Marshal(suite))(t)))(t)
	metered := 0
	meter := func(_ context.Context, run func() error) (time.Duration, uint64, error) {
		metered++
		return time.Nanosecond, 456, run()
	}
	baseline := compiled.Plan().Bindings()
	budgetPanel := drawPanel{report: PilotConditioning{Development: len(draws), Arms: []projectionArm{{Name: "ridge"}}}, budget: 2 * time.Second}
	charged := slices.Clone(draws)
	for i := range charged {
		charged[i].Wall = 2 * time.Second
	}
	if _, err := budgetPanel.judgeArms(ctx, campaign, PilotDraws{Draws: charged}, panel, baseline, PilotJudgments{Judge: judge}, meter); err == nil || !strings.Contains(err.Error(), "budget") || metered != 0 {
		t.Fatal("judged after a failed and a successful draw had spent the allowance", err, metered)
	}
	ask := func(r *PilotReading, rows []PilotDraw) error {
		return r.judge(ctx, campaign, suite, rows, judge, baseline, meter)
	}
	for _, field := range []*artifact.ID{&baseline.Environment, &baseline.Execution, &baseline.Scorer} {
		held := *field
		*field = artifact.ID{}
		if err := ask(&reading, draws); err == nil || metered != 0 {
			t.Fatal("spent a turn on a changed judgment contract", err)
		}
		*field = held
	}
	testcheck.NoError(t, ask(&reading, draws))
	if reading.Photo != 1 || reading.Spatial != 0 || reading.Joint != 0 || !reading.Cases[1].Photo || reading.Device != time.Nanosecond || reading.Peak != 456 || !reading.Report.Valid() {
		t.Fatal("scored a failure or changed question order", reading)
	}
	replay, _, err := panel.questions(draws, judge)
	testcheck.NoError(t, err)
	testcheck.NoError(t, ask(&replay, draws))
	if metered != 1 || !reflect.DeepEqual(replay, reading) {
		t.Fatal("repeated judgment or lost its cost", metered, replay)
	}
	for _, change := range []func(*PilotDraw){
		func(d *PilotDraw) { d.Request = draws[0].Request }, func(d *PilotDraw) { d.Run = draws[0].Run }, func(d *PilotDraw) { d.Image = testutil.ArtifactID(t, artifact.KindOutput, "foreign") },
	} {
		other := slices.Clone(draws)
		change(&other[1])
		if err := ask(&replay, other); err == nil || metered != 1 {
			t.Fatal("judged changed producer or immutable input", err)
		}
	}
	suite.Cases[0].Name += "-failure"
	if err := reading.judge(ctx, campaign, suite, draws, judge, baseline, nil); err == nil || !strings.Contains(err.Error(), "no recorded") {
		t.Fatal("offline search attempted to ask an unseen question", err)
	}
	meter = func(context.Context, func() error) (time.Duration, uint64, error) {
		metered++
		return time.Nanosecond, 123, errors.New("projector failed")
	}
	for range 2 {
		failed, _, err := panel.questions(draws, judge)
		testcheck.NoError(t, err)
		if err := ask(&failed, draws); err == nil || !strings.Contains(err.Error(), "projector failed") || metered != 2 ||
			failed.Device != time.Nanosecond || failed.Peak != 123 || failed.Wall <= 0 || failed.Report.Valid() {
			t.Fatal("discarded or repeated failed judgment", failed, metered, err)
		}
	}
}
