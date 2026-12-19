// Package pilottest records evaluations of a stand-in model, for tests of what is read back from stored evidence.
package pilottest

import (
	"context"
	"encoding/json"
	"maps"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// rightAnswer is what each recorded case asks for.
const rightAnswer = "right"

// answerer answers each case, whose prompt is its name, right where it says so.
type answerer struct {
	evaluation.Runtime
	right map[string]bool
}

// Generate answers prompt right or wrong, in the one token an evaluation reads its answer from.
func (a answerer) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	answer := "wrong"
	if a.right[prompt] {
		answer = rightAnswer
	}
	return []tokenizer.TokenID{0}, answer, options.OnToken(modelapi.TokenEvent{Piece: answer})
}

// RecordAnswers evaluates a stand-in model under recipe at build in environment on one case for each name of right,
// answered right where it says so, and returns the evaluation record its answers are read from (evaluation.CaseOutcomes).
// source names the suite, so two readings of one model keep records of their own.
func RecordAnswers(t testing.TB, store *overgodb.Store, recipe artifact.ID, environment runrecord.Environment, build, source string, right map[string]bool) artifact.ID {
	t.Helper()
	identity := modelrecipe.ProgramIdentity{
		Model: testutil.ArtifactID(t, artifact.KindModel, "answerer"), Definition: testutil.ArtifactID(t, artifact.KindModelDefinition, "answerer"), Recipe: recipe,
	}
	for _, id := range []artifact.ID{identity.Model, identity.Definition, identity.Recipe} {
		testutil.PublishArtifact(t, store, id)
	}
	suite := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture/answers/v1", Source: source, Transforms: []string{evaluation.TransformTrimSpace}}
	for _, name := range slices.Sorted(maps.Keys(right)) {
		suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{Name: name, Prompt: name, MaxTokens: 1, Answers: []string{rightAnswer}})
	}
	campaign := testcheck.Must(evaluation.NewCampaign(store, answerer{right: right}, identity, environment, build))(t)
	compiled := testcheck.Must(campaign.CompileSuite(t.Context(), testcheck.Must(json.Marshal(suite))(t)))(t)
	return testcheck.Must(campaign.Evaluate(t.Context(), compiled))(t).Evaluation
}
