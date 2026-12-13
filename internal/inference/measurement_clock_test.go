package inference

import (
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestPromptMeasurementClock(t *testing.T) {
	path := testutil.HermeticLlamaGGUF(t, 16)
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, path, OpenOptions{}, recipe.ResidencyHostReference))(t)
	defer runner.Close()
	sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	for _, cached := range []bool{false, true} {
		var measured modelapi.PromptEvaluation
		calls := 0
		before := testcheck.Must(processmeasure.Counter())(t)
		ids, _, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{PromptTokenIDs: []tokenizer.TokenID{1, 4}, MaxNewTokens: 2, ContinueAfterEOG: true, CachePrompt: cached, Sampler: sampler, OnPromptEvaluated: func(value modelapi.PromptEvaluation) { measured = value; calls++ }})
		after, clockErr := processmeasure.Counter()
		if err != nil || clockErr != nil {
			t.Fatalf("generation: %v; clock: %v", err, clockErr)
		}
		if calls != 1 || measured.Tokens != 2 || measured.Duration <= 0 || measured.Duration > after-before || len(ids) < 2 {
			t.Fatalf("prompt measurement %+v calls=%d generated=%v wall=%s", measured, calls, ids, after-before)
		}
	}
}
