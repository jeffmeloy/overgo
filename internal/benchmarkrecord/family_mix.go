package benchmarkrecord

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/tokenizer"
)

// FamilyCase is a user turn from one registered benchmark shard.
type FamilyCase struct {
	Family   string
	Case     artifact.ID
	Question string
}

// FamilyModel is the loaded serving path, including its template and tokenizer.
type FamilyModel interface {
	modelapi.Generator
	modelapi.ChatTemplate
	ModelProperties() modelapi.ModelProperties
	TokenizeText(string, bool, bool) ([]tokenizer.TokenID, error)
	RealizedResidency() recipe.RealizedResidency
}

// FamilyTokens keeps recipe's full warm decode budget. A short answer times
// startup instead (Qwen3.8-27B's three tokens read 26 tok/s vs 48.6 at 128).
const FamilyTokens = 128

type familyTurn struct {
	prompt string
	ids    []tokenizer.TokenID
}

// MeasureFamilyMix renders once, then primes and measures each request on the
// same loaded session. Both commands run this exact generation path. A failed
// prime is itself kept and its dependent reading is never attempted.
func MeasureFamilyMix(ctx context.Context, model FamilyModel, cases []FamilyCase, said io.Writer) ([]runrecord.ServingObservation, error) {
	properties := model.ModelProperties()
	if properties.ChatTemplate == "" {
		return nil, errors.New("benchmark: no declared chat template for family requests")
	}
	template, err := artifact.IdentifyBytes(artifact.KindProfile, []byte(properties.ChatTemplate))
	if err != nil {
		return nil, err
	}
	var requests []runrecord.FamilyRequest
	var turns []familyTurn
	for _, c := range cases {
		prompt, err := modelapi.FormatUserTurn(model, c.Question, false)
		if err != nil || strings.TrimSpace(prompt) == "" {
			return nil, errors.Join(err, fmt.Errorf("benchmark: cannot render %s case %s", c.Family, c.Case))
		}
		ids, err := model.TokenizeText(prompt, true, true)
		if err != nil || len(ids) == 0 {
			return nil, errors.Join(err, fmt.Errorf("benchmark: cannot tokenize %s case %s", c.Family, c.Case))
		}
		if limit := int(properties.ContextLength); limit != 0 && len(ids)+FamilyTokens > limit {
			fmt.Fprintf(said, "benchmark: %s case %s excluded, %d prompt + %d output exceeds context %d\n", c.Family, c.Case, len(ids), FamilyTokens, limit)
			continue
		}
		rendered, err := artifact.IdentifyBytes(artifact.KindEvidence, []byte(prompt))
		if err != nil {
			return nil, err
		}
		tokens, err := artifact.JSONID(artifact.KindEvidence, ids)
		if err != nil {
			return nil, err
		}
		requests = append(requests, runrecord.FamilyRequest{
			Family: c.Family, Case: c.Case, Template: template, Prompt: rendered, Tokens: tokens, InputTokens: len(ids), MaxTokens: FamilyTokens,
			Protocol:    "user/think-off/special/greedy/device/continue-after-eog/cache-repeat/v1",
			Temperature: 0, TopK: 0, Seed: 0,
		})
		turns = append(turns, familyTurn{prompt, slices.Clone(ids)})
	}
	mix, err := artifact.JSONID(artifact.KindProfile, requests)
	if err != nil {
		return nil, err
	}
	var attempts []runrecord.ServingObservation
	for i, turn := range turns {
		requests[i].Mix = mix
		for _, measured := range []bool{false, true} {
			attempt, err := turn.run(ctx, model, &requests[i], measured)
			if measured || err != nil {
				attempts = append(attempts, attempt)
			}
			if err != nil {
				return attempts, fmt.Errorf("benchmark: %s case %s (session reused %t): %w", requests[i].Family, requests[i].Case, measured, err)
			}
		}
	}
	return attempts, nil
}

func (turn familyTurn) run(ctx context.Context, model FamilyModel, request *runrecord.FamilyRequest, measured bool) (runrecord.ServingObservation, error) {
	attempt := runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Task: recipe.TaskInference, RealizedResidency: model.RealizedResidency(),
		FamilyRequest: request, SessionReused: measured, Outcome: runrecord.OutcomeSucceeded,
	}
	greedy, err := sampling.New(sampling.Config{Temperature: request.Temperature, TopK: request.TopK, Seed: request.Seed})
	if err != nil {
		return attempt, err
	}
	var walls processmeasure.Walls
	attempt.StartedUnixNS = time.Now().UnixNano()
	clock := processmeasure.NewStopwatch()
	ids, _, err := model.Generate(ctx, turn.prompt, modelapi.GenerateOptions{
		MaxNewTokens: request.MaxTokens, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true,
		CachePrompt: true, ParseSpecial: true, PromptTokenIDs: turn.ids,
		OnPromptEvaluated: func(e modelapi.PromptEvaluation) {
			attempt.Usage.InputTokens, attempt.Usage.CachedTokens = uint64(e.Tokens), uint64(e.Cached)
		},
		OnToken: func(modelapi.TokenEvent) error {
			if attempt.Usage.OutputTokens == 0 {
				attempt.FirstTokenNS = walls.Elapsed(clock)
			}
			attempt.Usage.OutputTokens++
			return nil
		},
	})
	attempt.MeasuredNS = walls.Elapsed(clock)
	if err = errors.Join(err, walls.Err); err == nil && (attempt.FirstTokenNS == 0 || attempt.MeasuredNS <= attempt.FirstTokenNS ||
		attempt.Usage.InputTokens != uint64(len(turn.ids)) || attempt.Usage.CachedTokens > attempt.Usage.InputTokens ||
		attempt.Usage.OutputTokens != uint64(request.MaxTokens) || len(ids) != len(turn.ids)+request.MaxTokens || !slices.Equal(ids[:len(turn.ids)], turn.ids)) {
		err = errors.New("incomplete family timing or token sequence differs from the request")
	}
	if err != nil {
		attempt.Outcome, attempt.Failure = runrecord.OutcomeFailed, "generation_failed"
		if ctx.Err() != nil {
			attempt.Outcome, attempt.Failure = runrecord.OutcomeCancelled, ""
		}
		return attempt, err
	}
	return attempt, nil
}
