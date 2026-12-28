package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// The pre-scripted turns already close within the requested limit.
func (g *reasoningGenerator) ValidateReasoningBudget(o modelapi.GenerateOptions) error {
	if len(g.pieces) > o.ReasoningBudget {
		return errors.New("script exceeds reasoning budget")
	}
	return nil
}

func (g cancellableThinker) ValidateReasoningBudget(o modelapi.GenerateOptions) error {
	return (&reasoningGenerator{g.fakeGenerator}).ValidateReasoningBudget(o)
}

type budgetGenerator struct {
	*reasoningGenerator
	vocab    *tokenizer.Vocab
	template string
	closeAt  int
}

func (g budgetGenerator) ValidateReasoningBudget(options modelapi.GenerateOptions) error {
	return options.PrepareReasoning(g.template, g.vocab)
}

// Generate proposes a thought until closeAt and answers only after both controls.
func (g budgetGenerator) Generate(ctx context.Context, _ string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if err := options.PrepareReasoning(g.template, g.vocab); err != nil {
		return nil, "", err
	}
	ids := options.PromptTokenIDs
	options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: len(ids)})
	for index := range options.MaxNewTokens {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		id, forced := options.ForcedReasoningToken()
		if !forced {
			switch {
			case index == g.closeAt:
				id = 1
			case index > 0 && ids[len(ids)-1] == 1:
				id = 2
			case index > 0 && ids[len(ids)-1] == 2:
				id = 3
			}
		}
		ids = append(ids, id)
		piece, err := options.TokenEventDecoder(id)
		if err != nil {
			return nil, "", err
		}
		if err := options.OnToken(modelapi.TokenEvent{Index: index, ID: id, Piece: piece}); err != nil {
			return nil, "", err
		}
		if id == 3 {
			break
		}
	}
	return ids, "", nil
}

func TestReasoningBudgetIsEnforcedOrRefused(t *testing.T) {
	t.Parallel()
	vocab := testcheck.Must(tokenizer.Load(&gguf.File{Metadata: []gguf.Metadata{
		gguf.StringMetadata("tokenizer.ggml.model", "llama"),
		testutil.GGUFArray("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{"thought", "</th", "ink>", "answer"}),
		testutil.GGUFArray("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{1, 3, 3, 1}),
	}}))(t)
	for _, stream := range []bool{false, true} {
		generator := budgetGenerator{&reasoningGenerator{&fakeGenerator{}}, vocab, "<think></think>", -1}
		for _, tc := range []struct{ total, budget, closeAt, want int }{
			{1025, 1024, -1, 1022}, // Both controls and one answer token must fit.
			{1040, 1024, -1, 1024},
			{1040, 1030, -1, 1030},
			{1040, 1024, 1023, 1023}, // The first part of the marker lands on the limit.
			{1040, 1024, 2, 2},       // A natural close leaves the answer alone.
		} {
			generator.closeAt = tc.closeAt
			body := strings.NewReplacer("1025", fmt.Sprint(tc.total), "1024", fmt.Sprint(tc.budget)).Replace(thinkingRequest(stream, ""))
			response := serveTestRequest(newThinkingHandler(t, generator), http.MethodPost, "/v1/messages", body)
			output := response.Body.String()
			if response.Code != http.StatusOK || !strings.Contains(output, `"thinking":"`+strings.Repeat("thought", tc.want)+`"`) ||
				!strings.Contains(output, `"text":"answer"`) || !strings.Contains(output, fmt.Sprintf(`"output_tokens":%d`, tc.want+3)) {
				t.Fatalf("stream=%t %+v status=%d body=%.250s", stream, tc, response.Code, output)
			}
		}
		generator.template = "no reasoning syntax"
		for _, unsupported := range []modelapi.Generator{generator, &fakeGenerator{}} {
			handler := newThinkingHandler(t, unsupported)
			response := serveTestRequest(handler, http.MethodPost, "/v1/messages", thinkingRequest(stream, ""))
			if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "budget") || handler.generationRequests.Load() != 0 {
				t.Fatalf("stream=%v unsupported budget started %d generations, status=%d body=%s", stream, handler.generationRequests.Load(), response.Code, response.Body)
			}
		}
		disabled := strings.Replace(thinkingRequest(stream, ""), `"enabled","budget_tokens":1024`, `"disabled"`, 1)
		handler := newThinkingHandler(t, &fakeGenerator{})
		requireStatus(t, serveTestRequest(handler, http.MethodPost, "/v1/messages", disabled), http.StatusOK)
	}
}
