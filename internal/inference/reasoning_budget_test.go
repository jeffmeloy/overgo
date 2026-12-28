package inference

import (
	"context"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// The host batch always picks 1. Without any token callback the scheduler
// still has to feed both closing controls and resume sampling after them.
func TestReasoningBudgetWithoutCallback(t *testing.T) {
	r := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35"}}, model.Weights{})
	r.file = &gguf.File{Metadata: []gguf.Metadata{
		gguf.StringMetadata("tokenizer.chat_template", "<think></think>"),
		gguf.StringMetadata("tokenizer.ggml.model", "llama"),
		testutil.GGUFArray("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{"</th", "a", "ink>"}),
		testutil.GGUFArray("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{3, 1, 3}),
	}}
	r.vocab = testcheck.Must(tokenizer.Load(r.file))(t)
	ctx, cancel := context.WithCancel(t.Context())
	batch := &fakeContinuousBatch{}
	g := &ContinuousGenerator{runner: r, batch: batch, ctx: ctx, cancel: cancel, options: modelapi.ContinuousGeneratorOptions{MaxSequences: 1},
		submit: make(chan continuousGenerateRequest, 1), done: make(chan struct{})}
	go g.run()
	defer func() { testcheck.NoError(t, g.Close()) }()
	for _, o := range []modelapi.GenerateOptions{
		{ReasoningBudget: -1, MaxNewTokens: 6},
		{ReasoningBudget: 1},
		{ReasoningBudget: 2, MaxNewTokens: 2},
		{ReasoningBudget: 1, MaxNewTokens: 3},
		{ReasoningBudget: 1, MaxNewTokens: 6, PostSamplingProbabilities: 1},
	} {
		o.PromptTokenIDs = []tokenizer.TokenID{1}
		if _, _, err := g.Generate(ctx, "", o); err == nil || len(batch.stepSizes) > 0 {
			t.Fatalf("incompatible request started %v steps, err %v", batch.stepSizes, err)
		}
	}
	for _, greedy := range []bool{false, true} {
		o := modelapi.GenerateOptions{ReasoningBudget: 2, MaxNewTokens: 6, DeviceGreedy: greedy, PromptTokenIDs: []tokenizer.TokenID{1}}
		ids, _, err := g.Generate(ctx, "", o)
		if err != nil || !slices.Equal(ids, []tokenizer.TokenID{1, 1, 1, 0, 2, 1, 1}) {
			t.Fatalf("greedy=%t returned %v and %v", greedy, ids, err)
		}
	}
}
