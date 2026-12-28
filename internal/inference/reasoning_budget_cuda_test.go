//go:build cudatest

package inference

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// TestReasoningLimitAcrossDecodePaths checks the actual continuation from the
// forced tokens, including a close inside a potential verification window.
func TestReasoningLimitAcrossDecodePaths(t *testing.T) {
	ctx := t.Context()
	r := testcheck.Must(openF32FixtureRunner(t, writeHermeticQwen35GGUF(t), OpenOptions{}))(t)
	defer r.Close()
	prompt := []tokenizer.TokenID{1, 4, 5}
	const total = 9
	plain := func(ids []tokenizer.TokenID, n int) []tokenizer.TokenID {
		t.Helper()
		result, _, err := r.Generate(ctx, "", modelapi.GenerateOptions{
			PromptTokenIDs: ids, MaxNewTokens: n, PlainDecode: true, DeviceGreedy: true, ContinueAfterEOG: true,
		})
		testcheck.NoError(t, err)
		return result
	}
	free := plain(prompt, total)
	// Give two IDs absent from the first five greedy tokens the closing
	// marker's control spellings. The weights and hence picks are unchanged.
	var closeIDs []tokenizer.TokenID
	tokens := []string{"a", "b", "c", "d", "e", "f", "g", "h"}
	types := []int32{1, 1, 1, 1, 1, 1, 1, 1}
	for i := range tokens {
		if !slices.Contains(free[len(prompt):len(prompt)+5], tokenizer.TokenID(i)) {
			closeIDs = append(closeIDs, tokenizer.TokenID(i))
			types[i] = 3
			if len(closeIDs) == 2 {
				break
			}
		}
	}
	tokens[closeIDs[0]], tokens[closeIDs[1]] = "</th", "ink>"
	r.vocab = testcheck.Must(tokenizer.Load(&gguf.File{Metadata: []gguf.Metadata{
		gguf.StringMetadata("tokenizer.ggml.model", "llama"),
		testutil.GGUFArray("tokenizer.ggml.tokens", gguf.ValueTypeString, tokens),
		testutil.GGUFArray("tokenizer.ggml.token_type", gguf.ValueTypeInt32, types),
	}}))(t)
	r.file.Metadata = append(r.file.Metadata, gguf.StringMetadata("tokenizer.chat_template", "<think></think>"))
	want := func(limit int) []tokenizer.TokenID {
		read := slices.Concat(free[:len(prompt)+limit], closeIDs)
		return plain(read, total-limit-len(closeIDs))
	}
	options := func(limit int) modelapi.GenerateOptions {
		return modelapi.GenerateOptions{PromptTokenIDs: prompt, MaxNewTokens: total, ReasoningBudget: limit,
			ContinueAfterEOG: true, DeviceGreedy: true, PlainDecode: true}
	}
	const budget = 4
	expected := want(budget)
	for _, draft := range []bool{false, true} {
		for _, sampled := range []bool{false, true} {
			o := options(budget)
			o.PlainDecode, o.SpeculativeDecode = !draft, draft
			if sampled {
				o.Sampler = testcheck.Must(sampling.New(sampling.Config{Temperature: 1, TopK: 1}))(t)
				o.DeviceTopK = true
			}
			drafted := 0
			o.OnDraftSpan = func(n, _ int) { drafted += n }
			var pieces []string
			o.OnToken = func(e modelapi.TokenEvent) error {
				if e.Index != len(pieces) || e.ID != expected[len(prompt)+len(pieces)] {
					return errors.New("token callback disagrees with forced continuation")
				}
				pieces = append(pieces, e.Piece)
				return nil
			}
			ids, _, err := r.Generate(ctx, "", o)
			if err != nil || !slices.Equal(ids, expected) || len(pieces) != total || pieces[budget]+pieces[budget+1] != "</think>" || draft != (drafted > 0) {
				t.Fatalf("draft=%t sampled=%t drafted=%d ids=%v pieces=%q err=%v, want %v", draft, sampled, drafted, ids, pieces, err, expected)
			}
		}
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	o := options(budget)
	o.PlainDecode = false
	seen := 0
	o.OnToken = func(e modelapi.TokenEvent) error {
		seen++
		if e.Index == budget {
			cancel()
		}
		return nil
	}
	if _, _, err := r.Generate(cancelCtx, "", o); !errors.Is(err, context.Canceled) || seen != budget+1 {
		t.Fatalf("cancelled during closing marker, got %d tokens and %v", seen, err)
	}

	// Both rows enter the same step, one closing as the other still thinks.
	wants := [][]tokenizer.TokenID{want(1), expected}
	batch := testcheck.Must(r.NewContinuousBatch(ContinuousBatchOptions{Device: true, MaxSequences: 2}))(t)
	run, stop := context.WithCancel(ctx)
	g := &ContinuousGenerator{runner: r, batch: batch, options: modelapi.ContinuousGeneratorOptions{MaxSequences: 2},
		ctx: run, cancel: stop, submit: make(chan continuousGenerateRequest, 2), done: make(chan struct{})}
	var replies [2]chan continuousGenerateResult
	for i, limit := range []int{1, budget} {
		replies[i] = make(chan continuousGenerateResult, 1)
		g.submit <- continuousGenerateRequest{ctx: ctx, options: options(limit), response: replies[i]}
	}
	go g.run()
	defer func() { testcheck.NoError(t, g.Close()) }()
	for i, reply := range replies {
		got := <-reply
		if got.err != nil || !slices.Equal(got.ids, wants[i]) {
			t.Fatalf("row %d got %v err %v, want %v", i, got.ids, got.err, wants[i])
		}
	}
}
