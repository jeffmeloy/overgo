package inference

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func continuousCellFixture() *Runner {
	r := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35", BlockCount: 1}}, model.Weights{Layers: make([]model.LayerWeights, 1)})
	r.cellLayers = []bool{true}
	return r
}

func TestContinuousPrefixByTokenList(t *testing.T) {
	t.Parallel()
	inputs := []SequenceBatchInput{
		{Tokens: []tokenizer.TokenID{1, 2, 3, 4}},
		{Tokens: []tokenizer.TokenID{1, 8}, CachePrompt: true},
		{Tokens: []tokenizer.TokenID{1, 2, 3, 4}, CachePrompt: true},
		{Tokens: []tokenizer.TokenID{1, 2, 3, 5}, CachePrompt: true, MinCacheReuse: 3},
	}
	plan := deviceOutputPlan{}
	i, tokens := promptToRead(inputs, nil, plan)
	if i != 2 || !slices.Equal(tokens, inputs[2].Tokens[:3]) {
		t.Fatalf("reader %d shared %v", i, tokens)
	}
	panel := []SequenceBatchInput{
		{Tokens: []tokenizer.TokenID{4, 8, 7, 1}, CachePrompt: true},
		{Tokens: []tokenizer.TokenID{4, 8, 7, 2}, CachePrompt: true},
		{Tokens: []tokenizer.TokenID{4, 8, 5}, CachePrompt: true},
	}
	if reader, got := promptToRead(panel, nil, plan); reader != 0 || !slices.Equal(got, panel[0].Tokens[:2]) {
		t.Fatalf("shared %v instead of saving four reads across three rows", got)
	}
	panel[1].MinCacheReuse = 3
	if _, got := promptToRead(panel, nil, plan); !slices.Equal(got, panel[0].Tokens[:3]) {
		t.Fatalf("counted reuse below a peer's minimum: %v", got)
	}
	entry := &cachedPrompt{Tokens: tokens, Device: &deviceKVCache{Logits: []float32{1}}}
	inputs[3].MinCacheReuse++
	for i, input := range inputs {
		if matchesPrompt(input, entry, plan) != (i == 2) {
			t.Fatalf("row %d matched across token or policy boundaries", i)
		}
	}
	// Recurrent state cannot be rewound to a shorter matching prompt.
	exact := SequenceBatchInput{Tokens: tokens, CachePrompt: true}
	greedy := deviceOutputPlan{mode: deviceOutputGreedy}
	if !matchesPrompt(exact, entry, plan) || matchesPrompt(exact, entry, greedy) || !matchesPrompt(inputs[2], entry, greedy) {
		t.Fatal("exact match did not require the requested output, or a suffix unnecessarily required it")
	}
	exact.Tokens = tokens[:2]
	if matchesPrompt(exact, entry, plan) {
		t.Fatal("rewound a recurrent state")
	}
	inputs[1].CachePrompt = false
	if _, got := promptToRead(inputs, nil, plan); len(got) != len(inputs[2].Tokens) {
		t.Fatalf("shared below the requested minimum: %v", got)
	}
}

func TestContinuousPrefixHolds(t *testing.T) {
	t.Parallel()
	for _, park := range []bool{false, true} {
		storage := &deviceCacheStorage{refs: 1, cells: &attentionCells{}}
		owner := newDeviceCacheOwner(nil, 1)
		source := &deviceKVCache{storage: storage, owner: owner, Tokens: 2, Position: 2, Logits: []float32{4, 2},
			Keys: []executor.DeviceValue{{Pointer: 7}}, Values: []executor.DeviceValue{{Pointer: 9}}}
		b := &ContinuousBatch{runner: continuousCellFixture(), options: ContinuousBatchOptions{Device: true, MaxSequences: 2},
			sequences: make(map[SequenceID]*continuousSequence), prefix: &cachedPrompt{Tokens: []tokenizer.TokenID{1, 2}, Device: source}}
		ctx := t.Context()
		rows := []SequenceBatchInput{{ID: 1, Tokens: b.prefix.Tokens, CachePrompt: true}, {ID: 2, Tokens: b.prefix.Tokens, CachePrompt: true}}
		if _, err := b.StepHidden(ctx, rows[0]); err == nil {
			t.Fatal("a cached output supplied missing hidden rows")
		}
		got := testcheck.Must(b.Step(ctx, rows))(t)
		got[0].Logits[0] = 0
		if got[0].Cached != 2 || got[1].Cached != 2 || got[1].Logits[0] != 4 || source.Logits[0] != 4 || owner.refs != 3 || storage.holders() != 3 {
			t.Fatalf("bad shared state: %+v refs %d/%d", got, owner.refs, storage.holders())
		}
		if _, err := b.Step(ctx, rows[:1]); err == nil {
			t.Fatal("accepted cache request for an existing sequence")
		}
		testcheck.NoError(t, b.Remove(ctx, 1))
		second := b.sequences[2].device
		if second == source || second.owner != owner || second.storage != storage || second.Keys[0].Pointer != 7 || owner.refs != 2 || storage.holders() != 2 {
			t.Fatal("removing one exact hit lost a peer's recurrent state")
		}
		if park {
			testcheck.NoError(t, b.Remove(ctx, 2))
			testcheck.Must(b.ReleaseDevice(ctx))(t)
		}
		testcheck.NoError(t, b.Close())
		if storage.holders() != 0 || owner.refs != 0 || b.prefix != nil {
			t.Fatal("batch kept prefix state after release")
		}
	}
}

type failingPrefixBatch struct {
	fakeContinuousBatch
	cancel context.CancelFunc
	err    error
	reads  [][]SequenceBatchInput
}

func (b *failingPrefixBatch) Step(ctx context.Context, rows []SequenceBatchInput) ([]SequenceBatchOutput, error) {
	b.reads = append(b.reads, slices.Clone(rows))
	if len(rows) == 2 {
		if b.cancel != nil {
			b.cancel()
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return nil, b.err
	}
	if rows[0].ID == 1 {
		return nil, b.err
	}
	return b.fakeContinuousBatch.Step(ctx, rows)
}

func TestContinuousPrefixWaiterReadsAfterReaderFailure(t *testing.T) {
	for _, cancelReader := range []bool{false, true} {
		r := continuousCellFixture()
		r.vocab = &tokenizer.Vocab{Tokens: []tokenizer.Token{{Text: "x"}, {Text: "a"}, {Text: "b"}}}
		b := &failingPrefixBatch{err: errors.New("failed reader")}
		ctx, cancel := context.WithCancel(t.Context())
		g := &ContinuousGenerator{runner: r, batch: b, options: modelapi.ContinuousGeneratorOptions{MaxSequences: 2},
			ctx: ctx, cancel: cancel, submit: make(chan continuousGenerateRequest, 2), done: make(chan struct{})}
		responses := make([]chan continuousGenerateResult, 2)
		cached := -1
		for i := range responses {
			responses[i] = make(chan continuousGenerateResult, 1)
			request := continuousGenerateRequest{ctx: ctx, response: responses[i], options: modelapi.GenerateOptions{
				CachePrompt: true, MinCacheReuse: 2, MaxNewTokens: 1, PromptTokenIDs: []tokenizer.TokenID{1, 2, tokenizer.TokenID(i)},
			}}
			if i == 0 && cancelReader {
				request.ctx, b.cancel = context.WithCancel(ctx)
			}
			if i == 1 {
				request.options.OnPromptEvaluated = func(e modelapi.PromptEvaluation) { cached = e.Cached }
			}
			g.submit <- request
		}
		go g.run()
		first, second := <-responses[0], <-responses[1]
		testcheck.NoError(t, g.Close())
		want := b.err
		if cancelReader {
			want = context.Canceled
		}
		if !errors.Is(first.err, want) || second.err != nil || len(second.ids) != 4 || cached != 0 || !slices.Equal(b.removed, []SequenceID{2}) {
			t.Fatalf("reader %v, peer %v, cached %d, removed %v", first, second, cached, b.removed)
		}
		got := b.reads[len(b.reads)-1][0]
		if !b.reads[0][1].CachePrompt || b.reads[0][1].MinCacheReuse != 2 || got.CachePrompt || got.MinCacheReuse != 0 ||
			got.ID != 2 || !slices.Equal(got.Tokens, []tokenizer.TokenID{1, 2, 1}) {
			t.Fatalf("waiter reads %+v", b.reads)
		}
	}
}
