package inference

import (
	"cmp"
	"context"
	"errors"
	"runtime"
	"slices"
	"sync"
	"testing"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

type fakeContinuousBatch struct {
	mu        sync.Mutex
	stepSizes []int
	greedy    int
	removed   []SequenceID
	stepOnce  sync.Once
	started   chan struct{}
	proceed   chan struct{}
}

func (f *fakeContinuousBatch) Step(
	_ context.Context,
	inputs []SequenceBatchInput,
) ([]SequenceBatchOutput, error) {
	return f.step(inputs, false), nil
}

func (f *fakeContinuousBatch) StepGreedy(
	_ context.Context,
	inputs []SequenceBatchInput,
) ([]SequenceBatchOutput, error) {
	return f.step(inputs, true), nil
}

func (f *fakeContinuousBatch) step(inputs []SequenceBatchInput, greedy bool) []SequenceBatchOutput {
	f.mu.Lock()
	f.stepSizes = append(f.stepSizes, len(inputs))
	if greedy {
		f.greedy++
	}
	f.mu.Unlock()
	if f.started != nil {
		f.stepOnce.Do(func() {
			close(f.started)
			<-f.proceed
		})
	}
	outputs := make([]SequenceBatchOutput, len(inputs))
	for index, input := range inputs {
		outputs[index] = SequenceBatchOutput{ID: input.ID, Logits: []float32{0, 4, 1}, Token: 1}
	}
	return outputs
}

func (f *fakeContinuousBatch) Remove(_ context.Context, id SequenceID) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.removed = append(f.removed, id)
	return nil
}

func (*fakeContinuousBatch) Close() error { return nil }

func (*fakeContinuousBatch) ReleaseDevice(context.Context) (func(context.Context) error, error) {
	return nil, nil
}

func TestContinuousGeneratorFusesAndShrinksActiveSet(t *testing.T) {
	vocab := &tokenizer.Vocab{
		Tokens: []tokenizer.Token{
			{Text: "z", Type: tokenizer.TokenNormal},
			{Text: "a", Type: tokenizer.TokenNormal},
			{Text: "p", Type: tokenizer.TokenNormal},
		},
		EOS: tokenizer.NullToken, EOT: tokenizer.NullToken, EOM: tokenizer.NullToken,
	}
	batch := &fakeContinuousBatch{}
	ctx, cancel := context.WithCancel(t.Context())
	runner := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35"}}, model.Weights{})
	runner.vocab = vocab
	generator := &ContinuousGenerator{
		runner: runner, batch: batch,
		options: modelapi.ContinuousGeneratorOptions{MaxSequences: 2},
		ctx:     ctx, cancel: cancel,
		submit: make(chan continuousGenerateRequest, 2), done: make(chan struct{}),
	}
	type outcome struct {
		ids []tokenizer.TokenID
		err error
	}
	results := make(chan outcome, 2)
	for _, count := range []int{1, 2} {
		go func() {
			sampler, err := sampling.New(sampling.Config{Temperature: 0})
			if err != nil {
				results <- outcome{err: err}
				return
			}
			options := modelapi.GenerateOptions{
				MaxNewTokens: count, Sampler: sampler, DeviceGreedy: true,
				PromptTokenIDs: []tokenizer.TokenID{2},
			}
			if count == 1 {
				options.MaxNewTokens = 3
				options.ShouldStop = func(modelapi.TokenEvent) bool { return true }
			}
			ids, _, err := generator.Generate(t.Context(), "", options)
			results <- outcome{ids: ids, err: err}
		}()
	}
	// Both requests queue once their goroutines have run; the scheduler,
	// not a clock, paces the look.
	for len(generator.submit) != 2 {
		runtime.Gosched()
	}
	go generator.run()
	got := []int{}
	for range 2 {
		result := <-results
		if result.err != nil {
			t.Fatal(result.err)
		}
		got = append(got, len(result.ids))
	}
	slices.Sort(got)
	if !slices.Equal(got, []int{2, 3}) {
		t.Fatalf("result lengths = %v", got)
	}
	batch.mu.Lock()
	stepSizes := append([]int(nil), batch.stepSizes...)
	removed := append([]SequenceID(nil), batch.removed...)
	greedy := batch.greedy
	batch.mu.Unlock()
	if !slices.Equal(stepSizes, []int{2, 1}) {
		t.Fatalf("step sizes = %v", stepSizes)
	}
	if len(removed) != 2 {
		t.Fatalf("removed = %v", removed)
	}
	if greedy != 2 {
		t.Fatalf("device-greedy steps = %d, want 2", greedy)
	}
	testcheck.NoError(t, generator.Close())
}

func TestGenerationFixedBudgetPreservesGreedyAndExplicitStops(t *testing.T) {
	callbackError := errors.New("callback stopped measurement")
	for _, test := range []struct {
		name             string
		continueAfterEOG bool
		stopSequence     bool
		stopCallback     bool
		failCallback     bool
		wantTokens       int
	}{
		{name: "natural EOS", wantTokens: 1},
		{name: "full budget", continueAfterEOG: true, wantTokens: 4},
		{name: "explicit sequence", continueAfterEOG: true, stopSequence: true, wantTokens: 2},
		{name: "explicit callback", continueAfterEOG: true, stopCallback: true, wantTokens: 1},
		{name: "callback error", continueAfterEOG: true, failCallback: true, wantTokens: 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancelCause := context.WithCancelCause(t.Context())
			cancel := func() { cancelCause(context.Canceled) }
			defer cancel()
			runner := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35"}}, model.Weights{})
			runner.vocab = &tokenizer.Vocab{Tokens: []tokenizer.Token{
				{Text: "z", Type: tokenizer.TokenNormal}, {Text: "a", Type: tokenizer.TokenNormal}, {Text: "p", Type: tokenizer.TokenNormal},
			}, EOS: 1, EOT: tokenizer.NullToken, EOM: tokenizer.NullToken}
			batch := &fakeContinuousBatch{}
			generator := &ContinuousGenerator{runner: runner, batch: batch,
				options: modelapi.ContinuousGeneratorOptions{MaxSequences: 1}, ctx: ctx, cancel: cancel,
				submit: make(chan continuousGenerateRequest, 1), done: make(chan struct{})}
			go generator.run()
			t.Cleanup(testutil.Closer(t, generator))
			sampler := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
			observed := 0
			options := modelapi.GenerateOptions{MaxNewTokens: 4, Sampler: sampler, DeviceGreedy: true,
				ContinueAfterEOG: test.continueAfterEOG, PromptTokenIDs: []tokenizer.TokenID{2},
				OnToken: func(event modelapi.TokenEvent) error {
					observed++
					if event.ID != 1 {
						t.Errorf("greedy winner changed: %d", event.ID)
					}
					if test.failCallback {
						return callbackError
					}
					return nil
				}}
			if test.stopSequence {
				options.StopSequences = []string{"aa"}
			}
			if test.stopCallback {
				options.ShouldStop = func(modelapi.TokenEvent) bool { return true }
			}
			ids, _, err := generator.Generate(t.Context(), "", options)
			if test.failCallback {
				if !errors.Is(err, callbackError) {
					t.Fatalf("callback error lost: %v", err)
				}
			} else if err != nil || len(ids) != test.wantTokens+len(options.PromptTokenIDs) {
				t.Fatalf("generation tokens=%v err=%v", ids, err)
			}
			batch.mu.Lock()
			greedy := batch.greedy
			batch.mu.Unlock()
			if observed != test.wantTokens || greedy != test.wantTokens {
				t.Fatalf("output/greedy steps=%d/%d want=%d", observed, greedy, test.wantTokens)
			}
		})
	}
}

func TestContinuousGeneratorRejectsUncompiledRequestPolicy(t *testing.T) {
	generator := &ContinuousGenerator{runner: &Runner{}}
	opts := modelapi.GenerateOptions{CachePrompt: true, MinCacheReuse: 2}
	if err := generator.validateOptions(opts); err == nil {
		t.Fatal("uncompiled request policy accepted")
	}
	generator.runner = continuousCellFixture()
	testcheck.NoError(t, generator.validateOptions(opts))
	opts.MinCacheReuse = -1
	if err := generator.validateOptions(opts); err == nil {
		t.Fatal("negative minimum accepted")
	}
}

func TestContinuousStatesUseDeviceTopKRequiresUniformSafePrefix(t *testing.T) {
	makeState := func(config sampling.Config) *continuousGenerateState {
		if config.Samplers == nil {
			config.Samplers = []sampling.SamplerStage{sampling.SamplerTopK, sampling.SamplerTemperature}
		}
		sampler := testcheck.Must(sampling.New(config))(t)
		return &continuousGenerateState{request: continuousGenerateRequest{options: modelapi.GenerateOptions{
			Sampler: sampler, DeviceTopK: true,
		}}}
	}
	states := []*continuousGenerateState{
		makeState(sampling.Config{Temperature: 0.8, TopK: 3}),
		makeState(sampling.Config{Temperature: 0.7, TopK: 3}),
	}
	if limit, ok := continuousStatesUseDeviceTopK(states, 5); !ok || limit != 3 {
		t.Fatalf("device top-K = %d, %v", limit, ok)
	}
	states[1] = makeState(sampling.Config{Temperature: 0.8, TopK: 2})
	if _, ok := continuousStatesUseDeviceTopK(states, 5); ok {
		t.Fatal("mixed top-K limits were accepted")
	}
	states[1] = makeState(sampling.Config{
		Temperature: 0.8, TopK: 3, RepeatLastN: -1, RepeatPenalty: 1.1,
		Samplers: []sampling.SamplerStage{
			sampling.SamplerPenalties, sampling.SamplerTopK, sampling.SamplerTemperature,
		},
	})
	if _, ok := continuousStatesUseDeviceTopK(states, 5); ok {
		t.Fatal("penalized sampler was accepted")
	}
}

func TestContinuousGeneratorCancelsOneFusedSequence(t *testing.T) {
	vocab := &tokenizer.Vocab{
		Tokens: []tokenizer.Token{
			{Text: "z", Type: tokenizer.TokenNormal},
			{Text: "a", Type: tokenizer.TokenNormal},
			{Text: "p", Type: tokenizer.TokenNormal},
		},
		EOS: tokenizer.NullToken, EOT: tokenizer.NullToken, EOM: tokenizer.NullToken,
	}
	batch := &fakeContinuousBatch{started: make(chan struct{}), proceed: make(chan struct{})}
	ctx, stop := context.WithCancel(t.Context())
	runner := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35"}}, model.Weights{})
	runner.vocab = vocab
	generator := &ContinuousGenerator{
		runner: runner, batch: batch,
		options: modelapi.ContinuousGeneratorOptions{MaxSequences: 2},
		ctx:     ctx, cancel: stop,
		submit: make(chan continuousGenerateRequest, 2), done: make(chan struct{}),
	}
	cancelled, cancel := context.WithCancel(t.Context())
	results := make(chan error, 2)
	for index := range 2 {
		requestCtx := t.Context()
		if index == 0 {
			requestCtx = cancelled
		}
		go func() {
			sampler, err := sampling.New(sampling.Config{Temperature: 0})
			if err == nil {
				_, _, err = generator.Generate(requestCtx, "", modelapi.GenerateOptions{
					MaxNewTokens: 2, Sampler: sampler,
					PromptTokenIDs: []tokenizer.TokenID{2},
				})
			}
			results <- err
		}()
	}
	for len(generator.submit) != 2 {
		runtime.Gosched()
	}
	go generator.run()
	<-batch.started
	cancel()
	close(batch.proceed)
	errs := []error{<-results, <-results}
	cancelledCount := 0
	for _, err := range errs {
		if errors.Is(err, context.Canceled) {
			cancelledCount++
		} else if err != nil {
			t.Fatal(err)
		}
	}
	if cancelledCount != 1 {
		t.Fatalf("cancelled results = %d", cancelledCount)
	}
	batch.mu.Lock()
	stepSizes := append([]int(nil), batch.stepSizes...)
	batch.mu.Unlock()
	if !slices.Equal(stepSizes, []int{2, 1}) {
		t.Fatalf("step sizes = %v", stepSizes)
	}
	testcheck.NoError(t, generator.Close())
}

// codebookBatch is a host batch stub that answers as the card does over raw logits in which an excluded codebook token
// leads: a whole row is masked as the runner reads one (finalizeLogits), and a greedy or top-K step selects over the
// raw row, which no mask reaches.
type codebookBatch struct {
	runner        *Runner
	raw           []float32
	mu            sync.Mutex
	greedy, topKs int
}

func (b *codebookBatch) Step(_ context.Context, inputs []SequenceBatchInput) ([]SequenceBatchOutput, error) {
	return b.outputs(inputs, func(output *SequenceBatchOutput) {
		output.Logits = b.runner.finalizeLogits(slices.Clone(b.raw))
	}), nil
}

func (b *codebookBatch) StepGreedy(_ context.Context, inputs []SequenceBatchInput) ([]SequenceBatchOutput, error) {
	b.mu.Lock()
	b.greedy++
	b.mu.Unlock()
	return b.outputs(inputs, func(output *SequenceBatchOutput) {
		output.Token = b.ranked()[0].ID
	}), nil
}

func (b *codebookBatch) StepTopK(_ context.Context, inputs []SequenceBatchInput, topK uint32) ([]SequenceBatchOutput, error) {
	b.mu.Lock()
	b.topKs++
	b.mu.Unlock()
	return b.outputs(inputs, func(output *SequenceBatchOutput) {
		output.Candidates = b.ranked()[:topK]
	}), nil
}

// ranked is the raw row's candidates, the highest logit first.
func (b *codebookBatch) ranked() []LogitCandidate {
	candidates := make([]LogitCandidate, len(b.raw))
	for id, logit := range b.raw {
		candidates[id] = LogitCandidate{ID: tokenizer.TokenID(id), Logit: logit}
	}
	slices.SortStableFunc(candidates, func(left, right LogitCandidate) int { return cmp.Compare(right.Logit, left.Logit) })
	return candidates
}

func (b *codebookBatch) outputs(inputs []SequenceBatchInput, fill func(*SequenceBatchOutput)) []SequenceBatchOutput {
	outputs := make([]SequenceBatchOutput, len(inputs))
	for index, input := range inputs {
		outputs[index] = SequenceBatchOutput{ID: input.ID}
		fill(&outputs[index])
	}
	return outputs
}

func (*codebookBatch) Remove(context.Context, SequenceID) error { return nil }

func (*codebookBatch) Close() error { return nil }

func (*codebookBatch) ReleaseDevice(context.Context) (func(context.Context) error, error) {
	return nil, nil
}

// TestDeviceSelectionHonorsOutputExclusions gives the excluded codebook token 2 the highest raw logit (SQA-784): on a
// runner that excludes it, every path that would select on the card reads the masked row instead and chooses text
// token 3, the best one allowed: a greedy request's argmax (deviceGreedyOn, which a lazy grammar's transitions and the
// speculative span's drawing read too), the top K a sampled request draws from (sampledTopK), a continuous batch's
// StepGreedy and StepTopK, and a batch stepped by its own caller. With no exclusions the card selects where it did, and chooses 2. Strata's round reads the
// same predicate (strataRoundOn) but needs Flash-Next's residency, which no host runner holds.
func TestDeviceSelectionHonorsOutputExclusions(t *testing.T) {
	vocab := codebookVocab()
	pieces := make([][]byte, vocab.Len())
	for id, token := range vocab.Tokens {
		pieces[id] = []byte(token.Text)
	}
	grammars := testcheck.Must(sampling.NewGBNFVocabulary(pieces, nil, nil))(t)
	lazy := testcheck.Must(grammars.Compile(`root ::= "text-a"`, "root", sampling.GBNFLazyOptions{Enabled: true, Patterns: []string{"text-a"}}))(t)
	raw := []float32{1, 3, 5, 2}
	for _, excluded := range []bool{true, false} {
		runner := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35", VocabularySize: uint32(vocab.Len())}}, model.Weights{})
		runner.vocab = vocab
		want := tokenizer.TokenID(2)
		if excluded {
			runner.outputExclusions, want = vocab.NonTextGenerationRanges(), 3
		}
		greedy := modelapi.GenerateOptions{MaxNewTokens: 1, PromptTokenIDs: []tokenizer.TokenID{0}, DeviceGreedy: true,
			Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)}
		bounded := modelapi.GenerateOptions{MaxNewTokens: 1, PromptTokenIDs: []tokenizer.TokenID{0}, DeviceTopK: true,
			Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 1, TopK: 1}))(t)}
		triggered := modelapi.GenerateOptions{DeviceGreedy: true, Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0, GBNF: lazy}))(t)}
		if !triggered.Sampler.GreedyUntilTrigger() {
			t.Fatal("the lazy grammar's sampler is not greedy until its trigger")
		}
		for name, options := range map[string]modelapi.GenerateOptions{"greedy": greedy, "lazy grammar": triggered} {
			if got := runner.deviceGreedyOn(options); got != !excluded {
				t.Errorf("exclusions %t: a %s request selects on the card: %t", excluded, name, got)
			}
		}
		if limit := runner.sampledTopK(bounded); (limit != 0) == excluded {
			t.Errorf("exclusions %t: a bounded request's rows come down as the top %d", excluded, limit)
		}
		// The host's choice from the row the runner reads: a speculative span's drawn rows and a plain step's.
		event := testcheck.Must(runner.sampleGenerationRow(runner.finalizeLogits(slices.Clone(raw)), nil, nil, greedy))(t)
		if event.ID != want {
			t.Errorf("exclusions %t: the host chose %d from the row the runner reads, want %d", excluded, event.ID, want)
		}
		if excluded {
			// A caller that steps a batch itself (cmd/benchmark) is refused a selection on the card.
			cardBatch, inputs := &ContinuousBatch{runner: runner}, []SequenceBatchInput{{ID: 1, Tokens: []tokenizer.TokenID{0}}}
			if _, err := cardBatch.StepGreedy(t.Context(), inputs); !errors.Is(err, errCardSelectsExcluded) {
				t.Errorf("a continuous batch stepped greedy on the card for a runner that excludes output tokens: %v", err)
			}
			if _, err := cardBatch.StepTopK(t.Context(), inputs, 1); !errors.Is(err, errCardSelectsExcluded) {
				t.Errorf("a continuous batch stepped top-K on the card for a runner that excludes output tokens: %v", err)
			}
		}
		for name, options := range map[string]modelapi.GenerateOptions{"greedy": greedy, "bounded": bounded} {
			batch := &codebookBatch{runner: runner, raw: raw}
			ctx, cancel := context.WithCancel(t.Context())
			generator := &ContinuousGenerator{
				runner: runner, batch: batch, options: modelapi.ContinuousGeneratorOptions{MaxSequences: 1},
				ctx: ctx, cancel: cancel, submit: make(chan continuousGenerateRequest, 1), done: make(chan struct{}),
			}
			go generator.run()
			ids, _, err := generator.Generate(t.Context(), "", options)
			testcheck.NoError(t, err)
			testcheck.NoError(t, generator.Close())
			if ids[len(ids)-1] != want {
				t.Errorf("exclusions %t: a continuous %s request generated %d, want %d", excluded, name, ids[len(ids)-1], want)
			}
			if onCard := batch.greedy + batch.topKs; (onCard != 0) == excluded {
				t.Errorf("exclusions %t: a continuous %s request took %d greedy and %d top-K steps on the card", excluded, name, batch.greedy, batch.topKs)
			}
		}
	}
}
