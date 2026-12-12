package inference

import (
	"context"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// devicePark is the release and restore a parked resident takes (capabilityruntime.ResidentPark).
type devicePark interface {
	ReleaseDevice(context.Context) error
	RestoreDevice(context.Context) error
}

// TestARunnerReleasesAndRestoresItsDevice: a runner and its continuous generator give back everything they hold on the
// card and load it back through the open's load, without reopening the model. After a release the runner's card state
// is the zero one it holds before its load (the prompt cache a request left is dropped with it) and every operation is
// refused; after a restore it generates what it generated before, token for token, directly and through its continuous
// generator. A release while a sequence of the batch is held, its request still running, is refused and leaves the
// runner serving. On the card, TestARunnerReleasesItsCardMemory holds the memory itself to the bytes before the load.
func TestARunnerReleasesAndRestoresItsDevice(t *testing.T) {
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, testutil.HermeticLlamaGGUF(t, 16), OpenOptions{}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { _ = runner.Close() })
	park, parks := any(runner).(devicePark)
	if !parks {
		t.Fatal("a runner cannot release its card and load it back")
	}
	prompt := []tokenizer.TokenID{1, 4, 2}
	generate := func(cached bool) ([]tokenizer.TokenID, error) {
		t.Helper()
		sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
		ids, _, err := runner.Generate(t.Context(), "", GenerateOptions{
			PromptTokenIDs: prompt, MaxNewTokens: 4, ContinueAfterEOG: true, CachePrompt: cached, Sampler: sampler,
		})
		return ids, err
	}
	batch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{MaxSequences: 1}))(t)
	ctx, cancel := context.WithCancel(t.Context())
	generator := &ContinuousGenerator{
		runner: runner, batch: batch, options: ContinuousGeneratorOptions{MaxSequences: 1},
		ctx: ctx, cancel: cancel,
		submit: make(chan continuousGenerateRequest, 1), done: make(chan struct{}),
	}
	go generator.run()
	t.Cleanup(func() { testcheck.NoError(t, generator.Close(context.Background())) })
	continued := func() []tokenizer.TokenID {
		t.Helper()
		sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
		ids, _, err := generator.Generate(t.Context(), "", GenerateOptions{
			PromptTokenIDs: prompt, MaxNewTokens: 4, ContinueAfterEOG: true, Sampler: sampler,
		})
		testcheck.NoError(t, err)
		return ids
	}

	before := testcheck.Must(generate(true))(t)
	continuedBefore := continued()
	card := reflect.ValueOf(runner).Elem().FieldByName("cardState")
	if !card.IsValid() || card.IsZero() {
		t.Fatal("the runner keeps no card state of its own after a cached request")
	}

	held := testcheck.Must(batch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: prompt}}))(t)
	if len(held) != 1 {
		t.Fatalf("the held sequence's step answered %d outputs", len(held))
	}
	batchPark, batchParks := any(batch).(interface{ ReleaseDevice(context.Context) error })
	if !batchParks {
		t.Fatal("a continuous batch cannot release its card")
	}
	if err := batchPark.ReleaseDevice(t.Context()); err == nil {
		t.Fatal("a batch released the card while a request's sequence was held")
	}
	if _, err := generate(false); err != nil {
		t.Fatalf("the runner a refused release left does not serve: %v", err)
	}
	testcheck.NoError(t, batch.Remove(t.Context(), 1))

	testcheck.NoError(t, any(generator).(devicePark).ReleaseDevice(t.Context()))
	if !card.IsZero() {
		t.Fatalf("after a release the runner holds card state %+v, want none, as before its load", card.Interface())
	}
	if _, err := generate(false); err == nil {
		t.Fatal("a parked runner generated")
	}
	if err := park.ReleaseDevice(t.Context()); err == nil {
		t.Fatal("a parked runner released its card again")
	}
	testcheck.NoError(t, any(generator).(devicePark).RestoreDevice(t.Context()))
	if err := park.RestoreDevice(t.Context()); err == nil {
		t.Fatal("a runner on the card restored again")
	}

	if after := testcheck.Must(generate(true))(t); !slices.Equal(after, before) {
		t.Fatalf("after a restore the runner generated %v, before the release %v", after, before)
	}
	if after := continued(); !slices.Equal(after, continuedBefore) {
		t.Fatalf("after a restore the continuous generator generated %v, before the release %v", after, continuedBefore)
	}
}
