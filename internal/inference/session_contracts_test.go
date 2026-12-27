package inference

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestInferenceSessionContracts(t *testing.T) {
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, writeHermeticQwen35GGUF(t), OpenOptions{}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
	want := modelapi.ModelProperties{Path: runner.path, Name: "hermetic-hybrid", Architecture: "qwen35",
		ContextLength: 16, EmbeddingLength: 8, FeedForwardLength: 12, BlockCount: 4, HeadCount: 2, HeadCountKV: 1,
		VocabularySize: 8, VocabularyType: "llama", BOSToken: "<s>", EOSToken: "</s>", ParameterCount: 3696, ModelSize: 14784,
	}
	if got := runner.ModelProperties(); got != want {
		t.Fatalf("open properties %+v, want %+v", got, want)
	}
	seed := reference.Value{Shape: tensor.MustShape(8, 1), Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}}
	t.Run("draft", func(t *testing.T) {
		// The separate single-head graph's host logits, first without and then with a past.
		logits := [][]float32{
			{0.054980535, -0.26339152, 0.11238999, 0.18300472, -0.19778895, 0.10775651, 0.3625927, -0.20242244},
			{0.3827463, 0.06361425, -0.5053698, -0.05137352, 0.36232927, -0.535157, -0.12823133, 0.33254206},
		}
		session := testcheck.Must(runner.newDeviceMTPSessionLocked(seed, 2))(t)
		for i, id := range []tokenizer.TokenID{4, 5} {
			got, next, err := heldForTest(runner).advanceMTPLocked(t.Context(), id, session)
			testcheck.NoError(t, err)
			if !slices.Equal(got.Data, logits[i]) || next.Position != session.Position+1 || next.MTPStart != 2 {
				t.Fatalf("draft %d at %d gave %v, want %v", i, next.Position, got.Data, logits[i])
			}
			session = next
		}
		session.Position--
		if _, next, err := heldForTest(runner).advanceMTPLocked(t.Context(), 4, session); err == nil || next != nil {
			t.Fatal("advanced a draft with an extra cache row")
		}
	})
	t.Run("appended", func(t *testing.T) {
		// The appended graph's original greedy choices and carried hidden rows.
		other := appendedDraftFixture(t)
		hidden := [][]float32{
			{-1.438315, 0.043297194, -0.8779046, -0.9946778, -1.5655361, -0.7259154, -0.9850367, -0.63489676},
			{-1.167823, 1.2480569, -0.08292372, -1.3589922, 0.5636641, 0.34103543, -1.5354868, -0.807221},
		}
		choices := []tokenizer.TokenID{4, 0}
		session := testcheck.Must(other.newDeviceMTPSessionLocked(seed, 2))(t)
		for i, id := range []tokenizer.TokenID{4, 5} {
			got, next, err := heldForTest(other).draftDeviceTokenLocked(t.Context(), id, session)
			testcheck.NoError(t, err)
			if got != choices[i] || !slices.Equal(next.PendingHidden.Data, hidden[i]) {
				t.Fatalf("appended draft %d chose %d with hidden row %v", i, got, next.PendingHidden.Data)
			}
			session = next
		}
	})
	testcheck.NoError(t, runner.Close())
	if got := runner.ModelProperties(); got != want {
		t.Errorf("close changed detached properties to %+v", got)
	}

	t.Run("release", func(t *testing.T) {
		fixture := newReleaseFixture(t)
		callback := errors.New("stop after first token")
		for _, failure := range []error{nil, callback} {
			request, cancel := context.WithCancel(t.Context())
			storage := &deviceCacheStorage{refs: 1}
			response := make(chan continuousGenerateResult, 1)
			// Observe the scheduler response even after the caller has stopped waiting.
			fixture.generator.submit <- continuousGenerateRequest{ctx: request, response: response, options: modelapi.GenerateOptions{
				PromptTokenIDs: fixture.prompt, MaxNewTokens: 3, ContinueAfterEOG: true, Sampler: testcheck.Must(sampling.New(sampling.Config{}))(t),
				OnToken: func(modelapi.TokenEvent) error {
					for _, sequence := range fixture.batch.sequences {
						sequence.device = &deviceKVCache{storage: storage}
						if failure != nil {
							// A closed executor fails the first release. Close retries the cache.
							sequence.device.owner = newDeviceCacheOwner(&executor.RetainedOutputs{}, 1)
						}
					}
					cancel()
					return failure
				},
			}}
			result := <-response
			cancel()
			if len(fixture.batch.Snapshot()) != 0 {
				t.Fatal("finished sequence still active")
			}
			if failure == nil {
				if !errors.Is(result.err, context.Canceled) || storage.holders() != 0 {
					t.Fatalf("cancel returned %v with %d holds", result.err, storage.holders())
				}
				continue
			}
			if !errors.Is(result.err, callback) || !strings.Contains(result.err.Error(), "CUDA executor is closed") || len(fixture.batch.deferred) != 1 {
				t.Errorf("callback and release errors = %v, deferred %d", result.err, len(fixture.batch.deferred))
			}
			testcheck.NoError(t, fixture.generator.Close())
			if storage.holders() != 0 || len(fixture.batch.deferred) != 0 {
				t.Fatal("close did not release the deferred cache")
			}
		}
	})
	t.Run("close", func(t *testing.T) {
		cleanup := errors.New("batch cleanup")
		ctx, cancel := context.WithCancel(t.Context())
		g := &ContinuousGenerator{ctx: ctx, cancel: cancel, batch: &ContinuousBatch{cleanupErr: cleanup}, done: make(chan struct{})}
		go g.run()
		if err := g.Close(); !errors.Is(err, cleanup) {
			t.Errorf("generator lost batch cleanup error: %v", err)
		}
	})
}
