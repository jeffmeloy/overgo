package inference

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// SequenceBatchState: observable sequence-cache state.
type SequenceBatchState struct {
	ID       SequenceID
	Tokens   uint32
	Position uint32
	Device   bool
	Pages    []SequenceCachePage
}

func (b *ContinuousBatch) Snapshot() []SequenceBatchState {
	if b == nil {
		return nil
	}
	b.operation.Lock()
	defer b.operation.Unlock()
	b.mu.Lock()
	defer b.mu.Unlock()
	states := make([]SequenceBatchState, 0, len(b.sequences))
	for id, sequence := range b.sequences {
		state := SequenceBatchState{ID: id}
		if sequence.device != nil {
			state.Tokens = sequence.device.Tokens
			state.Position = sequence.device.Position
			state.Device = true
		} else if sequence.host != nil {
			state.Tokens = sequence.host.Tokens
			state.Position = sequence.host.Position
		}
		state.Pages = sequencePages(state.Tokens, b.runner.program.Decode.Session)
		states = append(states, state)
	}
	slices.SortFunc(states, func(left, right SequenceBatchState) int {
		return cmp.Compare(left.ID, right.ID)
	})
	return states
}

func TestContinuousBatchSequenceLifecycle(t *testing.T) {
	t.Parallel()
	value := testcheck.Must(reference.NewValue(
		tensor.MustShape(1, 1, 5),
		[]float32{1, 2, 3, 4, 5},
	))(t)
	runner := attachFixtureProgram(&Runner{preparedModel: preparedModel{spec: model.Spec{
		CommonSpec: model.CommonSpec{Architecture: "llama", ContextLength: 8},
	}}})
	runner.program.Decode.Session = modelrecipe.DecodeSessionCapacity
	batch := &ContinuousBatch{
		runner: runner, options: ContinuousBatchOptions{MaxSequences: 3},
		sequences: map[SequenceID]*continuousSequence{
			7: {host: &KVCache{
				Layers: []LayerCache{{Key: value, Value: value}},
				Tokens: 5, Position: 9,
			}},
			8: {host: &KVCache{
				Layers: []LayerCache{{Key: value, Value: value}},
				Tokens: 2, Position: 2,
			}},
		},
	}
	states := batch.Snapshot()
	if len(states) != 2 || states[0].ID != 7 || states[0].Tokens != 5 ||
		states[0].Position != 9 || len(states[0].Pages) != 2 ||
		states[0].Pages[1] != (SequenceCachePage{Start: 4, Tokens: 1}) ||
		states[1].ID != 8 || states[1].Tokens != 2 || len(states[1].Pages) != 1 {
		t.Fatalf("states = %+v", states)
	}
	testcheck.NoError(t, batch.Remove(t.Context(), 7))
	if len(batch.Snapshot()) != 1 || batch.Snapshot()[0].ID != 8 {
		t.Fatalf("post-remove states = %+v", batch.Snapshot())
	}
	testcheck.NoError(t, batch.Close(t.Context()))
	if len(batch.Snapshot()) != 0 {
		t.Fatal("close retained sequences")
	}
}

func TestContinuousBatchCloseReportsDeferredCleanup(t *testing.T) {
	want := errors.New("deferred device cleanup")
	batch := &ContinuousBatch{
		sequences:  make(map[SequenceID]*continuousSequence),
		cleanupErr: want,
	}
	if err := batch.Close(t.Context()); !errors.Is(err, want) {
		t.Fatalf("close cleanup error = %v, want %v", err, want)
	}
	if err := batch.Close(t.Context()); err != nil {
		t.Fatalf("repeated close error = %v", err)
	}
}

func TestContinuousBatchCloseRetriesDeferredDeviceCleanup(t *testing.T) {
	cache := &deviceKVCache{owner: newDeviceCacheOwner(&executor.RetainedOutputs{}, 1)}
	firstErr := cache.Release(t.Context())
	if firstErr == nil {
		t.Fatal("invalid retained owner cleanup succeeded")
	}
	batch := &ContinuousBatch{
		sequences:  make(map[SequenceID]*continuousSequence),
		deferred:   []*deviceKVCache{cache},
		cleanupErr: firstErr,
	}
	if err := batch.Close(t.Context()); err == nil {
		t.Fatal("deferred cleanup failure was not reported")
	}
	if len(batch.deferred) != 0 || cache.owner != nil {
		t.Fatalf("deferred cleanup was not retried: %d pending", len(batch.deferred))
	}
	if err := batch.Close(t.Context()); err != nil {
		t.Fatalf("repeated close error = %v", err)
	}
}

// A release is how a holder frees what it has let go of, and a holder that has let go cannot ask again. So a
// cancelled context releases as a live one does: the cache drops its hold on its owner, and storage its last reference.
func TestACancelledContextStillReleasesACache(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	owner := newDeviceCacheOwner(&executor.RetainedOutputs{}, 2)
	storage := &deviceCacheStorage{refs: 1}
	cache := &deviceKVCache{owner: owner, storage: storage}
	if err := cache.Release(ctx); err != nil {
		t.Fatalf("a release under a cancelled context refused: %v", err)
	}
	if cache.owner != nil || owner.refs != 1 || cache.storage != nil || storage.refs != 0 || storage.releasing {
		t.Fatalf("a release under a cancelled context kept its hold: owner %v at %d references, storage %v at %d", cache.owner, owner.refs, cache.storage, storage.refs)
	}
}

func TestContinuousBatchAdmission(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{
		CommonSpec: model.CommonSpec{
			Architecture: "llama", ContextLength: 8,
		},
	}},
	}
	runner = attachFixtureProgram(runner)
	batch, err := runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 2,
	})
	testcheck.NoError(t, err)
	_, err = batch.Step(t.Context(), []SequenceBatchInput{
		{ID: 1, Tokens: []tokenizer.TokenID{1}},
		{ID: 1, Tokens: []tokenizer.TokenID{2}},
	})
	if err == nil || !strings.Contains(err.Error(), "duplicated") {
		t.Fatalf("duplicate error = %v", err)
	}
	if _, err := runner.NewContinuousBatch(ContinuousBatchOptions{}); err == nil {
		t.Fatal("zero sequence capacity accepted")
	}
	if _, err := runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 1, Device: true,
	}); err == nil || !strings.Contains(err.Error(), "preloaded") {
		t.Fatalf("device admission error = %v", err)
	}
	if _, err := batch.StepGreedy(t.Context(), []SequenceBatchInput{{
		ID: 2, Tokens: []tokenizer.TokenID{1},
	}}); err == nil || !strings.Contains(err.Error(), "device batch") {
		t.Fatalf("host greedy feedback error = %v", err)
	}
}

func TestPersistentDeviceCacheCapabilityProfile(t *testing.T) {
	tests := map[string]bool{
		"llama": true, "qwen3next": true, "qwen35": true,
		"mamba": true, "mamba2": true, "jamba": true,
		"rwkv6": true, "rwkv7": true, "falcon-h1": true,
		"granitehybrid": true, "kimi-linear": true, "plamo2": true,
		"nemotron_h": true, "lfm2": true, "lfm2moe": true,
		"deepseek32": false, "gemma3n": false,
	}
	for architecture, want := range tests {
		spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture}}
		plan := testcheck.Must(fixtureModelPlan(spec, model.Weights{}))(t)
		if got := plan.Forward().PersistentDeviceCache(); got != want {
			t.Fatalf("%s support = %t, want %t", architecture, got, want)
		}
	}
}

func TestRecurrentPrimaryStateShapesCoverFusedFamilies(t *testing.T) {
	tests := []struct {
		architecture string
		recurrent    bool
	}{
		{"mamba", true}, {"mamba2", true}, {"jamba", true},
		{"granitehybrid", true}, {"plamo2", true}, {"kimi-linear", true},
		{"rwkv6", true}, {"rwkv6qwen2", true}, {"rwkv7", true},
		{"arwkv7", true}, {"falcon-h1", false}, {"nemotron_h", true},
		{"lfm2", true}, {"lfm2moe", true},
	}
	for _, test := range tests {
		t.Run(test.architecture, func(t *testing.T) {
			spec := model.Spec{CommonSpec: model.CommonSpec{
				Architecture: test.architecture, EmbeddingLength: 8, BlockCount: 1,
			}, AttentionSpec: model.AttentionSpec{
				HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
			},
				RecurrentSpec: model.RecurrentSpec{
					SSMInnerSize: 6, SSMStateSize: 3, SSMGroupCount: 1,
					SSMConvKernel: 4, WKVHeadSize: 4, TokenShiftCount: 2,
					KDAHeadDim: 3, ShortConvCacheLength: 4,
					RecurrentLayers: []bool{test.recurrent},
				},
			}
			info := model.LayerWeights{Recurrent: test.recurrent}
			plan := testcheck.Must(fixtureModelPlan(spec, model.Weights{Layers: []model.LayerWeights{info}}))(t)
			schema := testcheck.Must(plan.CacheSchema(0, 1))(t)
			first, second := schema.Primary.Key.Value.Shape, schema.Primary.Value.Value.Shape
			if test.architecture == "falcon-h1" {
				convolution, _ := schema.State(model.CacheStateConvolution)
				ssm, _ := schema.State(model.CacheStateSSM)
				first = convolution.Value.Shape
				second = ssm.Value.Shape
			}
			if first.Rank == 0 || second.Rank == 0 {
				t.Fatalf("state shapes = %v, %v", first.Slice(), second.Slice())
			}
		})
	}
}
