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
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestContinuousBatchForkAdmission(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	source, missing := SequenceID(0), SequenceID(9)
	keys, values := []executor.DeviceValue{{Pointer: 1}}, []executor.DeviceValue{{Pointer: 2}}
	storage := &deviceCacheStorage{refs: 1, keys: keys, values: values}
	past := &deviceKVCache{storage: storage, Keys: keys, Values: values, Tokens: 5, Position: 11,
		owner: newDeviceCacheOwner(nil, 1), Selection: executor.DeviceValue{Pointer: 3}}
	b := &ContinuousBatch{
		runner: &Runner{}, options: ContinuousBatchOptions{MaxSequences: 2, Device: true},
		sequences: map[SequenceID]*continuousSequence{source: {device: past}},
	}
	defer func() { testcheck.NoError(t, b.Close()) }()
	fork := SequenceBatchInput{ID: 1, ForkFrom: &source}
	refuse := func(input SequenceBatchInput) {
		t.Helper()
		if _, err := b.Step(ctx, []SequenceBatchInput{input}); err == nil || storage.holders() != 1 || len(b.sequences) != 1 {
			t.Fatalf("invalid fork changed the batch or succeeded: %+v, %v", input, err)
		}
	}
	refuse(SequenceBatchInput{ID: 1, ForkFrom: &missing})
	refuse(SequenceBatchInput{ID: source, ForkFrom: &source})
	b.options.Device = false
	refuse(fork)
	b.options.Device = true
	b.runner.cacheType = dtype.F16
	refuse(fork)
	b.runner.cacheType = dtype.F32
	storage.cells = &attentionCells{}
	refuse(fork)
	storage.cells, storage.qsa = nil, &qsaCells{}
	refuse(fork)
	storage.qsa = nil
	storage.keys = []executor.DeviceValue{{}}
	refuse(fork)
	storage.keys = keys
	past.States = []deviceLayerStates{{model.CacheStateConvolution: {Mode: CacheStateFixed}}}
	refuse(fork)
	past.States = nil
	// This refusal comes after acquiring the hold, during append setup.
	refuse(SequenceBatchInput{ID: 1, ForkFrom: &source, Tokens: []tokenizer.TokenID{1},
		Embeddings: []modelapi.EmbeddingOverride{{TokenIndex: 1}}})
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := b.Step(cancelled, []SequenceBatchInput{fork}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled fork: %v", err)
	}
	output := testcheck.Must(b.Step(ctx, []SequenceBatchInput{fork}))(t)[0]
	child := b.sequences[fork.ID].device
	if output.Position != 11 || output.Tokens != 5 || child.storage != storage || child == past ||
		child.owner != nil || child.Selection.Pointer != 0 || storage.holders() != 2 || !storage.readWithin(5) {
		t.Fatal("fork lost the absolute position or shared more than the held past")
	}
	if _, err := b.Step(ctx, []SequenceBatchInput{{ID: 2, ForkFrom: &source}}); err == nil || storage.holders() != 2 {
		t.Fatal("over-capacity fork admitted or retained")
	}
	// Model an admitted in-place append to the child, then fork the
	// shorter source again. Only the longest branch can keep writing.
	if !storage.retainThrough(child.Tokens + 1) {
		t.Fatal("could not reserve the child's append")
	}
	child.Tokens++
	testcheck.NoError(t, storage.release())
	b.options.MaxSequences++
	testcheck.Must(b.Step(ctx, []SequenceBatchInput{{ID: 2, ForkFrom: &source}}))(t)
	r := heldForTest(b.runner)
	plan := deviceCacheTargetPlan{layers: make([]deviceCacheTargetLayer, 1)}
	if r.reusableDeviceCacheStorage(b.sequences[2].device, plan) != nil || r.reusableDeviceCacheStorage(child, plan) != storage {
		t.Fatal("fork lost the longest reader's bound")
	}
	testcheck.NoError(t, b.Remove(ctx, 2))
	testcheck.NoError(t, b.Remove(ctx, source))
	if child.storage != storage || storage.holders() != 1 || child.Keys[0].Pointer != 1 {
		t.Fatal("source release dropped the child's past")
	}
	testcheck.NoError(t, b.Remove(ctx, fork.ID))
	if storage.holders() != 0 {
		t.Fatal("last fork left storage held")
	}
}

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
	testcheck.NoError(t, batch.Close())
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
	if err := batch.Close(); !errors.Is(err, want) {
		t.Fatalf("close cleanup error = %v, want %v", err, want)
	}
	if err := batch.Close(); err != nil {
		t.Fatalf("repeated close error = %v", err)
	}
}

func TestContinuousBatchCloseRetriesDeferredDeviceCleanup(t *testing.T) {
	cache := &deviceKVCache{owner: newDeviceCacheOwner(&executor.RetainedOutputs{}, 1)}
	firstErr := cache.Release()
	if firstErr == nil {
		t.Fatal("invalid retained owner cleanup succeeded")
	}
	batch := &ContinuousBatch{
		sequences:  make(map[SequenceID]*continuousSequence),
		deferred:   []*deviceKVCache{cache},
		cleanupErr: firstErr,
	}
	if err := batch.Close(); err == nil {
		t.Fatal("deferred cleanup failure was not reported")
	}
	if len(batch.deferred) != 0 || cache.owner != nil {
		t.Fatalf("deferred cleanup was not retried: %d pending", len(batch.deferred))
	}
	if err := batch.Close(); err != nil {
		t.Fatalf("repeated close error = %v", err)
	}
}

// A release is how a holder frees what it has let go of, and a holder that has let go cannot ask again. So a release
// takes no context to be cancelled by: the cache drops its hold on its owner, and storage its last reference.
func TestAReleaseDropsACachesHolds(t *testing.T) {
	owner := newDeviceCacheOwner(&executor.RetainedOutputs{}, 2)
	storage := &deviceCacheStorage{refs: 1}
	cache := &deviceKVCache{owner: owner, storage: storage}
	if err := cache.Release(); err != nil {
		t.Fatalf("a release refused: %v", err)
	}
	if cache.owner != nil || owner.refs != 1 || cache.storage != nil || storage.refs != 0 || storage.releasing {
		t.Fatalf("a release kept its hold: owner %v at %d references, storage %v at %d", cache.owner, owner.refs, cache.storage, storage.refs)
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
