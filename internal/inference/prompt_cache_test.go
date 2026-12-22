package inference

import (
	"context"
	"errors"
	"reflect"
	"runtime"
	"testing"
	"weak"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestReusablePromptPrefix(t *testing.T) {
	tests := []struct {
		name      string
		cached    []tokenizer.TokenID
		requested []tokenizer.TokenID
		minimum   int
		want      int
	}{
		{"exact", []tokenizer.TokenID{1, 2}, []tokenizer.TokenID{1, 2}, 0, 2},
		{"extension", []tokenizer.TokenID{1, 2}, []tokenizer.TokenID{1, 2, 3}, 2, 2},
		{"below threshold", []tokenizer.TokenID{1, 2}, []tokenizer.TokenID{1, 2, 3}, 3, 0},
		{"different", []tokenizer.TokenID{1, 2}, []tokenizer.TokenID{1, 9}, 0, 1},
		{"trim suffix", []tokenizer.TokenID{1, 2, 3}, []tokenizer.TokenID{1, 2}, 0, 2},
		{"partial below threshold", []tokenizer.TokenID{1, 2, 3}, []tokenizer.TokenID{1, 9}, 2, 0},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := reusablePromptPrefix(test.cached, test.requested, test.minimum); got != test.want {
				t.Fatalf("prefix = %d, want %d", got, test.want)
			}
		})
	}
}

func TestHasRecurrentCache(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{weights: model.Weights{Layers: []model.LayerWeights{{}, {Recurrent: true}}}}}
	if !runner.hasRecurrentCache() {
		t.Fatal("recurrent cache was not detected")
	}
	runner.weights.Layers[1].Recurrent = false
	if runner.hasRecurrentCache() {
		t.Fatal("dense cache was classified as recurrent")
	}
}

func TestMultiplePromptCacheSelectionAndEviction(t *testing.T) {
	first := &cachedPrompt{
		Tokens: []tokenizer.TokenID{1, 2},
		Cache:  &KVCache{},
	}
	second := &cachedPrompt{
		Tokens: []tokenizer.TokenID{3, 4},
		Cache:  &KVCache{},
	}
	runner := &Runner{preparedModel: preparedModel{promptCacheCapacity: 2}}
	heldForTest(runner).promptCaches = []*cachedPrompt{first, second}
	selected, common := heldForTest(runner).selectPromptCache(
		[]tokenizer.TokenID{3, 4, 5},
		2,
		false,
	)
	if selected != second || common != 2 || heldForTest(runner).promptCaches[0] != second {
		t.Fatalf("selected/common/cache order = %p/%d/%p",
			selected, common, heldForTest(runner).promptCaches[0])
	}
	third := &cachedPrompt{
		Tokens: []tokenizer.TokenID{6, 7},
		Cache:  &KVCache{},
	}
	testcheck.NoError(t, heldForTest(runner).storePromptCache(t.Context(), third))
	if len(heldForTest(runner).promptCaches) != 2 ||
		heldForTest(runner).promptCaches[0] != third ||
		heldForTest(runner).promptCaches[1] != second {
		t.Fatalf("cache order after eviction = %+v", heldForTest(runner).promptCaches)
	}
	// A cancelled request still releases the device cache it evicts, once, and never the one it shares
	// with the cache it stores.
	evictedOwner, sharedOwner := newDeviceCacheOwner(&executor.RetainedOutputs{}, 2), newDeviceCacheOwner(&executor.RetainedOutputs{}, 2)
	shared := &deviceKVCache{owner: sharedOwner}
	second.Device, third.Device = &deviceKVCache{owner: evictedOwner}, shared
	fourth := &cachedPrompt{Tokens: []tokenizer.TokenID{6, 7}, Cache: &KVCache{}, Device: shared}
	runner.promptCacheCapacity = 1
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if err := heldForTest(runner).storePromptCache(cancelled, fourth); err != nil {
		t.Fatalf("eviction under a cancelled request = %v", err)
	}
	if len(heldForTest(runner).promptCaches) != 1 || heldForTest(runner).promptCaches[0] != fourth || second.Device != nil || evictedOwner.refs != 1 ||
		third.Device != shared || sharedOwner.refs != 2 {
		t.Fatalf("after eviction under a cancelled request: caches %+v, evicted device %v with %d refs, shared device %v with %d refs",
			heldForTest(runner).promptCaches, second.Device, evictedOwner.refs, third.Device, sharedOwner.refs)
	}
	// An evicted entry's host rows go with it while the runner serves on.
	rows := func() weak.Pointer[float32] {
		evicted := &cachedPrompt{Tokens: []tokenizer.TokenID{8}, Cache: &KVCache{}, Hidden: reference.Value{Data: make([]float32, 4)}}
		testcheck.NoError(t, heldForTest(runner).storePromptCache(t.Context(), evicted))
		return weak.Make(&evicted.Hidden.Data[0])
	}()
	testcheck.NoError(t, heldForTest(runner).storePromptCache(t.Context(), &cachedPrompt{Tokens: []tokenizer.TokenID{9}, Cache: &KVCache{}}))
	runtime.GC()
	if rows.Value() != nil {
		t.Fatal("an evicted entry's host rows are still held")
	}
	runtime.KeepAlive(runner)
}

func TestProjectedPromptCacheRequiresExactMediaSignature(t *testing.T) {
	signature := projectedInputsSignature(modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{
		TokenIndex: 1, Embedding: []float32{1, 2},
	}}})
	entry := &cachedPrompt{
		Tokens: []tokenizer.TokenID{1, 2}, Cache: &KVCache{},
		HasProjection: true, ProjectionSignature: signature,
	}
	runner := &Runner{}
	heldForTest(runner).promptCaches = []*cachedPrompt{entry}
	selected, cached := heldForTest(runner).selectProjectedPromptCache(
		[]tokenizer.TokenID{1, 2}, signature, 2,
	)
	if selected != entry || cached != 2 {
		t.Fatalf("selected/cached = %p/%d", selected, cached)
	}
	other := projectedInputsSignature(modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{
		TokenIndex: 1, Embedding: []float32{1, 3},
	}}})
	if selected, cached = heldForTest(runner).selectProjectedPromptCache(
		[]tokenizer.TokenID{1, 2}, other, 2,
	); selected != nil || cached != 0 {
		t.Fatalf("different media reused cache = %p/%d", selected, cached)
	}
	if selected, cached = heldForTest(runner).selectProjectedPromptCache(
		[]tokenizer.TokenID{1, 2, 3}, signature, 2,
	); selected != nil || cached != 0 {
		t.Fatalf("projected prefix reused cache = %p/%d", selected, cached)
	}
}

// With no decode, a host request can exercise prompt admission without a device.
// Its uncached work should not allocate per projected scalar.
func TestUncachedProjectionAllocations(t *testing.T) {
	r := heldForTest(&Runner{preparedModel: preparedModel{vocab: chatTestVocab(t)}})
	measure := func(width int) float64 {
		projected := modelapi.ProjectedInputs{VisualExpertBlocks: []modelapi.AttentionBlock{{Start: 0, End: 1}}, EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: make([]float32, width)}}}
		options := modelapi.GenerateOptions{PromptTokenIDs: []tokenizer.TokenID{1}, PlainDecode: true, ProjectedInputs: &projected}
		return testing.AllocsPerRun(3, func() { _, _, err := r.generateHeld(t.Context(), "", options); testcheck.NoError(t, err) })
	}
	if small, wide := measure(1), measure(4096); wide > small {
		t.Fatalf("uncached projection allocations grew with embedding width: %g to %g", small, wide)
	}
}

func TestT5SourceCacheRequiresExactSequence(t *testing.T) {
	hidden := testcheck.Must(reference.NewValue(tensor.MustShape(2, 2), []float32{1, 2, 3, 4}))(t)
	first := &cachedPrompt{Tokens: []tokenizer.TokenID{1, 2}, Hidden: hidden}
	second := &cachedPrompt{Tokens: []tokenizer.TokenID{3, 4}, Hidden: hidden}
	runner := &Runner{}
	heldForTest(runner).promptCaches = []*cachedPrompt{first, second}
	selected, reused := heldForTest(runner).selectEncoderSourceCache([]tokenizer.TokenID{3, 4}, 2)
	if selected != second || reused != 2 || heldForTest(runner).promptCaches[0] != second {
		t.Fatalf("selected/reused/cache order = %p/%d/%p", selected, reused, heldForTest(runner).promptCaches[0])
	}
	if selected, reused = heldForTest(runner).selectEncoderSourceCache([]tokenizer.TokenID{3, 4, 5}, 2); selected != nil || reused != 0 {
		t.Fatalf("prefix-only source cache was reused: %p/%d", selected, reused)
	}
	if selected, reused = heldForTest(runner).selectEncoderSourceCache([]tokenizer.TokenID{3, 4}, 3); selected != nil || reused != 0 {
		t.Fatalf("below-threshold source cache was reused: %p/%d", selected, reused)
	}
}

func TestTrimHostPromptCache(t *testing.T) {
	runner := cacheTestRunner()
	key, err := reference.NewValue(
		tensor.MustShape(2, 1, 4),
		[]float32{1, 2, 3, 4, 5, 6, 7, 8},
	)
	testcheck.NoError(t, err)
	value, err := reference.NewValue(
		tensor.MustShape(3, 1, 4),
		[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
	)
	testcheck.NoError(t, err)
	hidden, err := reference.NewValue(
		tensor.MustShape(2, 4),
		[]float32{10, 11, 20, 21, 30, 31, 40, 41},
	)
	testcheck.NoError(t, err)
	trimmedHidden, trimmedCache, err := runner.trimHostPromptCache(
		hidden,
		&KVCache{
			Layers:   []LayerCache{{Key: key, Value: value}},
			Tokens:   4,
			Position: 4,
		},
		2,
	)
	testcheck.NoError(t, err)
	if !reflect.DeepEqual(trimmedHidden.Data, []float32{10, 11, 20, 21}) ||
		trimmedHidden.Shape.Dims[1] != 2 ||
		trimmedCache.Tokens != 2 ||
		trimmedCache.Position != 2 {
		t.Fatalf("trimmed hidden/cache = %+v / %+v",
			trimmedHidden, trimmedCache)
	}
}

func TestTrimDeviceCacheSuffix(t *testing.T) {
	const (
		fixtureWidth        = uint32(2)
		fixtureHeads        = uint32(3)
		fixtureTokens       = uint32(4)
		fixtureKeptTokens   = uint32(2)
		fixtureKeyPointer   = driver.DevicePtr(1000)
		fixtureValuePointer = driver.DevicePtr(2000)
	)
	fixture := deviceAttentionCacheFixture{
		KeyWidth: fixtureWidth, ValueWidth: fixtureWidth, Heads: fixtureHeads,
		Tokens: fixtureTokens, KeyPointer: fixtureKeyPointer, ValuePointer: fixtureValuePointer,
	}
	cache := fixture.cache()
	cache.Position = fixtureTokens
	cache.Logits = []float32{1, 2}
	testcheck.NoError(t, trimDeviceCacheSuffix(cache, fixtureKeptTokens, recipe.SessionCapacity, dtype.F32))
	if cache.Tokens != fixtureKeptTokens ||
		cache.Position != fixtureKeptTokens ||
		cache.Keys[0] != fixture.value(fixtureKeyPointer, fixtureWidth, fixtureKeptTokens) ||
		cache.Values[0] != fixture.value(fixtureValuePointer, fixtureWidth, fixtureKeptTokens) ||
		cache.Logits != nil {
		t.Fatalf("trimmed device cache = %+v", cache)
	}
}

func TestShiftDeviceCacheForAppendUsesPointerView(t *testing.T) {
	const (
		fixtureWidth        = uint32(2)
		fixtureHeads        = uint32(3)
		fixtureTokens       = uint32(2)
		fixtureDiscard      = 1
		fixturePosition     = uint32(5)
		fixtureKeyPointer   = driver.DevicePtr(1000)
		fixtureValuePointer = driver.DevicePtr(2000)
	)
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{
		Architecture: "llama", BlockCount: 1, ContextLength: fixtureTokens,
	}}, weights: model.Weights{Layers: make([]model.LayerWeights, 1)}},
	}
	runner = attachFixtureProgram(runner)
	fixture := deviceAttentionCacheFixture{
		KeyWidth: fixtureWidth, ValueWidth: fixtureWidth, Heads: fixtureHeads,
		Tokens: fixtureTokens, KeyPointer: fixtureKeyPointer, ValuePointer: fixtureValuePointer,
	}
	cache := fixture.cache()
	cache.Position = fixturePosition
	testcheck.NoError(t, runner.shiftDeviceCacheForAppendPolicy(cache, fixtureDiscard, -1))
	wantTokens := fixtureTokens - fixtureDiscard
	wantKey := fixture.value(
		fixture.advanced(fixtureKeyPointer, fixtureWidth, fixtureDiscard), fixtureWidth, wantTokens,
	)
	wantValue := fixture.value(
		fixture.advanced(fixtureValuePointer, fixtureWidth, fixtureDiscard), fixtureWidth, wantTokens,
	)
	if cache.Tokens != wantTokens || cache.Position != fixturePosition ||
		cache.Keys[0] != wantKey || cache.Values[0] != wantValue {
		t.Fatalf("shifted cache = %+v", cache)
	}
}

func TestShiftDeviceCachePreservesRecurrentState(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen35", BlockCount: 1, ContextLength: 2}},
		weights: model.Weights{Layers: []model.LayerWeights{{
			Recurrent: true,
		}}}},
	}
	runner = attachFixtureProgram(runner)
	stateShape := tensor.MustShape(4, 4)
	cache := &deviceKVCache{
		Keys:     []executor.DeviceValue{{Pointer: 1000, Shape: stateShape}},
		Values:   []executor.DeviceValue{{Pointer: 2000, Shape: stateShape}},
		Tokens:   2,
		Position: 5,
	}
	testcheck.NoError(t, runner.shiftDeviceCacheForAppendPolicy(cache, 1, -1))
	if cache.Tokens != 1 ||
		cache.Keys[0].Pointer != 1000 ||
		cache.Values[0].Pointer != 2000 ||
		!cache.Keys[0].Shape.Equal(stateShape) {
		t.Fatalf("shifted recurrent cache = %+v", cache)
	}
}

// TestRecurrentPrefixRequiresTheRequestedOutput checks which device entry
// can supply an independent request. A longer divergent entry cannot be
// shortened in a multi-entry cache. Its logits belong to a different suffix.
func TestRecurrentPrefixRequiresTheRequestedOutput(t *testing.T) {
	r := heldForTest(&Runner{preparedModel: preparedModel{promptCacheCapacity: 2}})
	read := []tokenizer.TokenID{1, 2, 3, 4}
	history := &cachedPrompt{Tokens: read[:2], Device: &deviceKVCache{Tokens: 2}}
	longer := &cachedPrompt{Tokens: []tokenizer.TokenID{1, 2, 3, 5}, Device: &deviceKVCache{Tokens: 4, Logits: []float32{1}}}
	r.promptCaches = []*cachedPrompt{longer, history}
	if got, count := r.selectPromptCache(read, 0, true); got != history || count != 2 {
		t.Fatalf("a divergent suffix hid the reusable history, selected %d tokens", count)
	}
	if got, _ := r.selectPromptCache(read, 3, true); got != nil {
		t.Fatal("selected history below the reuse minimum")
	}
	if got, count := r.selectPromptCache(longer.Tokens, 0, true); got != longer || count != 4 {
		t.Fatal("lost the other prompt's output")
	}
	longer.Device.storage = &deviceCacheStorage{qsa: &qsaCells{live: &qsaLive{tokens: 5}}}
	if got, _ := r.selectPromptCache(longer.Tokens, 0, true); got != history {
		t.Fatal("reused fixed state advanced by a later window")
	}
	longer.Device.storage = &deviceCacheStorage{cells: &attentionCells{ringPages: 1, written: 2 * tensor.CellPageCells, window: tensor.CellPageCells}}
	if got, _ := r.selectPromptCache(longer.Tokens, 0, true); got != history {
		t.Fatal("reused overwritten cells")
	}
	// The tail itself can be valid even when a shorter branch would
	// start on an overwritten page. Refuse the trim before mutation.
	cache := longer.Device
	cache.Tokens = 2 * tensor.CellPageCells
	if cache.staleCells() {
		t.Fatal("expected the current window to fit")
	}
	err := trimDeviceCacheSuffix(cache, tensor.CellPageCells, recipe.SessionCapacity, dtype.F32)
	if !errors.Is(err, errCellsStale) || cache.Tokens != 2*tensor.CellPageCells {
		t.Fatalf("trimmed into an overwritten window: %d tokens, %v", cache.Tokens, err)
	}
}
