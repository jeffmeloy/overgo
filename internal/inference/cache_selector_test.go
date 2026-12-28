package inference

import (
	"context"
	"errors"
	"math"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type testCacheSelector func(uint32, cacheValueReader) ([]uint32, string, error)

func (f testCacheSelector) SelectRows(_ context.Context, tokens uint32, values cacheValueReader) ([]uint32, string, error) {
	return f(tokens, values)
}

func selectorFixture(t *testing.T, stored dtype.Type) (*Runner, *KVCache) {
	t.Helper()
	r, cache := hybridCacheTestRunner(), hybridCacheTestValue(t)
	if stored == dtype.BF16 {
		// A BF16 runner keeps only attention keys and values.
		r, cache = cacheTestRunner(), cacheTestValue(t)
	}
	r.cacheType, r.spec.ContextLength = stored, 32
	r.spec.HeadCount, r.spec.HeadCountKV = 2, 2
	r.spec.KeyLength, r.spec.ValueLength = 4, 4
	attachFixtureProgram(r)
	cache.Tokens, cache.Position = 10, 23
	attention := &cache.Layers[len(cache.Layers)-1]
	series := func(base float32) reference.Value {
		v := reference.Value{Shape: tensor.MustShape(4, 2, 10), Data: make([]float32, 80)}
		for i := range v.Data {
			v.Data[i] = base + float32(i)
		}
		return v
	}
	attention.Key, attention.Value = series(-80), series(100)
	testcheck.NoError(t, r.validateCache(cache))
	return r, cache
}

func fixtureSelector(t *testing.T, cache *KVCache) CacheSelector {
	t.Helper()
	return testCacheSelector(func(tokens uint32, read cacheValueReader) ([]uint32, string, error) {
		layer := uint32(len(cache.Layers) - 1)
		data := testcheck.Must(read(layer, 3, 2))(t)
		if tokens != cache.Tokens || !slices.Equal(data, cache.Layers[layer].Value.Data[24:40]) {
			t.Fatalf("read %d tokens, rows 3 and 4 = %v", tokens, data)
		}
		data[0] = -1
		return []uint32{0, 1, 4, 5, 7, 9}, "", nil
	})
}

// Remove the gaps from right to left so the reference uses original row numbers.
func checkSelectedCache(t *testing.T, r *Runner, cache, got *KVCache) {
	t.Helper()
	if got.Position != cache.Position || got.Tokens != 6 || len(cache.Layers) == 2 && !reflect.DeepEqual(cache.Layers[0], got.Layers[0]) {
		t.Fatalf("selection changed the next position or fixed state, or kept the wrong count: %+v", got)
	}
	want := cache
	for _, gap := range [][2]uint32{{8, 1}, {6, 1}, {2, 2}} {
		want = testcheck.Must(r.RemoveCacheRange(want, gap[0], gap[1]))(t)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("selected cache = %+v, want %+v", got, want)
	}
}

func TestSelectorPreservesPositionAndFixedStates(t *testing.T) {
	r, cache := selectorFixture(t, dtype.F32)
	cache.Layers[1].States = LayerStates{
		model.CacheStatePositions: {Mode: CacheStateToken, Value: reference.Value{
			Shape: tensor.MustShape(1, 1, 10), Data: []float32{0, 1, 2, 3, 4, 6, 10, 16, 20, 22},
		}},
	}
	before := cloneCache(cache)
	got, reason, err := r.SelectCache(t.Context(), cache, fixtureSelector(t, cache))
	testcheck.NoError(t, err)
	checkSelectedCache(t, r, before, got)
	if pos := got.Layers[1].States[model.CacheStatePositions].Value.Data; !slices.Equal(pos, []float32{0, 1, 4, 6, 16, 22}) || got.Position != 23 || reason != "" {
		t.Fatalf("retained positions %v, next %d, reason %q", pos, got.Position, reason)
	}
	got.Layers[0].Key.Data[0]++
	got.Layers[0].Value.Data[0]++
	if !reflect.DeepEqual(cache, before) {
		t.Fatal("selector changed the source cache")
	}
}

func TestSelectorDeclinesInvalidRowsAndCellCaches(t *testing.T) {
	r, cache := selectorFixture(t, dtype.F32)
	skip := testCacheSelector(func(_ uint32, read cacheValueReader) ([]uint32, string, error) {
		for _, bad := range [][3]uint32{{0, 0, 1}, {2, 0, 1}, {1, 0, 0}, {1, 9, 2}, {1, math.MaxUint32, 2}, {1, 2, math.MaxUint32}} {
			if _, err := read(bad[0], bad[1], bad[2]); err == nil {
				t.Fatalf("read accepted %v", bad)
			}
		}
		return nil, "below minimum", nil
	})
	got, reason, err := r.SelectCache(t.Context(), cache, skip)
	if err != nil || got != cache || reason != "below minimum" {
		t.Fatalf("skip returned %p %q %v", got, reason, err)
	}
	for _, keep := range [][]uint32{nil, {}, {0, 1, 1}, {3, 1}, {1, cache.Tokens}} {
		selector := testCacheSelector(func(uint32, cacheValueReader) ([]uint32, string, error) {
			return keep, "", nil
		})
		if _, _, err := r.SelectCache(t.Context(), cache, selector); err == nil {
			t.Fatalf("accepted rows %v", keep)
		}
	}
	for _, cells := range []*[]bool{&r.cellLayers, &r.qsaLayers} {
		*cells = []bool{false, true}
		if _, _, err := r.SelectCache(t.Context(), cache, skip); !errors.Is(err, errQSAContextShift) {
			t.Fatalf("cell selection returned %v", err)
		}
		*cells = nil
	}
	r.spec.MaxALiBiBias = 1
	attachFixtureProgram(r)
	if _, _, err := r.SelectCache(t.Context(), cache, skip); err == nil {
		t.Fatal("compacted a cache that computes attention bias from physical row distances")
	}
}

func TestSelectorOnlyCompactsTheRequestedPrompt(t *testing.T) {
	r := openPromptCacheHostRunner(t)
	// A full context cannot decode a second token unless selection makes room for it.
	prompt := []tokenizer.TokenID{1, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6}
	options := modelapi.GenerateOptions{PromptTokenIDs: prompt, MaxNewTokens: 3, ContinueAfterEOG: true, CachePrompt: true}
	calls := 0
	selector := testCacheSelector(func(tokens uint32, read cacheValueReader) ([]uint32, string, error) {
		calls++
		if int(tokens) != len(prompt) {
			t.Fatalf("selector saw %d of %d prompt tokens", tokens, len(prompt))
		}
		_, err := read(0, 1, 2)
		return []uint32{0, 3, 7, tokens - 1}, "", err
	})
	ids, _, _, err := r.GenerateWithSelector(t.Context(), "", options, selector)
	testcheck.NoError(t, err)
	if calls != 1 || len(ids) != len(prompt)+options.MaxNewTokens || !slices.Equal(ids[:len(prompt)], prompt) || len(r.held.promptCaches) != 0 {
		t.Fatalf("selector calls %d, ids %v, prompt entries %d", calls, ids, len(r.held.promptCaches))
	}
	if _, _, err := r.Generate(t.Context(), "", options); err == nil {
		t.Fatal("ordinary generation reused the compacted prompt")
	}
}
