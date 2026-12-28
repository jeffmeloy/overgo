package inference

import (
	"reflect"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestLoopVisitsKeepTheirOwnCache(t *testing.T) {
	t.Parallel()
	fixture := gguftest.LoopFixture()
	var data []gguf.TensorData
	for i, info := range fixture.Tensors {
		data = append(data, testutil.GGUFTensorF32(info.Name, info.Extents(), i+1))
	}
	path := gguftest.TempGGUF(t, "loop.gguf", fixture.Metadata, data)
	f := testcheck.Must(gguf.Open(path))(t)
	defer f.Close()
	s := testcheck.Must(model.ReadSpec(f))(t)
	w := testcheck.Must(model.ReadWeights(f, s))(t)
	r := fixtureRunner(s, w)
	r.file, r.vocab = f, &tokenizer.Vocab{Tokens: make([]tokenizer.Token, s.VocabularySize)}
	physical := r.program.Model
	if !physical.SupportsCapacityCache() {
		t.Fatal("the served plan cannot use bounded cache appends")
	}
	if _, err := physical.WithLoopCount(s.Loop.MaxLoops + 1); err == nil {
		t.Fatal("unsupported count accepted")
	}
	ids := []tokenizer.TokenID{1, 3, 2}
	var previous *KVCache
	for count := uint32(1); count <= s.Loop.MaxLoops; count++ {
		r.program.Model = testcheck.Must(physical.WithLoopCount(count))(t)
		order := s.Loop.Schedule(count)
		if len(order) != r.program.Model.LayerCount() || int(r.program.Model.CacheLayerCount()) != len(order) || physical.LayerCount() != len(w.Layers) {
			t.Fatal("physical and scheduled plans disagree")
		}
		if previous != nil && r.validateCache(previous) == nil {
			t.Fatal("another loop count reused the same cache")
		}
		full, cache, err := r.ForwardCached(t.Context(), ids, nil)
		testcheck.NoError(t, err)
		testcheck.NoError(t, r.validateCache(cache))
		first, past, err := r.ForwardCached(t.Context(), ids[:2], nil)
		testcheck.NoError(t, err)
		past = testcheck.Must(r.LoadCache(testcheck.Must(r.SaveCache(past))(t)))(t)
		last, next, err := r.ForwardCached(t.Context(), ids[2:], past)
		testcheck.NoError(t, err)
		if !slices.Equal(full.Data, slices.Concat(first.Data, last.Data)) || !reflect.DeepEqual(cache, next) {
			t.Fatalf("count %d changed across chunking", count)
		}
		previous = cache
		visits := make(map[uint32]int)
		for i, layer := range order {
			if r.layerProgram(i).Layer().Layer != layer {
				t.Fatalf("visit %d mapped to wrong weights", i)
			}
			if prior, ok := visits[layer]; ok && slices.Equal(cache.Layers[prior].Value.Data, cache.Layers[i].Value.Data) {
				t.Fatalf("visit %d reused the preceding pass's values", i)
			}
			visits[layer] = i
		}

		// A decode reads the active prefix of a larger capacity page. Both
		// attention and feed-forward sentinels append at its logical offset.
		b := tensor.NewBuilder()
		b.SetCacheAppendPlan(tensor.CacheAppendPlan{ActiveTokens: 2, SourceCapacityTokens: 4, CapacityTokens: 4})
		seen := map[string]bool{}
		loop, shared, err := r.weights.BindLoop(func(info gguf.TensorInfo) (*tensor.Tensor, error) {
			if seen[info.Name] {
				t.Fatalf("bound %s twice", info.Name)
			}
			seen[info.Name] = true
			return b.Input(info.Name, info.Type, tensor.MustShape(info.Extents()...)), b.Err()
		})
		testcheck.NoError(t, err)
		x := b.Input("hidden", gguf.DTypeF32, tensor.MustShape(4, 1))
		for i, layer := range order {
			program := r.layerProgram(i)
			schema := testcheck.Must(r.program.Model.CacheSchema(uint32(i), 4))(t)
			pair := schema.Primary
			k := b.Input("k", gguf.DTypeF32, pair.Key.Value.Shape)
			v := b.Input("v", gguf.DTypeF32, pair.Value.Value.Shape)
			block := model.CachedBlockContext{Builder: b, Input: x, Layer: layer, Loop: loop, Recurrent: program.Layer().Recurrent, Positions: []uint32{2}, PastKey: k, PastValue: v, CacheWrite: tensor.CacheWriteAppend}
			result := testcheck.Must(program.Build(block, shared[layer]))(t)
			if !pair.Key.Value.Matches(result.Key.Shape) || !pair.Value.Value.Matches(result.Value.Shape) || pair.Key.Mode.TokenAligned() && (result.Key.Op != tensor.OpCacheAppend || result.Value.Op != tensor.OpCacheAppend) {
				t.Fatalf("visit %d writes outside the cache page", i)
			}
			x = result.Output
		}
		if loop.Count != count || len(loop.States) != int(count) {
			t.Fatal("wrong count in graph")
		}
		testcheck.Must(tensor.CompileProgram(x))(t)
	}
}
