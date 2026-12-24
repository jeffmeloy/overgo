package reference

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

// TestARoutedAttentionIsComfyKitchens holds the routed attention's definition (tensor.RoutedAttention) to
// comfy_kitchen's sol_attn, the attention BookStudio's H3 graph runs above 12,288 rows, as its eager reference answers
// seeded heads (fixtures/comfy/sol-attention/golden.json, scripts/python_golden_references/
// comfy_sol_attention_golden.py): a ragged last block, a sink key block, a sink query block, and query blocks that lean
// toward far key blocks, so some keys are read past the neighbours and most are pooled.
func TestARoutedAttentionIsComfyKitchens(t *testing.T) {
	var golden struct {
		Seed                       int64
		Tokens, Heads, Width, Kept int
		Tau                        float32
		SinkKeyBlocks              uint32    `json:"sink_key_blocks"`
		SinkQueryBlocks            [2]uint32 `json:"sink_query_blocks"`
		FromDense                  float64   `json:"from_dense"`
		Spread                     float64
		Output                     []float32
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join("..", "..", "..", "fixtures", "comfy", "sol-attention", "golden.json")))(t), &golden))
	tokens, heads, width := golden.Tokens, golden.Heads, golden.Width
	count := tokens * heads * width
	drawn := testcheck.Must(torchrng.CPUNormal(golden.Seed, 3*count))(t)
	query, key, value := drawn[:count], drawn[count:2*count], drawn[2*count:]
	blocks := (tokens + tensor.RoutedAttentionBlock - 1) / tensor.RoutedAttentionBlock
	for index := range count {
		block, head, channel := index/(heads*width)/tensor.RoutedAttentionBlock, index/width%heads, index%width
		lean := func(by float64, block int) float32 {
			return float32(by * math.Cos(0.37*float64(block*(channel+1+head))))
		}
		query[index] = 2*query[index] + lean(1.5, block*5%blocks) + lean(0.02*float64(block), block*7%blocks)
		key[index] = 2*key[index] + lean(1.5, block)
	}
	shape := tensor.MustShape(uint64(width), uint64(heads), uint64(tokens))
	attributes := tensor.AttentionAttributes{
		Scale:  float32(1 / math.Sqrt(float64(width))),
		Routed: tensor.RoutedAttention{Tau: golden.Tau, SinkKeyBlocks: golden.SinkKeyBlocks, SinkQueryBlocks: golden.SinkQueryBlocks},
	}
	routed := testcheck.Must(attention(shape, Value{Shape: shape, Data: query}, Value{Shape: shape, Data: key}, Value{Shape: shape, Data: value}, nil, nil, nil, nil, attributes))(t)
	if len(golden.Output) != tokens*heads*golden.Kept {
		t.Fatalf("the capture holds %d values; want %d channels of %d rows", len(golden.Output), golden.Kept, tokens*heads)
	}
	var off, norm float64
	for row := range tokens * heads {
		for channel := range golden.Kept {
			want, got := float64(golden.Output[row*golden.Kept+channel]), float64(routed.Data[row*width+channel])
			off, norm = off+(got-want)*(got-want), norm+want*want
		}
	}
	// The capture's arithmetic is float32 and this is float64, so they part by no more than the capture parts from
	// itself when it sums its channels in another order (its spread). One block routed otherwise, a threshold of 1.2
	// spreads of the scores, parts them by 1.3e-2 of the capture's norm, no sink key block by 3.9e-2, no sink query
	// block by 1.8e-2, and the dense attention by the capture's from_dense.
	if distance := math.Sqrt(off / norm); distance > golden.Spread || golden.FromDense < golden.Spread {
		t.Fatalf("the routed attention is %.3g of the capture's norm from it, and the capture %.3g from the dense attention; the capture's own spread is %.3g", distance, golden.FromDense, golden.Spread)
	}
}

func TestCacheAppendPreservesCapacityAndWritesLogicalOffset(t *testing.T) {
	shape := tensor.MustShape(2, 1, 4)
	result := testcheck.Must(cacheAppend(
		shape,
		Value{Shape: tensor.MustShape(2, 1, 2), Data: []float32{1, 2, 3, 4}},
		Value{Shape: tensor.MustShape(2, 1, 1), Data: []float32{5, 6}},
		tensor.CacheAppendAttributes{Axis: 2, Offset: 2},
	))(t)
	want := []float32{1, 2, 3, 4, 5, 6, 0, 0}
	for index := range want {
		if result.Data[index] != want[index] {
			t.Fatalf("cache append = %v, want %v", result.Data, want)
		}
	}
}

func TestAttentionUsesLogicalTokensWithinCapacity(t *testing.T) {
	query := Value{Shape: tensor.MustShape(1, 1, 1), Data: []float32{1}}
	compactKey := Value{Shape: tensor.MustShape(1, 1, 2), Data: []float32{1, 2}}
	compactValue := Value{Shape: tensor.MustShape(1, 1, 2), Data: []float32{10, 20}}
	capacityKey := Value{Shape: tensor.MustShape(1, 1, 4), Data: []float32{1, 2, 100, 100}}
	capacityValue := Value{Shape: tensor.MustShape(1, 1, 4), Data: []float32{10, 20, -100, -100}}
	shape := tensor.MustShape(1, 1, 1)
	compact := testcheck.Must(attention(
		shape, query, compactKey, compactValue, nil, nil, nil, nil,
		tensor.AttentionAttributes{Scale: 1, Causal: true, QueryStart: 1},
	))(t)
	capacity := testcheck.Must(attention(
		shape, query, capacityKey, capacityValue, nil, nil, nil, nil,
		tensor.AttentionAttributes{
			Scale: 1, Causal: true, QueryStart: 1, KeyValueTokens: 2,
		},
	))(t)
	// The keys past the logical count are never read: the same float64 operations in the same order, bit for bit.
	if math.Float32bits(compact.Data[0]) != math.Float32bits(capacity.Data[0]) {
		t.Fatalf("logical/capacity attention = %v/%v", compact.Data, capacity.Data)
	}
}

func TestSelectTopKPairs(t *testing.T) {
	output := make([]float32, 4)
	selectTopKPairs([]float32{0, 1, 1, 3, 2, 2}, output, 2)
	if output[0] != 1 || output[1] != 3 || output[2] != 2 || output[3] != 2 {
		t.Fatalf("top-K pairs = %v", output)
	}
}

func TestTopKPartialMerge(t *testing.T) {
	input := Value{Shape: tensor.MustShape(5, 1), Data: []float32{1, 5, 2, 4, 3}}
	attributes := tensor.TopKAttributes{K: 2, Chunk: 3}
	partialShape := tensor.MustShape(2, 2, 2, 1)
	partials := testcheck.Must(topKPartials(partialShape, input, attributes))(t)
	if partials.Data[0] < 0 {
		t.Fatalf("partials = %v", partials.Data)
	}
	merged := testcheck.Must(topKPairs(tensor.MustShape(2, 2, 1), partials, attributes))(t)
	if merged.Data[0] != 1 || merged.Data[2] != 3 {
		t.Fatalf("merged = %v", merged.Data)
	}
}

func TestTopKPartialMergeMultiChunk(t *testing.T) {
	const width = 4099
	data := make([]float32, width*2)
	for index := range data {
		data[index] = -0.2 + 0.013*float32(((index*7+17*3)%19)-9)
	}
	attributes := tensor.TopKAttributes{K: 40, Chunk: 1024}
	partials := testcheck.Must(topKPartials(
		tensor.MustShape(2, 40, 5, 2),
		Value{Shape: tensor.MustShape(width, 2), Data: data}, attributes,
	))(t)
	if partials.Data[0] < 0 {
		t.Fatalf("partial head = %v", partials.Data[:8])
	}
	merged := testcheck.Must(topKPairs(tensor.MustShape(2, 40, 2), partials, attributes))(t)
	if merged.Data[0] < 0 {
		t.Fatalf("merged head = %v", merged.Data[:8])
	}
}
