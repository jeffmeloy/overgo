//go:build cudatest

package executor

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/model"
	"overgo/internal/modeltest"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestExecutorImplicitZeroFeed(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "zero", 4)
	output := builder.Scale(input, 3)
	cuda := newFixtureExecutor(t)
	got := testcheck.Must(cuda.Execute(context.WithoutCancel(t.Context()), []*tensor.Tensor{output}, map[*tensor.Tensor]reference.Value{
		input: reference.ZeroValue(input.Shape),
	}))(t)
	for index, value := range got[output].Data {
		if value != 0 {
			t.Fatalf("implicit zero[%d] = %v", index, value)
		}
	}
}

func TestExecutorBF16RoundMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 6)
	output := builder.BF16Round(input)
	value := reference.Value{Shape: input.Shape, Data: []float32{
		1, 1.00390625, 1.01171875, -1.01171875, float32(math.Inf(1)), float32(math.NaN()),
	}}
	feeds := map[*tensor.Tensor]reference.Value{input: value}
	checkCUDAGraph(t, feeds, bitExactGraphCheck(output))
}

func TestExecutorLoRAMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	builder.SetLoRA(map[string][]tensor.LoRADefinition{
		"projection": {{
			AName: "adapter.projection.lora_a", BName: "adapter.projection.lora_b",
			AShape: tensor.MustShape(2, 1), BShape: tensor.MustShape(1, 2),
			AData: []float32{2, 3}, BData: []float32{4, 5}, Scale: 0.5,
		}},
		"token_embd.weight": {{
			AName: "adapter.token.lora_a", BName: "adapter.token.lora_b",
			AShape: tensor.MustShape(1, 3), BShape: tensor.MustShape(1, 2),
			AData: []float32{7, 11, 13}, BData: []float32{2, 3}, Scale: 0.25, Embedding: true,
		}},
		"up": {
			{
				AName: "adapter.0.up.lora_a", BName: "adapter.0.up.lora_b",
				AShape: tensor.MustShape(2, 1, 1), BShape: tensor.MustShape(1, 1, 1),
				AData: []float32{1, 1}, BData: []float32{2}, Scale: 1,
			},
			{
				AName: "adapter.1.up.lora_a", BName: "adapter.1.up.lora_b",
				AShape: tensor.MustShape(2, 1, 1), BShape: tensor.MustShape(1, 1, 1),
				AData: []float32{1, 0}, BData: []float32{1}, Scale: 1,
			},
		},
	})
	projection := floatInput(builder, "projection", 2, 2)
	input := floatInput(builder, "input", 2, 1)
	table := floatInput(builder, "token_embd.weight", 2, 3)
	outputs := []*tensor.Tensor{
		builder.MulMat(projection, input),
		builder.GetRows(table, []uint32{1}),
	}
	moeRouter := floatInput(builder, "router", 2, 1)
	moeGate := floatInput(builder, "gate", 2, 1, 1)
	moeUp := floatInput(builder, "up", 2, 1, 1)
	moeDown := floatInput(builder, "down", 1, 2, 1)
	outputs = append(outputs, builder.MoEWithOptions(input, moeRouter, moeUp, moeDown, tensor.MoEOptions{Gate: moeGate, TopK: 1, NormalizeTopKProb: false, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1}))
	feeds := map[*tensor.Tensor]reference.Value{
		projection: {Shape: projection.Shape, Data: []float32{1, 0, 0, 1}},
		input:      {Shape: input.Shape, Data: []float32{1, 2}},
		table:      {Shape: table.Shape, Data: []float32{1, 2, 3, 4, 5, 6}},
		moeRouter:  {Shape: moeRouter.Shape, Data: []float32{0, 0}},
		moeGate:    {Shape: moeGate.Shape, Data: []float32{1, 0}},
		moeUp:      {Shape: moeUp.Shape, Data: []float32{0, 0}},
		moeDown:    {Shape: moeDown.Shape, Data: []float32{1, 2}},
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyProjection)...)
}

func TestExecutorSparsePrimitivesMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 4, 2)
	transformed := builder.FWHT(input)
	argmax := builder.TopK(transformed, 1)
	indices := builder.TopK(transformed, 2)
	pairs := builder.TopKPairs(transformed, 2)
	table := floatInput(builder, "table", 2, 4)
	gathered := builder.GatherLast(table, indices)
	query := floatInput(builder, "query", 1, 1, 2)
	key := floatInput(builder, "key", 1, 1, 4)
	value := floatInput(builder, "value", 1, 1, 4)
	attention := builder.SparseAttentionWithOffset(query, key, value, indices, 1, false, 0)
	causalAttention := builder.SparseAttentionWithOffset(query, key, value, indices, 1, true, 0)
	indexerQuery := floatInput(builder, "indexer_query", 2, 2, 2)
	indexerKey := floatInput(builder, "indexer_key", 2, 1, 4)
	indexerWeights := floatInput(builder, "indexer_weights", 2, 2)
	indexerScores := builder.IndexerScore(indexerQuery, indexerKey, indexerWeights, 0.5, 2)
	ordering := floatInput(builder, "ordering", 8, 3)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		input:          {Shape: input.Shape, Data: []float32{1, 2, 3, 4, 4, 3, 2, 1}},
		table:          {Shape: table.Shape, Data: []float32{10, 11, 20, 21, 30, 31, 40, 41}},
		query:          {Shape: query.Shape, Data: []float32{1, 1}},
		key:            {Shape: key.Shape, Data: []float32{0, 1, 2, 3}},
		value:          {Shape: value.Shape, Data: []float32{10, 20, 30, 40}},
		indexerQuery:   {Shape: indexerQuery.Shape, Data: []float32{1, 0, 0, 1, 1, 1, -1, 1}},
		indexerKey:     {Shape: indexerKey.Shape, Data: []float32{1, 0, 0, 1, 1, 1, -1, 1}},
		indexerWeights: {Shape: indexerWeights.Shape, Data: []float32{2, 1, 1, 3}},
		ordering: {Shape: ordering.Shape, Data: []float32{
			float32(math.NaN()), 2, 2, float32(math.Inf(1)), float32(math.Inf(-1)), -1, 0, float32(math.NaN()),
			7, 6, 5, 4, 3, 2, 1, 0,
			0, 1, 2, 3, 4, 5, 6, 7,
		}},
	}
	outputs := []*tensor.Tensor{transformed, argmax, indices, pairs, gathered, attention, causalAttention, indexerScores}
	for _, k := range []uint32{2, 5, 8} {
		outputs = append(outputs, builder.TopK(ordering, k))
	}
	outputs = append(outputs, builder.BlockTopK(ordering, 1, 1, 5, 8))
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyProjection)...)
}

// TestExecutorGroupedSparseAttentionMatchesReference runs Flash-Next's
// selected attention, 24 query heads over 2 key/value heads of 256 channels,
// as a prompt (whole head groups a block, several tiles of slots) and as a
// short step (a head a block), with skipped slots and slots after the query;
// and a value row wider than a block's accumulators, which the per-channel
// kernel serves. The prompt's 260 rows take the tensor-core kernel, its FP16
// operands held to the reference within selectedHalfTolerance and its output to
// the bits pinned here.
func TestExecutorGroupedSparseAttentionMatchesReference(t *testing.T) {
	type fixture struct {
		keyWidth, valueWidth, queryHeads, keyValueHeads uint64
		queryTokens, keyValueTokens, selected           uint64
		queryStart                                      uint32
		tolerance                                       float64
		// bits: SHA-256 of the output, where it is pinned.
		bits string
	}
	const (
		flashNextWidth    = 256
		flashNextHeads    = 24
		flashNextKVHeads  = 2
		flashNextCache    = 300
		flashNextSelected = 64
		promptQueries     = 130
		promptStart       = 170
		stepQueries       = 2
		stepStart         = 298
		wideValueWidth    = 8192
		wideKeyWidth      = 4
		wideCache         = 6
		wideQueries       = 3
		wideSelected      = 4
		wideStart         = 3
		// skippedSlot marks a slot the attention skips, every skipEvery-th.
		skippedSlot      = -1
		skipEvery        = 13
		indexTokenStride = 31
		indexSlotStride  = 7
		inputScale       = 0.01
		// selectedHalfTolerance bounds the tensor-core prompt kernel, whose keys, queries, values and probabilities round to
		// FP16: its values reach 9, and the rounding moves an output by up to 7.9e-4.
		selectedHalfTolerance = 2e-3
	)
	fixtures := []fixture{
		{flashNextWidth, flashNextWidth, flashNextHeads, flashNextKVHeads, promptQueries, flashNextCache, flashNextSelected, promptStart, selectedHalfTolerance,
			"5fbf31f9a45ad17178140960761d49101b08844d03c7da5602ce308853cbaa0d"},
		{flashNextWidth, flashNextWidth, flashNextHeads, flashNextKVHeads, stepQueries, flashNextCache, flashNextSelected, stepStart, accuracySparse, ""},
		{wideKeyWidth, wideValueWidth, 1, 1, wideQueries, wideCache, wideSelected, wideStart, accuracySparse, ""},
	}
	for _, f := range fixtures {
		builder := tensor.NewBuilder()
		query := floatInput(builder, "query", f.keyWidth, f.queryHeads, f.queryTokens)
		key := floatInput(builder, "key", f.keyWidth, f.keyValueHeads, f.keyValueTokens)
		value := floatInput(builder, "value", f.valueWidth, f.keyValueHeads, f.keyValueTokens)
		indices := floatInput(builder, "indices", f.selected, f.queryTokens)
		attention := builder.SparseAttentionWithOffset(query, key, value, indices, 1/float32(math.Sqrt(float64(f.keyWidth))), true, f.queryStart)
		testcheck.NoError(t, builder.Err())
		slots := make([]float32, f.selected*f.queryTokens)
		for token := range f.queryTokens {
			for slot := range f.selected {
				index := float32((token*indexTokenStride + slot*indexSlotStride) % f.keyValueTokens)
				if slot%skipEvery == skipEvery-1 {
					index = skippedSlot
				}
				slots[token*f.selected+slot] = index
			}
		}
		feeds := map[*tensor.Tensor]reference.Value{
			query:   patternedValue(query.Shape, 3, inputScale, 0),
			key:     patternedValue(key.Shape, 5, inputScale, 0),
			value:   patternedValue(value.Shape, 7, 1, 0),
			indices: {Shape: indices.Shape, Data: slots},
		}
		got := checkCUDAGraph(t, feeds, uniformGraphChecks([]*tensor.Tensor{attention}, f.tolerance)...)
		if f.bits == "" {
			continue
		}
		digest := sha256.Sum256(driver.Bytes(got[attention].Data))
		if bits := hex.EncodeToString(digest[:]); bits != f.bits {
			t.Errorf("%d queries: output %s, pinned %s", f.queryTokens, bits, f.bits)
		}
	}
}

// TestExecutorSplitSparseAttentionMatchesReference runs Flash-Next's selected
// attention, 24 query heads over 2 key/value heads of 256 channels, over 2,048
// selected slots of a 3,000-token cache as a decode step and as a speculative
// span of three tokens, and as a step of 20 slots, one span. Skipped slots
// and slots after the query are spread through each. Each runs the split kernel, its
// spans folded by the decode combine where they are more than one, against
// the reference.
func TestExecutorSplitSparseAttentionMatchesReference(t *testing.T) {
	const (
		width, heads, keyValueHeads, cache = 256, 24, 2, 3000
		// skippedSlot marks a slot the attention skips, every skipEvery-th.
		skippedSlot      = -1
		skipEvery        = 13
		indexTokenStride = 31
		indexSlotStride  = 7
		inputScale       = 0.01
		// A launch record is four header words, then eight bytes a pointer and four a scalar; the split
		// kernel takes seven pointers and eleven scalars.
		splitRecord = 4*8 + 7*8 + 11*4
	)
	word := binary.LittleEndian.Uint64
	for _, f := range []struct {
		name                  string
		queryTokens, selected uint64
		queryStart            uint32
	}{
		{"decode", 1, 2048, cache - 1},
		{"span", 3, 2048, cache - 3},
		{"one-span", 1, 20, cache - 1},
	} {
		t.Run(f.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			query := floatInput(builder, "query", width, heads, f.queryTokens)
			key := floatInput(builder, "key", width, keyValueHeads, cache)
			value := floatInput(builder, "value", width, keyValueHeads, cache)
			indices := floatInput(builder, "indices", f.selected, f.queryTokens)
			attention := builder.SparseAttentionWithOffset(query, key, value, indices, 1/float32(math.Sqrt(width)), true, f.queryStart)
			testcheck.NoError(t, builder.Err())
			slots := make([]float32, f.selected*f.queryTokens)
			for token := range f.queryTokens {
				for slot := range f.selected {
					index := float32((token*indexTokenStride + slot*indexSlotStride + uint64(f.queryStart)/2) % cache)
					if slot%skipEvery == skipEvery-1 {
						index = skippedSlot
					}
					slots[token*f.selected+slot] = index
				}
			}
			feeds := map[*tensor.Tensor]reference.Value{
				query:   patternedValue(query.Shape, 3, inputScale, 0),
				key:     patternedValue(key.Shape, 5, inputScale, 0),
				value:   patternedValue(value.Shape, 7, 1, 0),
				indices: {Shape: indices.Shape, Data: slots},
			}
			program := testcheck.Must(tensor.CompileProgram(attention))(t)
			want := testcheck.Must(reference.Execute(program.Outputs(), feeds))(t)
			cuda := newFixtureExecutor(t)
			trace := &device.LaunchTrace{}
			testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error { state.Trace = trace; return nil }))
			got := testcheck.Must(cuda.ExecuteProgram(context.WithoutCancel(t.Context()), program, feeds))(t)
			compare(t, got[attention].Data, want[attention].Data, accuracySparse)
			geometry, _ := splitSparseAttention(width, width, heads, keyValueHeads, uint32(f.queryTokens), uint32(f.selected))
			data := trace.Data
			if len(data) < splitRecord+8 && geometry.splits > 1 || len(data) < 8 || word(data) != uint64(kernelSparseAttentionSplitF32) {
				t.Fatal("the split kernel did not run first")
			}
			if folded := geometry.splits > 1; folded != (len(data) > splitRecord && word(data[splitRecord:]) == uint64(kernelAttentionDecodeCombineF32)) {
				t.Fatalf("%d spans, and the decode combine ran %t", geometry.splits, !folded)
			}
		})
	}
}

// TestExecutorTopKRowsMatchReference selects Flash-Next's indexer blocks, a
// budget of 2,048 tokens in blocks of 4, for prompt rows that see more blocks
// than the budget and rows that see fewer, and a plain top 2,048 of 5,000,
// over scores on a coarse grid (ties) with NaN, signed zeros and infinities.
func TestExecutorTopKRowsMatchReference(t *testing.T) {
	const (
		flashNextBudget    = 2048
		flashNextBlockSize = 4
		blocks             = 1300
		cached             = blocks * flashNextBlockSize
		tailRows           = 64
		tailStart          = cached - tailRows
		headRows           = 700
		plainWidth         = 5000
		plainRows          = 4
		gridSteps          = 64
		gridCenter         = 2048
		specialEvery       = 9
	)
	specials := []float32{float32(math.NaN()), float32(math.Copysign(0, -1)), 0, float32(math.Inf(1)), float32(math.Inf(-1))}
	scores := func(shape tensor.Shape) reference.Value {
		elements, _ := shape.Elements()
		data := make([]float32, elements)
		state := uint32(11)
		for index := range data {
			state = state*1664525 + 1013904223
			data[index] = float32(int32(state>>20)-gridCenter) / gridSteps
			if index%specialEvery == 0 {
				data[index] = specials[int(state>>8)%len(specials)]
			}
		}
		return reference.Value{Shape: shape, Data: data}
	}
	builder := tensor.NewBuilder()
	tail := floatInput(builder, "tail", blocks, tailRows)
	head := floatInput(builder, "head", blocks, headRows)
	plain := floatInput(builder, "plain", plainWidth, plainRows)
	outputs := []*tensor.Tensor{
		builder.BlockTopK(tail, flashNextBudget, flashNextBlockSize, tailStart, cached),
		builder.BlockTopK(head, flashNextBudget, flashNextBlockSize, 0, cached),
		builder.TopK(plain, flashNextBudget),
	}
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{tail: scores(tail.Shape), head: scores(head.Shape), plain: scores(plain.Shape)}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyExact)...)
}

// TestExecutorArgmaxWideRowsMatchReference picks each row's largest value, the lower index of a tie, over a
// vocabulary-wide row read four values a load and an odd width whose later rows are not 16-byte aligned, as the host
// reference does; a row with a NaN picks -1, the card's mark of invalid logits.
func TestExecutorArgmaxWideRowsMatchReference(t *testing.T) {
	const (
		vocabulary, odd, rows = 248320, 5001, 3
		gridSteps, gridCenter = 64, 2048
		peak                  = 1000
		nanRow                = 2
		invalid               = -1
	)
	withNaN := false
	scores := func(shape tensor.Shape) reference.Value {
		elements, _ := shape.Elements()
		width := int(shape.Dims[0])
		data := make([]float32, elements)
		state := uint32(23)
		for index := range data {
			state = state*1664525 + 1013904223
			data[index] = float32(int32(state>>20)-gridCenter) / gridSteps
		}
		for row := range rows {
			// A tie at the peak: the lower index wins.
			data[row*width+width/3], data[row*width+width-1] = peak, peak
		}
		if withNaN {
			data[nanRow*width+width/2] = float32(math.NaN())
		}
		return reference.Value{Shape: shape, Data: data}
	}
	builder := tensor.NewBuilder()
	wide := floatInput(builder, "wide", vocabulary, rows)
	unaligned := floatInput(builder, "unaligned", odd, rows)
	outputs := []*tensor.Tensor{builder.TopK(wide, 1), builder.TopK(unaligned, 1)}
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{wide: scores(wide.Shape), unaligned: scores(unaligned.Shape)}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyExact)...)
	withNaN = true
	feeds = map[*tensor.Tensor]reference.Value{wide: scores(wide.Shape), unaligned: scores(unaligned.Shape)}
	values := testcheck.Must(newFixtureExecutor(t).Execute(t.Context(), outputs, feeds))(t)
	for _, output := range outputs {
		if picked := values[output].Data; picked[nanRow] != invalid || picked[0] == invalid {
			t.Fatalf("picks with a NaN in row %d = %v", nanRow, picked)
		}
	}
}

func TestExecutorTopKPairsMultiChunkMatchesReference(t *testing.T) {
	const (
		fixtureWidth = 4099
		fixtureRows  = 2
		fixtureTopK  = 40
	)
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", fixtureWidth, fixtureRows)
	output := builder.TopKPairs(input, fixtureTopK)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 17, 0.013, -0.2),
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks([]*tensor.Tensor{output}, accuracyExact)...)
}

func TestExecutorDeepSeek4PrimitivesMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 2, 1)
	hcFN := floatInput(builder, "hc_fn", 4, 8)
	hcScale := floatInput(builder, "hc_scale", 3)
	hcBase := floatInput(builder, "hc_base", 8)
	hc := builder.HyperConnectionInit(input, 2)
	branch := builder.HyperConnectionPre(hc, hcFN, hcScale, hcBase, 2, 2, 1e-5, 1e-6)
	hc = builder.HyperConnectionPost(branch, hc, hcFN, hcScale, hcBase, 2, 2, 1e-5, 1e-6)
	headFN := floatInput(builder, "head_fn", 4, 2)
	headScale := floatInput(builder, "head_scale", 1)
	headBase := floatInput(builder, "head_base", 2)
	head := builder.HyperConnectionHead(hc, headFN, headScale, headBase, 2, 1e-5, 1e-6)
	query := floatInput(builder, "query", 2, 1, 2)
	cache := floatInput(builder, "cache", 2, 1, 3)
	positions := floatInput(builder, "positions", 1, 1, 3)
	sinks := floatInput(builder, "sinks", 1)
	attention := builder.CompressedAttention(query, cache, positions, sinks, nil, nil, nil, nil, nil, nil, nil, nil,
		tensor.CompressedAttentionAttributes{
			Positions: []uint32{1, 2}, Window: 3, Heads: 1, RotaryDimensions: 2,
			FrequencyBase: 10000, FrequencyScale: 1, AttentionFactor: 1, NormEpsilon: 1e-5,
		})
	router := floatInput(builder, "router", 2, 2)
	gate := floatInput(builder, "gate", 2, 2, 2)
	up := floatInput(builder, "up", 2, 2, 2)
	down := floatInput(builder, "down", 2, 2, 2)
	selected := floatInput(builder, "selected", 1, 1)
	moe := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: nil, SelectedExperts: selected, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSqrtSoftplus, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1, SwiGLUClamp: 0.15})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		input: {Shape: input.Shape, Data: []float32{2, 4}},
		hcFN:  patternedValue(hcFN.Shape, 3, 0.1, 0), hcScale: patternedValue(hcScale.Shape, 5, 0.1, 0),
		hcBase: patternedValue(hcBase.Shape, 7, 0.1, 0), headFN: patternedValue(headFN.Shape, 11, 0.1, 0),
		headScale: patternedValue(headScale.Shape, 13, 0.1, 0), headBase: patternedValue(headBase.Shape, 17, 0.1, 0),
		query:     {Shape: query.Shape, Data: []float32{1, 0, 0, 1}},
		cache:     {Shape: cache.Shape, Data: []float32{1, 0, 0, 1, 1, 1}},
		positions: {Shape: positions.Shape, Data: []float32{0, 1, 2}},
		sinks:     {Shape: sinks.Shape, Data: []float32{-2}},
		router:    patternedValue(router.Shape, 19, 0.2, 0), gate: patternedValue(gate.Shape, 23, 0.2, 0),
		up: patternedValue(up.Shape, 29, 0.2, 0), down: patternedValue(down.Shape, 31, 0.2, 0),
		selected: {Shape: selected.Shape, Data: []float32{1}},
	}
	outputs := []*tensor.Tensor{head, attention, moe}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracySparse)...)
}

const (
	dsaFixtureTokens = 3
	dsaSeedModulo    = 13
	dsaSeedBase      = 3
	dsaValueScale    = 0.2
	dsaValueOffset   = 0.1
)

func dsaFixtureWeights(builder *tensor.Builder, spec model.Spec) model.LayerGraphWeights {
	shapes := spec.TensorShapes(0)
	queryRank := uint64(spec.QLoRARank)
	kvRank := uint64(spec.KVLoRARank)
	rope := uint64(spec.RopeDimensionCount)
	indexerHeads := uint64(spec.IndexerHeadCount)
	indexerKey := uint64(spec.IndexerKeyLength)
	return model.LayerGraphWeights{
		AttentionNorm:      floatInput(builder, "attn_norm", shapes.Embedding),
		AttentionQ:         floatInput(builder, "q_a", shapes.Embedding, queryRank),
		AttentionQNorm:     floatInput(builder, "q_norm", queryRank),
		AttentionQB:        floatInput(builder, "q_b", queryRank, shapes.QueryProjectionWidth()),
		AttentionKVAMQA:    floatInput(builder, "kv_a", shapes.Embedding, kvRank+rope),
		AttentionKVANorm:   floatInput(builder, "kv_norm", kvRank),
		AttentionKB:        floatInput(builder, "k_b", shapes.Key-rope, kvRank, shapes.QueryHeads),
		AttentionVB:        floatInput(builder, "v_b", kvRank, shapes.Value, shapes.QueryHeads),
		AttentionOutput:    floatInput(builder, "attn_out", shapes.AttentionOutputWidth(), shapes.Embedding),
		FeedForwardNorm:    floatInput(builder, "ffn_norm", shapes.Embedding),
		FeedForwardGate:    floatInput(builder, "ffn_gate", shapes.Embedding, shapes.FeedForward),
		FeedForwardUp:      floatInput(builder, "ffn_up", shapes.Embedding, shapes.FeedForward),
		FeedForwardDown:    floatInput(builder, "ffn_down", shapes.FeedForward, shapes.Embedding),
		IndexerKNorm:       floatInput(builder, "indexer_norm", indexerKey),
		IndexerKNormBias:   floatInput(builder, "indexer_norm_bias", indexerKey),
		IndexerProjection:  floatInput(builder, "indexer_proj", shapes.Embedding, indexerHeads),
		IndexerAttentionK:  floatInput(builder, "indexer_k", shapes.Embedding, indexerKey),
		IndexerAttentionQB: floatInput(builder, "indexer_q", queryRank, indexerHeads*indexerKey),
	}
}

func TestExecutorGLMDSABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := modeltest.GLMDSA().Spec
	input := floatInput(builder, "input", uint64(spec.EmbeddingLength), dsaFixtureTokens)
	weights := dsaFixtureWeights(builder, spec)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, fixturePositions(dsaFixtureTokens), nil, nil, 0, false,
	))(t)
	outputs := []*tensor.Tensor{
		result.Output, result.Key, result.Value, result.Auxiliary,
		result.States[model.CacheStateIndexerKey].Value,
	}
	feeds := make(map[*tensor.Tensor]reference.Value)
	for _, node := range testcheck.Must(tensor.CompileProgram(outputs...))(t).Order() {
		if node.Op == tensor.OpInput {
			feeds[node] = patternedValue(
				node.Shape, int(node.ID%dsaSeedModulo)+dsaSeedBase, dsaValueScale, dsaValueOffset,
			)
		}
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracySparse)...)
}

func TestExecutorDeepSeek32BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := modeltest.DeepSeek32().Spec
	input := floatInput(builder, "input", uint64(spec.EmbeddingLength), dsaFixtureTokens)
	weights := dsaFixtureWeights(builder, spec)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, fixturePositions(dsaFixtureTokens), nil, nil, 0, false,
	))(t)
	outputs := []*tensor.Tensor{
		result.Output, result.Key, result.Value,
		result.States[model.CacheStateIndexerKey].Value,
	}
	feeds := make(map[*tensor.Tensor]reference.Value)
	for _, node := range testcheck.Must(tensor.CompileProgram(outputs...))(t).Order() {
		if node.Op == tensor.OpInput {
			feeds[node] = patternedValue(
				node.Shape, int(node.ID%dsaSeedModulo)+dsaSeedBase, dsaValueScale, dsaValueOffset,
			)
		}
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyMLA)...)
}

func TestExecutorMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(8, 3)
	left := builder.Input("left", dtype.F32, shape)
	right := builder.Input("right", dtype.F32, shape)
	add := builder.Add(left, right)
	multiply := builder.Multiply(add, right)
	divide := builder.Divide(multiply, right)
	scale := builder.Scale(multiply, 0.25)
	layerNorm := builder.LayerNorm(scale, 1e-5)
	reluSquared := builder.ReLUSquared(scale)
	norm := builder.RMSNorm(scale, 1e-5)
	silu := builder.SiLU(norm)
	geluErf := builder.GELUErf(norm)
	sigmoid := builder.Sigmoid(norm)
	softplus := builder.Softplus(builder.GELU(silu))
	atan := builder.Atan(scale)
	pixels := floatInput(builder, "pixels", 8, 2, 1)
	shuffled := builder.PixelShuffle2D(pixels, 2)
	xielu := builder.XIELU(scale, 0.8, 0.2, 0.5, -0.1)
	l2Norm := builder.L2Norm(builder.Add(sigmoid, softplus), 1e-6)
	output := builder.Softmax(l2Norm)
	testcheck.NoError(t, builder.Err())
	leftData := make([]float32, 24)
	rightData := make([]float32, 24)
	for i := range leftData {
		leftData[i] = float32(i-11) / 3
		rightData[i] = float32((i%7)+1) / 5
	}
	leftValue, _ := reference.NewValue(shape, leftData)
	rightValue, _ := reference.NewValue(shape, rightData)
	feeds := map[*tensor.Tensor]reference.Value{
		left: leftValue, right: rightValue,
		pixels: {Shape: pixels.Shape, Data: []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
	}
	outputs := []*tensor.Tensor{output, layerNorm, reluSquared, geluErf, xielu, divide, atan, shuffled}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyElementwise)...)
}

func TestExecutorMPTVariantsMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	feeds := make(map[*tensor.Tensor]reference.Value)
	seed := 5
	input := func(name string, shape tensor.Shape, scale, offset float32) *tensor.Tensor {
		item := builder.Input(name, dtype.F32, shape)
		feeds[item] = patternedValue(shape, seed, scale, offset)
		seed += 2
		return item
	}
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mpt", EmbeddingLength: 4, FeedForwardLength: 6,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 2, ValueLength: 2,
		RopeDisabled: true, MaxALiBiBias: 8,
		AttentionClamp: 2},
	}
	weights := model.LayerGraphWeights{
		AttentionNorm:              input("attn_norm", tensor.MustShape(4), 0.03, 0.9),
		AttentionQKV:               input("qkv", tensor.MustShape(4, 12), 0.03, -0.1),
		AttentionQKVBias:           input("qkv_bias", tensor.MustShape(12), 0.02, -0.03),
		AttentionQNorm:             input("q_norm", tensor.MustShape(4), 0.03, 0.9),
		AttentionKNorm:             input("k_norm", tensor.MustShape(4), 0.03, 0.9),
		AttentionQNormBias:         input("q_norm_bias", tensor.MustShape(4), 0.02, -0.02),
		AttentionKNormBias:         input("k_norm_bias", tensor.MustShape(4), 0.02, -0.02),
		AttentionOutput:            input("attn_out", tensor.MustShape(4, 4), 0.03, -0.1),
		AttentionOutputBias:        input("attn_out_bias", tensor.MustShape(4), 0.02, -0.03),
		FeedForwardNorm:            input("ffn_norm", tensor.MustShape(4), 0.03, 0.9),
		FeedForwardUp:              input("ffn_up", tensor.MustShape(4, 6), 0.03, -0.1),
		FeedForwardUpBias:          input("ffn_up_bias", tensor.MustShape(6), 0.02, -0.03),
		FeedForwardActivationScale: input("ffn_act_scales", tensor.MustShape(6), 0.02, 0.8),
		FeedForwardDown:            input("ffn_down", tensor.MustShape(6, 4), 0.03, -0.1),
		FeedForwardDownBias:        input("ffn_down_bias", tensor.MustShape(4), 0.02, -0.03),
	}
	current := input("current", tensor.MustShape(4, 3), 0.08, -0.1)
	output := testcheck.Must(buildFixtureDenseBlock(builder, current, spec, weights, []uint32{0, 1, 2}))(t)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyModelLoose})
}

func TestExecutorGroupedMulMatMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	left := floatInput(builder, "left", 4, 3, 2)
	right := floatInput(builder, "right", 4, 2, 3)
	output := builder.GroupedMulMat(left, right)
	feeds := map[*tensor.Tensor]reference.Value{
		left:  patternedValue(left.Shape, 11, 0.13, -0.2),
		right: patternedValue(right.Shape, 7, 0.09, 0.05),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyProjection})
}

func TestExecutorQuantizedGroupedMulMatMatchesReference(t *testing.T) {
	leftShape := tensor.MustShape(32, 3, 2)
	rightShape := tensor.MustShape(32, 2, 2)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	rightValue := patternedValue(rightShape, 7, 0.05, 0.02)
	storage := testcheck.Must(quant.Quantize(dtype.Q8_0, leftValue.Data))(t)
	dequantized := testcheck.Must(quant.Dequantize(dtype.Q8_0, storage, uint64(len(leftValue.Data))))(t)
	checkResidentBinaryGraph(
		t, dtype.Q8_0, leftShape, storage, dequantized, rightValue,
		func(builder *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
			return builder.GroupedMulMat(left, right)
		},
		accuracyQuantKernel,
	)
}

func TestExecutorMoEMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 2, 2)
	router := floatInput(builder, "router", 2, 3)
	gate := floatInput(builder, "gate", 2, 2, 3)
	up := floatInput(builder, "up", 2, 2, 3)
	down := floatInput(builder, "down", 2, 2, 3)
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	testcheck.NoError(t, builder.Err())
	value := func(shape tensor.Shape, data []float32) reference.Value {
		result := testcheck.Must(reference.NewValue(shape, data))(t)
		return result
	}
	feeds := map[*tensor.Tensor]reference.Value{
		input: value(input.Shape, []float32{0.5, -1, 1.5, 0.25}),
		router: value(router.Shape, []float32{
			1, -0.5,
			-0.25, 0.75,
			0.5, 0.5,
		}),
		gate: value(gate.Shape, []float32{
			1, 0, 0, 1,
			0.5, -0.5, 1, 0.25,
			-1, 0.5, 0.25, 1,
		}),
		up: value(up.Shape, []float32{
			0.25, 1, -0.5, 0.75,
			1, 0.5, 0.5, -1,
			0.75, -0.25, 1, 0.5,
		}),
		down: value(down.Shape, []float32{
			1, -0.5, 0.25, 0.75,
			-0.25, 1, 0.5, -0.75,
			0.75, 0.25, -1, 0.5,
		}),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyState})
}

func TestExecutorMoEExpertScaleMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 2, 2)
	router := floatInput(builder, "router", 2, 2)
	gate := floatInput(builder, "gate", 2, 2, 2)
	up := floatInput(builder, "up", 2, 2, 2)
	down := floatInput(builder, "down", 2, 2, 2)
	expertScale := floatInput(builder, "expert_scale", 2)
	output := builder.MoEWithOptions(
		input, router, up, down, tensor.MoEOptions{RouterInput: input, Gate: gate, ExpertScale: expertScale, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationGELU, ExpertIndexDivisor: 1})

	scaleValue := testcheck.Must(reference.NewValue(expertScale.Shape, []float32{0.5, 1.75}))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:       patternedValue(input.Shape, 3, 0.2, 0),
		router:      patternedValue(router.Shape, 5, 0.15, 0),
		gate:        patternedValue(gate.Shape, 7, 0.1, 0),
		up:          patternedValue(up.Shape, 11, 0.1, 0),
		down:        patternedValue(down.Shape, 13, 0.1, 0),
		expertScale: scaleValue,
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyStateLoose})
}

func TestExecutorGroupedMoEMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 4, 2)
	routerInput := floatInput(builder, "router-input", 4, 2)
	router := floatInput(builder, "router", 4, 4)
	gate := floatInput(builder, "gate", 4, 3, 2)
	up := floatInput(builder, "up", 4, 3, 2)
	down := floatInput(builder, "down", 3, 4, 2)
	output := builder.MoEWithOptions(
		input, router, up, down, tensor.MoEOptions{RouterInput: routerInput, Gate: gate, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 2})

	feeds := map[*tensor.Tensor]reference.Value{
		input:       patternedValue(input.Shape, 3, 0.2, 0),
		routerInput: patternedValue(routerInput.Shape, 5, 0.15, 0),
		router:      patternedValue(router.Shape, 7, 0.1, 0),
		gate:        patternedValue(gate.Shape, 11, 0.08, 0),
		up:          patternedValue(up.Shape, 13, 0.08, 0),
		down:        patternedValue(down.Shape, 17, 0.08, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyStateLoose})
}

func TestExecutorGroupedMoESupportsTopKPolicyBoundary(t *testing.T) {
	const expertCount = uint64(tensor.MaxMoETopK)
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 1, 1)
	router := floatInput(builder, "router", 1, expertCount)
	gate := floatInput(builder, "gate", 1, 1, expertCount)
	up := floatInput(builder, "up", 1, 1, expertCount)
	down := floatInput(builder, "down", 1, 1, expertCount)
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: uint32(expertCount), NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		input:  patternedValue(input.Shape, 3, 0.1, 0.2),
		router: patternedValue(router.Shape, 5, 0.1, 0),
		gate:   patternedValue(gate.Shape, 7, 0.1, 0),
		up:     patternedValue(up.Shape, 11, 0.1, 0),
		down:   patternedValue(down.Shape, 13, 0.1, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyProjection})
}

func TestExecutorGroveMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "grovemoe", BlockCount: 1, EmbeddingLength: 8,
		FeedForwardLength: 24,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, ExpertChunkFeedForward: 3, ExpertWeightsScale: 1.25,
		ExpertGroupScale: 0.5, ExpertsPerGroup: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:               floatInput(builder, "attn_norm", 8),
		AttentionQ:                  floatInput(builder, "q", 8, 8),
		AttentionK:                  floatInput(builder, "k", 8, 4),
		AttentionV:                  floatInput(builder, "v", 8, 4),
		AttentionOutput:             floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:              floatInput(builder, "q_norm", 4),
		AttentionKNorm:              floatInput(builder, "k_norm", 4),
		FeedForwardNorm:             floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:           floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts:      floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:        floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts:      floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardGateChunkExperts: floatInput(builder, "gate_chexps", 8, 3, 2),
		FeedForwardUpChunkExperts:   floatInput(builder, "up_chexps", 8, 3, 2),
		FeedForwardDownChunkExperts: floatInput(builder, "down_chexps", 3, 8, 2),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 7, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardGateChunkExperts, weights.FeedForwardUpChunkExperts,
		weights.FeedForwardDownChunkExperts,
	)
	feedPatterns(feeds, 31, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyState},
		graphOutputCheck{output: result.Value, tolerance: accuracyState},
	)
}

func TestExecutorLlama4MoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama4", BlockCount: 4, EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 2, ValueLength: 2,
		RopeDimensionCount: 2, RopeFrequencyBase: 10000, RopeFrequencySWA: 10000,
		SlidingWindow: 4, SlidingPattern: 4, NoRopeLayerStep: 4}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 4, SharedExpertFF: 4,
		ExpertWeightsScale: 1, ExpertGatingFunc: 2, MoELayerStep: 4},
	}
	input := floatInput(builder, "input", 4, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:             floatInput(builder, "attn_norm", 4),
		AttentionQ:                floatInput(builder, "attn_q", 4, 4),
		AttentionK:                floatInput(builder, "attn_k", 4, 2),
		AttentionV:                floatInput(builder, "attn_v", 4, 2),
		AttentionOutput:           floatInput(builder, "attn_output", 4, 4),
		AttentionTemperatureScale: floatInput(builder, "attn_temp", 1, 1, 2),
		FeedForwardNorm:           floatInput(builder, "ffn_norm", 4),
		FeedForwardRouter:         floatInput(builder, "router", 4, 4),
		FeedForwardGateExperts:    floatInput(builder, "gate_exps", 4, 4, 4),
		FeedForwardUpExperts:      floatInput(builder, "up_exps", 4, 4, 4),
		FeedForwardDownExperts:    floatInput(builder, "down_exps", 4, 4, 4),
		FeedForwardSharedGate:     floatInput(builder, "shared_gate", 4, 4),
		FeedForwardSharedUp:       floatInput(builder, "shared_up", 4, 4),
		FeedForwardSharedDown:     floatInput(builder, "shared_down", 4, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{8192, 8193}, nil, nil, 3,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardSharedGate, weights.FeedForwardSharedUp,
		weights.FeedForwardSharedDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 29, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 31, 0.03, 1)
	feeds[weights.AttentionTemperatureScale] = reference.Value{
		Shape: weights.AttentionTemperatureScale.Shape, Data: []float32{1.0693147, 1.0693147},
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyFP32Tight},
		graphOutputCheck{output: result.Value, tolerance: accuracyFP32Tight},
	)
}

func TestExecutorMistral3TemperatureMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mistral3", EmbeddingLength: 4, FeedForwardLength: 4,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 2, ValueLength: 2,
		RopeDimensionCount: 2, RopeFrequencyBase: 10000,
		AttentionTempScale: 0.1, AttentionTempFloor: 8}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 4,
		ExpertWeightsScale: 1, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 4, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:             floatInput(builder, "attn_norm", 4),
		AttentionQ:                floatInput(builder, "attn_q", 4, 4),
		AttentionK:                floatInput(builder, "attn_k", 4, 2),
		AttentionV:                floatInput(builder, "attn_v", 4, 2),
		AttentionOutput:           floatInput(builder, "attn_output", 4, 4),
		AttentionTemperatureScale: floatInput(builder, "attn_temp", 1, 1, 2),
		FeedForwardNorm:           floatInput(builder, "ffn_norm", 4),
		FeedForwardRouter:         floatInput(builder, "router", 4, 4),
		FeedForwardGateExperts:    floatInput(builder, "gate_exps", 4, 4, 4),
		FeedForwardUpExperts:      floatInput(builder, "up_exps", 4, 4, 4),
		FeedForwardDownExperts:    floatInput(builder, "down_exps", 4, 4, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{8, 9}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 29, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 31, 0.03, 1)
	feeds[weights.AttentionTemperatureScale] = reference.Value{
		Shape: weights.AttentionTemperatureScale.Shape,
		Data:  []float32{1 + 0.1*float32(math.Log(2)), 1 + 0.1*float32(math.Log(2))},
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyFP32},
		graphOutputCheck{output: result.Value, tolerance: accuracyFP32},
	)
}

func TestExecutorGPTOSSBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "gpt-oss", BlockCount: 2, EmbeddingLength: 4, FeedForwardLength: 4,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 2, ValueLength: 2,
		RopeDimensionCount: 2, RopeFrequencyBase: 10000, RopeFrequencySWA: 2000,
		SlidingWindow: 4, SlidingPattern: 2}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 4,
		ExpertWeightsScale: 1, ExpertGatingFunc: 3},
	}
	input := floatInput(builder, "input", 4, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 4),
		AttentionPostNorm:      floatInput(builder, "post_attn_norm", 4),
		AttentionQ:             floatInput(builder, "attn_q", 4, 4),
		AttentionK:             floatInput(builder, "attn_k", 4, 2),
		AttentionV:             floatInput(builder, "attn_v", 4, 2),
		AttentionOutput:        floatInput(builder, "attn_output", 4, 4),
		AttentionOutputBias:    floatInput(builder, "attn_output_bias", 4),
		AttentionSinks:         floatInput(builder, "attn_sinks", 2),
		FeedForwardRouter:      floatInput(builder, "router", 4, 4),
		FeedForwardRouterBias:  floatInput(builder, "router_bias", 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 4, 4, 4),
		FeedForwardGateBias:    floatInput(builder, "gate_bias", 4, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 4, 4, 4),
		FeedForwardUpBias:      floatInput(builder, "up_bias", 4, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 4, 4, 4),
		FeedForwardDownBias:    floatInput(builder, "down_bias", 4, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 31, 0.03, 0.7,
		weights.AttentionNorm, weights.AttentionPostNorm, weights.AttentionOutputBias,
		weights.AttentionSinks, weights.FeedForwardRouterBias, weights.FeedForwardGateBias,
		weights.FeedForwardUpBias, weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyFP32Tight},
		graphOutputCheck{output: result.Value, tolerance: accuracyFP32Tight},
	)
}

func TestExecutorGLM4MoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "glm4moe", BlockCount: 2,
		EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeSections: [4]int32{1, 1, 0, 0},
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,
		ExpertCount:     4,
		ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 12,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true, ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "attn_post_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 7, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardExpertBias, weights.FeedForwardSharedGate,
		weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyState},
		graphOutputCheck{output: result.Value, tolerance: accuracyState},
	)
}

func TestExecutorNativeQuantizedMoEMatchesReference(t *testing.T) {
	for _, dataType := range []dtype.Type{
		dtype.Q8_0,
		dtype.Q4_0,
		dtype.Q4K,
		dtype.IQ4XS,
		dtype.TQ2_0,
		dtype.MXFP4,
		dtype.Q1_0,
	} {
		t.Run(dataType.String(), func(t *testing.T) {
			testExecutorNativeQuantizedMoE(t, dataType)
		})
	}
}

func testExecutorNativeQuantizedMoE(t *testing.T, dataType dtype.Type) {
	t.Helper()
	traits, ok := dataType.Traits()
	if !ok {
		t.Fatalf("missing traits for %s", dataType)
	}
	width := traits.BlockSize
	inputShape := tensor.MustShape(width, 1)
	routerShape := tensor.MustShape(width, 2)
	wideRouterInputShape := tensor.MustShape(2*width, 1)
	wideRouterShape := tensor.MustShape(2*width, 2)
	gateShape := tensor.MustShape(width, width, 2)
	downShape := tensor.MustShape(width, width, 2)
	inputValue := patternedValue(inputShape, 3, 0.02, 0)
	routerValue := patternedValue(routerShape, 5, 0.01, 0)
	wideRouterInputValue := patternedValue(wideRouterInputShape, 6, 0.01, 0)
	wideRouterValue := patternedValue(wideRouterShape, 8, 0.01, 0)
	selectionBiasValue := reference.Value{Shape: tensor.MustShape(2), Data: []float32{0.2, -0.1}}
	gateValue := patternedValue(gateShape, 7, 0.01, 0)
	upValue := patternedValue(gateShape, 11, 0.01, 0)
	downValue := patternedValue(downShape, 13, 0.01, 0)
	gateUpShape := tensor.MustShape(width, 2*width, 2)
	gateUpData := make([]float32, 4*width*width)
	expertSize := int(width * width)
	for expert := range 2 {
		destination := expert * 2 * expertSize
		copy(gateUpData[destination:destination+expertSize], gateValue.Data[expert*expertSize:(expert+1)*expertSize])
		copy(gateUpData[destination+expertSize:destination+2*expertSize], upValue.Data[expert*expertSize:(expert+1)*expertSize])
	}
	gateUpValue := testcheck.Must(reference.NewValue(gateUpShape, gateUpData))(t)

	quantize := func(value reference.Value) ([]byte, reference.Value) {
		t.Helper()
		storage := testcheck.Must(quant.Quantize(dataType, value.Data))(t)
		dequantized := testcheck.Must(quant.Dequantize(dataType, storage, uint64(len(value.Data))))(t)
		result := testcheck.Must(reference.NewValue(value.Shape, dequantized))(t)
		return storage, result
	}
	gateStorage, gateReference := quantize(gateValue)
	upStorage, upReference := quantize(upValue)
	downStorage, downReference := quantize(downValue)
	gateUpStorage, gateUpReference := quantize(gateUpValue)

	referenceBuilder := tensor.NewBuilder()
	referenceInput := referenceBuilder.Input("input", dtype.F32, inputShape)
	referenceRouter := referenceBuilder.Input("router", dtype.F32, routerShape)
	referenceWideRouterInput := referenceBuilder.Input("wide_router_input", dtype.F32, wideRouterInputShape)
	referenceWideRouter := referenceBuilder.Input("wide_router", dtype.F32, wideRouterShape)
	referenceSelectionBias := floatInput(referenceBuilder, "selection_bias", 2)
	referenceGate := referenceBuilder.Input("gate", dtype.F32, gateShape)
	referenceUp := referenceBuilder.Input("up", dtype.F32, gateShape)
	referenceDown := referenceBuilder.Input("down", dtype.F32, downShape)
	referenceGateUp := referenceBuilder.Input("gate_up", dtype.F32, gateUpShape)
	referenceOutput := referenceBuilder.MoEWithOptions(
		referenceInput, referenceRouter, referenceUp, referenceDown, tensor.MoEOptions{Gate: referenceGate, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})

	referenceFusedOutput := referenceBuilder.MoEWithOptions(
		referenceInput, referenceRouter, referenceGateUp, referenceDown, tensor.MoEOptions{SelectionBias: nil, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, FusedGateUp: true, ExpertIndexDivisor: 1})

	referenceSquaredOutput := referenceBuilder.MoEWithOptions(
		referenceInput, referenceWideRouter, referenceUp, referenceDown, tensor.MoEOptions{RouterInput: referenceWideRouterInput, SelectionBias: referenceSelectionBias, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationReLUSquared, ExpertIndexDivisor: 1})

	want := testcheck.Must(reference.Execute(
		[]*tensor.Tensor{referenceOutput, referenceFusedOutput, referenceSquaredOutput},
		map[*tensor.Tensor]reference.Value{
			referenceInput:           inputValue,
			referenceRouter:          routerValue,
			referenceWideRouterInput: wideRouterInputValue,
			referenceWideRouter:      wideRouterValue,
			referenceSelectionBias:   selectionBiasValue,
			referenceGate:            gateReference,
			referenceUp:              upReference,
			referenceDown:            downReference,
			referenceGateUp:          gateUpReference,
		},
	))(t)

	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, inputShape)
	router := builder.Input("router", dtype.F32, routerShape)
	wideRouterInput := builder.Input("wide_router_input", dtype.F32, wideRouterInputShape)
	wideRouter := builder.Input("wide_router", dtype.F32, wideRouterShape)
	selectionBias := floatInput(builder, "selection_bias", 2)
	gate := builder.Input("gate", dataType, gateShape)
	up := builder.Input("up", dataType, gateShape)
	down := builder.Input("down", dataType, downShape)
	gateUp := builder.Input("gate_up", dataType, gateUpShape)
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	fusedOutput := builder.MoEWithOptions(input, router, gateUp, down, tensor.MoEOptions{SelectionBias: nil, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, FusedGateUp: true, ExpertIndexDivisor: 1})
	squaredOutput := builder.MoEWithOptions(
		input, wideRouter, up, down, tensor.MoEOptions{RouterInput: wideRouterInput, SelectionBias: selectionBias, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationReLUSquared, ExpertIndexDivisor: 1})

	testcheck.NoError(t, builder.Err())

	worker := newFixtureWorker(t)
	deviceFeeds := make(map[*tensor.Tensor]driver.DevicePtr, 4)
	storages := []struct {
		node *tensor.Tensor
		data []byte
	}{{gate, gateStorage}, {up, upStorage}, {down, downStorage}, {gateUp, gateUpStorage}}
	for _, item := range storages {
		deviceFeeds[item.node] = copyFixtureDeviceBytes(t, worker, item.data)
	}
	cuda := newFixtureExecutorWithWorker(t, worker)
	got := testcheck.Must(cuda.executeWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		[]*tensor.Tensor{output, fusedOutput, squaredOutput},
		map[*tensor.Tensor]reference.Value{
			input: inputValue, router: routerValue, wideRouterInput: wideRouterInputValue,
			wideRouter: wideRouterValue, selectionBias: selectionBiasValue,
		},
		deviceFeeds,
	))(t)
	compare(t, got[output].Data, want[referenceOutput].Data, accuracyModel)
	compare(t, got[fusedOutput].Data, want[referenceFusedOutput].Data, accuracyModel)
	compare(t, got[squaredOutput].Data, want[referenceSquaredOutput].Data, accuracyModel)
}

func TestExecutorSigmoidMoEWithSelectionBiasMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 3, 2)
	router := floatInput(builder, "router", 3, 4)
	gate := floatInput(builder, "gate", 3, 5, 4)
	up := floatInput(builder, "up", 3, 5, 4)
	down := floatInput(builder, "down", 5, 3, 4)
	bias := floatInput(builder, "bias", 4)
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: bias, TopK: 2, NormalizeTopKProb: true, Scale: 1.25, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	feeds := map[*tensor.Tensor]reference.Value{
		input:  patternedValue(input.Shape, 3, 0.4, 0),
		router: patternedValue(router.Shape, 5, 0.3, 0),
		gate:   patternedValue(gate.Shape, 7, 0.2, 0),
		up:     patternedValue(up.Shape, 11, 0.2, 0),
		down:   patternedValue(down.Shape, 13, 0.2, 0),
		bias:   patternedValue(bias.Shape, 17, 0.4, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyStateLoose})
}

func TestExecutorMulMatMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	left := floatInput(builder, "left", 5, 3)
	right := floatInput(builder, "right", 5, 4)
	output := builder.MulMat(left, right)
	testcheck.NoError(t, builder.Err())
	leftValue, _ := reference.NewValue(left.Shape, []float32{
		1, 2, 3, 4, 5,
		2, 3, 4, 5, 6,
		3, 4, 5, 6, 7,
	})
	rightValue, _ := reference.NewValue(right.Shape, []float32{
		1, 0, 0, 0, 0,
		0, 1, 0, 0, 0,
		0, 0, 1, 0, 0,
		1, 1, 1, 1, 1,
	})
	feeds := map[*tensor.Tensor]reference.Value{left: leftValue, right: rightValue}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyProjection})
}

func TestExecutorQ8MulMatMatchesDequantizedReference(t *testing.T) {
	leftShape := tensor.MustShape(64, 19)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	storage := testcheck.Must(quant.Quantize(dtype.Q8_0, leftValue.Data))(t)
	dequantized := testcheck.Must(quant.Dequantize(dtype.Q8_0, storage, uint64(len(leftValue.Data))))(t)
	checkResidentMulMat(t, dtype.Q8_0, leftShape, storage, dequantized)
}

// TestExecutorQ6KMulMatMatchesDequantizedReference pins the K-quant
// q8-input path: every column count routes through the q8-input integer
// kernel, prefills wider than one span chunking across launches. Its
// int8 activation quantization carries ~0.5% relative error against the
// dequantized float reference on these 512-wide dots, so the cases hold
// a documented looser absolute bound; the greedy case demands exact
// selection — the serving invariant.
func TestExecutorQ6KMulMatMatchesDequantizedReference(t *testing.T) {
	for _, storageType := range []dtype.Type{dtype.Q4K, dtype.Q5K, dtype.Q6K} {
		t.Run(storageType.String(), func(t *testing.T) {
			leftShape := tensor.MustShape(512, 19)
			leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
			storage := testcheck.Must(quant.Quantize(storageType, leftValue.Data))(t)
			dequantized := testcheck.Must(quant.Dequantize(storageType, storage, uint64(len(leftValue.Data))))(t)
			const inputQuantizedDecodeTolerance = 8e-2
			for _, testCase := range []residentProjectionCase{
				{name: "decode", rightRows: 1, tolerance: inputQuantizedDecodeTolerance},
				// Prefills ride the same int8 activation path as decode:
				// within one span, one column past a span boundary (a
				// partial trailing span), and across several full spans.
				{name: "prefill", rightRows: 3, tolerance: inputQuantizedDecodeTolerance},
				{name: "prefill-span-boundary", rightRows: 9, tolerance: inputQuantizedDecodeTolerance},
				{name: "prefill-spans", rightRows: 20, tolerance: inputQuantizedDecodeTolerance},
				{name: "greedy", rightRows: 1, selectTopK: true, tolerance: accuracyExact},
			} {
				t.Run(testCase.name, func(t *testing.T) {
					rightShape := tensor.MustShape(leftShape.Slice()[0], testCase.rightRows)
					rightValue := patternedValue(rightShape, 7, 0.05, 0.02)
					checkResidentBinaryGraph(
						t, storageType, leftShape, storage, dequantized, rightValue,
						func(builder *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
							output := builder.MulMatWithCompute(left, right, tensor.MulMatComputeNativeTensorCore)
							if testCase.selectTopK {
								return builder.TopK(output, 1)
							}
							return output
						},
						testCase.tolerance,
					)
				})
			}
		})
	}
}

func TestExecutorActivatedGatesMatchReference(t *testing.T) {
	for _, build := range []struct {
		name string
		fn   func(*tensor.Builder, *tensor.Tensor, *tensor.Tensor) *tensor.Tensor
	}{
		{"silu", func(builder *tensor.Builder, gate, up *tensor.Tensor) *tensor.Tensor {
			return builder.SwiGLU(gate, up)
		}},
		{"sigmoid", func(builder *tensor.Builder, gate, up *tensor.Tensor) *tensor.Tensor {
			return builder.Multiply(builder.Sigmoid(gate), up)
		}},
	} {
		t.Run(build.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			gate := floatInput(builder, "gate", 8, 2)
			up := builder.Input("up", dtype.F32, gate.Shape)
			activated := build.fn(builder, gate, up)
			projection := floatInput(builder, "projection", 8, 7)
			output := builder.MulMat(projection, activated)
			feeds := map[*tensor.Tensor]reference.Value{
				gate: patternedValue(gate.Shape, 7, 0.05, -0.1),
				up:   patternedValue(up.Shape, 11, 0.03, 0.02),
				projection: patternedValue(
					projection.Shape, 13, 0.02, -0.03,
				),
			}
			outputs := []*tensor.Tensor{activated, output}
			checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyProjection)...)
		})
	}
}

func TestExecutorSSMConvMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 6, 3, 2)
	weights := floatInput(builder, "weights", 4, 3)
	output := builder.SSMConv(input, weights)
	testcheck.NoError(t, builder.Err())
	inputValue := patternedValue(input.Shape, 7, 0.2, -0.3)
	weightValue := patternedValue(weights.Shape, 11, 0.1, 0.05)
	feeds := map[*tensor.Tensor]reference.Value{
		input:   inputValue,
		weights: weightValue,
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: accuracyProjection})
}
