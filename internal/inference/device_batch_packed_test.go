package inference

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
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

func TestDecodeCandidatePairsSplitsPackedRows(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{
		CommonSpec: model.CommonSpec{Architecture: "llama", VocabularySize: 5},
	}}}
	runner = attachFixtureProgram(runner)
	sets := testcheck.Must(runner.decodeCandidatePairs(
		[]float32{3, 2.5, 1, 1.5, 4, 3.5, 0, 0.5}, 2, 2,
	))(t)
	want := [][]LogitCandidate{
		{{ID: 3, Logit: 2.5}, {ID: 1, Logit: 1.5}},
		{{ID: 4, Logit: 3.5}, {ID: 0, Logit: 0.5}},
	}
	if !reflect.DeepEqual(sets, want) {
		t.Fatalf("candidate sets = %v, want %v", sets, want)
	}
}

func TestPlanDeviceCohorts(t *testing.T) {
	const (
		firstTokens    = 5
		firstPosition  = 7
		secondTokens   = 8
		secondPosition = 10
	)
	appends := []deviceBatchAppend{
		{Past: &deviceKVCache{Tokens: firstTokens, Position: firstPosition}, Tokens: []tokenizer.TokenID{1}},
		{Past: &deviceKVCache{Tokens: secondTokens, Position: secondPosition}, Tokens: []tokenizer.TokenID{2}},
		{Past: &deviceKVCache{Tokens: firstTokens, Position: firstPosition}, Tokens: []tokenizer.TokenID{3}},
		{Tokens: []tokenizer.TokenID{4}},
		{Past: &deviceKVCache{Tokens: secondTokens, Position: secondPosition}, Tokens: []tokenizer.TokenID{5}},
		{Past: &deviceKVCache{Tokens: firstTokens, Position: firstPosition}, Tokens: []tokenizer.TokenID{6, 7}},
		{Past: &deviceKVCache{Tokens: firstTokens + 1, Position: firstPosition + 1}, Tokens: []tokenizer.TokenID{8}},
	}
	packed, fallback := planDeviceCohorts(appends)
	wantPacked := [][]int{{0, 2}, {1, 4}}
	wantFallback := []int{3, 5, 6}
	if !reflect.DeepEqual(packed, wantPacked) || !reflect.DeepEqual(fallback, wantFallback) {
		t.Fatalf("cohorts = %v fallback %v, want %v fallback %v", packed, fallback, wantPacked, wantFallback)
	}
}

func TestPackedDeviceCopyAndSplitTokenCache(t *testing.T) {
	const (
		width         = 4
		heads         = 2
		pastTokens    = 3
		nextTokens    = pastTokens + 1
		sequences     = 2
		firstPointer  = driver.DevicePtr(1024)
		secondPointer = driver.DevicePtr(2048)
		packedPointer = driver.DevicePtr(4096)
	)
	baseShape := tensor.MustShape(width, heads, pastTokens)
	copySpec := testcheck.Must(executor.PackedCopy([]executor.DeviceValue{
		{Pointer: firstPointer, Shape: baseShape},
		{Pointer: secondPointer, Shape: baseShape},
	}, dtype.F32))(t)
	wantPackedShape := tensor.MustShape(width, heads, pastTokens, sequences)
	if !copySpec.Shape.Equal(wantPackedShape) || len(copySpec.Segments) != sequences {
		t.Fatalf("packed copy = shape %v segments %d", copySpec.Shape.Slice(), len(copySpec.Segments))
	}
	packed := executor.DeviceValue{
		Pointer: packedPointer, Shape: tensor.MustShape(width, heads, nextTokens, sequences),
	}
	second := testcheck.Must(executor.SplitPackedValue(packed, baseShape, dtype.F32, 1))(t)
	wantShape := tensor.MustShape(width, heads, nextTokens)
	sequenceBytes := testcheck.Must(wantShape.Bytes(dtype.F32))(t)
	wantPointer := packedPointer + driver.DevicePtr(sequenceBytes)
	if !second.Shape.Equal(wantShape) || second.Pointer != wantPointer {
		t.Fatalf("split value = pointer %d shape %v", second.Pointer, second.Shape.Slice())
	}
}

func TestSplitPackedDeviceValueRetainsExplicitSequenceAxis(t *testing.T) {
	const (
		stateWidth    = 2
		heads         = 3
		sequences     = 2
		packedPointer = driver.DevicePtr(8192)
	)
	template := tensor.MustShape(stateWidth, stateWidth, heads, 1)
	packed := executor.DeviceValue{
		Pointer: packedPointer, Shape: tensor.MustShape(stateWidth, stateWidth, heads, sequences),
	}
	second := testcheck.Must(executor.SplitPackedValue(packed, template, dtype.F32, 1))(t)
	sequenceBytes := testcheck.Must(template.Bytes(dtype.F32))(t)
	wantPointer := packedPointer + driver.DevicePtr(sequenceBytes)
	if !second.Shape.Equal(template) || second.Pointer != wantPointer {
		t.Fatalf("split state = pointer %d shape %v", second.Pointer, second.Shape.Slice())
	}
}

func TestPackedDeviceViewRequiresContiguousSequenceSlabs(t *testing.T) {
	const (
		width        = 4
		heads        = 2
		tokens       = 5
		sequences    = 2
		firstPointer = driver.DevicePtr(16384)
	)
	shape := tensor.MustShape(width, heads, tokens)
	strideBytes := testcheck.Must(shape.Bytes(dtype.F32))(t)
	stride := driver.DevicePtr(strideBytes)
	values := []executor.DeviceValue{
		{Pointer: firstPointer, Shape: shape},
		{Pointer: firstPointer + stride, Shape: shape},
	}
	view, ok := executor.PackedView(values, dtype.F32)
	if !ok || view.Pointer != firstPointer ||
		!view.Shape.Equal(tensor.MustShape(width, heads, tokens, sequences)) || view.CapacityBytes != sequences*strideBytes {
		t.Fatalf("contiguous packed view = %+v, available %t", view, ok)
	}
	values[1].CapacityBytes = strideBytes - 1
	if _, ok = executor.PackedView(values, dtype.F32); ok {
		t.Fatal("short slab admitted into a replay")
	}
	values[1].CapacityBytes = strideBytes
	values[1].Pointer++
	if _, ok = executor.PackedView(values, dtype.F32); ok {
		t.Fatal("non-contiguous device values produced a packed view")
	}
}

// TestGreedyFeedbackPreservesExplicitInputs pins that a greedy append feeds its past's device selection as its token
// rows only where that selection is the token it supplies: each append's rows, run on the host over a stub device
// memory that holds each past's pick, equal the explicit lookup of the supplied tokens, the indices its per-layer and
// lexical inputs read, and a step whose selection stands for its tokens keeps the feedback and its replay.
func TestGreedyFeedbackPreservesExplicitInputs(t *testing.T) {
	const (
		width, vocabulary = 32, 8
		selectionBytes    = 4
	)
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama", BlockCount: 1, ContextLength: 16}}
	runner := &Runner{preparedModel: preparedModel{
		spec: spec, weights: model.Weights{Layers: []model.LayerWeights{{}}},
		program: modelrecipe.Plan{Model: fixtureProgram(spec, model.Weights{}).Model, Decode: modelrecipe.DecodePlan{
			Session: modelrecipe.DecodeSessionCapacity,
		}},
	}}
	runner.cacheType = dtype.F32
	plan := deviceOutputPlan{mode: deviceOutputGreedy}
	// The stub device memory: each past's selection is one F32 its pick, a call's pasts' selections side by side.
	memory := make(map[driver.DevicePtr]float32)
	next := driver.DevicePtr(1 << 20)
	fixture := deviceAttentionCacheFixture{KeyWidth: width, ValueWidth: width, Heads: 1, Tokens: 3, KeyPointer: 1 << 10, ValuePointer: 1 << 16}
	pasts := func(picks ...tokenizer.TokenID) []*deviceKVCache {
		result := make([]*deviceKVCache, len(picks))
		for index, pick := range picks {
			past := fixture.cache()
			past.Keys[0].Pointer = fixture.advanced(fixture.KeyPointer, width, fixture.Tokens*uint32(index))
			past.Values[0].Pointer = fixture.advanced(fixture.ValuePointer, width, fixture.Tokens*uint32(index))
			past.storage = &deviceCacheStorage{refs: 1, keys: slices.Clone(past.Keys), values: slices.Clone(past.Values)}
			pointer := next
			next += selectionBytes
			past.Selection, past.Selected = executor.DeviceValue{Pointer: pointer, Shape: tensor.MustShape(1)}, pick
			memory[pointer] = float32(pick)
			result[index] = past
		}
		return result
	}
	appendsOf := func(tokens []tokenizer.TokenID, past []*deviceKVCache) []deviceBatchAppend {
		appends := make([]deviceBatchAppend, len(tokens))
		for index, token := range tokens {
			appends[index] = deviceBatchAppend{Tokens: []tokenizer.TokenID{token}, Past: past[index]}
		}
		return appends
	}
	recurrent := pasts(5)
	recurrent[0].States = []deviceLayerStates{{"conv": {Value: executor.DeviceValue{Pointer: 1 << 24}}}}
	override := appendsOf([]tokenizer.TokenID{4}, pasts(4))
	override[0].Projected = &modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{Embedding: slices.Repeat([]float32{-1}, width)}}}
	table := make([]float32, width*vocabulary)
	for index := range table {
		table[index] = float32(index)
	}
	for _, test := range []struct {
		name     string
		appends  []deviceBatchAppend
		packed   bool
		feedback bool
	}{
		{name: "cached prefix one-token extension", appends: appendsOf([]tokenizer.TokenID{3}, pasts(5))},
		{name: "recurrent one-token tail", appends: appendsOf([]tokenizer.TokenID{2}, recurrent)},
		{name: "step token differs from the pick", appends: appendsOf([]tokenizer.TokenID{6, 1}, pasts(6, 2))},
		{name: "one packed member differs", appends: appendsOf([]tokenizer.TokenID{6, 1}, pasts(6, 2)), packed: true},
		{name: "embedding override", appends: override},
		{name: "matching step", appends: appendsOf([]tokenizer.TokenID{7}, pasts(7)), feedback: true},
		{name: "matching packed step", appends: appendsOf([]tokenizer.TokenID{6, 2}, pasts(6, 2)), packed: true, feedback: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			tokens := make([]uint32, len(test.appends))
			for index, item := range test.appends {
				tokens[index] = uint32(item.Tokens[0])
			}
			// The decision each path makes once: the replay plan's for branches, the packing's for a packed cohort.
			var feedback []executor.DeviceValue
			if test.packed {
				_, selection, owner, err := heldForTest(runner).packDeviceBatchCaches(t.Context(), test.appends, newGreedyFeedback(plan, test.appends))
				testcheck.NoError(t, err)
				if owner != nil {
					t.Fatal("contiguous pasts were copied rather than viewed")
				}
				feedback = []executor.DeviceValue{selection}
			} else {
				appendPlan := runner.cacheAppendPlan(test.appends, plan)
				if single := len(test.appends) == 1; appendPlan.replay != (test.feedback && single) {
					t.Fatalf("replay = %t, want it only where the feedback stands", appendPlan.replay)
				}
				for index := range test.appends {
					feedback = append(feedback, appendPlan.feedback.at(index))
				}
			}
			for _, storage := range []dtype.Type{dtype.F32, dtype.Q8_0} {
				builder := tensor.NewBuilder()
				var bindings tensor.InputBindings[driver.DevicePtr]
				embedding := builder.Input("token_embd", storage, tensor.MustShape(width, vocabulary))
				feeds := map[*tensor.Tensor]reference.Value{embedding: {Shape: embedding.Shape, Data: table}}
				var outputs, explicit []*tensor.Tensor
				// A packed cohort is one branch of every sequence's one token.
				sequences := len(tokens) / len(feedback)
				for index, selection := range feedback {
					prefix := fmt.Sprintf("seq.%d.", index)
					indices := tokens[index*sequences : (index+1)*sequences]
					rows, input, lookup := deviceTokenRows(builder, prefix, embedding, indices, selection, uint64(sequences), &bindings)
					if (input != nil) != test.feedback || (lookup == nil) != test.feedback {
						t.Fatalf("%s rows feed from the selection %t, want %t", storage, input != nil, test.feedback)
					}
					if input != nil {
						read := make([]float32, input.Shape.Dims[0])
						for at := range read {
							read[at] = memory[selection.Pointer+driver.DevicePtr(at*selectionBytes)]
						}
						feeds[input] = reference.Value{Shape: input.Shape, Data: read}
					}
					want := builder.GetRows(embedding, indices)
					if projected := test.appends[index].Projected; projected != nil {
						rows = overrideDeviceRows(builder, prefix, rows, projected.EmbeddingOverrides, sequences, feeds)
						want = overrideDeviceRows(builder, prefix+"want.", want, projected.EmbeddingOverrides, sequences, feeds)
					}
					outputs, explicit = append(outputs, rows), append(explicit, want)
				}
				testcheck.NoError(t, builder.Err())
				if storage != dtype.F32 {
					// The host reference reads no Q8_0 table: its rows take the same gather or lookup as F32's.
					continue
				}
				results := testcheck.Must(reference.Execute(append(slices.Clone(outputs), explicit...), feeds))(t)
				for index := range outputs {
					if got, want := results[outputs[index]].Data, results[explicit[index]].Data; !slices.Equal(got, want) {
						t.Fatalf("%s sequence %d rows = %v, explicit lookup of %v = %v", storage, index, got, tokens, want)
					}
				}
			}
		})
	}
}

func TestPackedCellRowPlan(t *testing.T) {
	r := &Runner{preparedModel: preparedModel{
		vocab: &tokenizer.Vocab{Tokens: make([]tokenizer.Token, 8)},
		spec:  model.Spec{CommonSpec: model.CommonSpec{ContextLength: 128}},
	}}
	r.program.Decode.Session = modelrecipe.DecodeSessionCapacity
	owner := &deviceCacheStorage{refs: 2, cells: &attentionCells{capacity: 128}}
	row := func(base, tokens, position uint32) deviceBatchAppend {
		return deviceBatchAppend{Tokens: []tokenizer.TokenID{3}, Past: &deviceKVCache{
			Tokens: tokens, Position: position, storage: &deviceCacheStorage{refs: 1, cells: &attentionCells{capacity: 64, base: base, parent: owner}},
		}}
	}
	appends := []deviceBatchAppend{row(0, 63, 63), row(64, 5, 9)}
	p := testcheck.Must(r.planCellBatch(appends))(t)
	if p.sharedPools(appends) != owner || !slices.Equal(p.rows.Cells, []uint32{63, 69}) || !slices.Equal(p.positions, []uint32{63, 9}) {
		t.Fatalf("wrong cell and rotary offsets: %+v", p)
	}
	// No executor is present. The append must retain the two views in place.
	stores := testcheck.Must(p.pools(t.Context(), heldForTest(r), appends))(t)
	testcheck.NoError(t, releaseStorages(stores))
	if p.sharedPools(appends) != owner {
		t.Fatal("failed step did not return both views")
	}
	appends[0].Past.Tokens = 64
	grown := testcheck.Must(r.planCellBatch(appends))(t)
	if grown.sharedPools(appends) != nil || grown.capacity != 192 || !slices.Equal(grown.rows.Cells, []uint32{64, 133}) {
		t.Fatalf("append at capacity would overwrite a peer: %+v", grown)
	}
	appends[1].Past.Tokens = 128
	appends[1].Past.storage.cells.capacity = 128
	if _, err := r.planCellBatch(appends); err == nil {
		t.Fatal("accepted an append past a peer's context")
	}
	testcheck.NoError(t, appends[0].Past.Release())
	if owner.holders() != 1 || owner.cells == nil {
		t.Fatal("freeing one row dropped the other")
	}
	testcheck.NoError(t, appends[1].Past.Release())
	if owner.holders() != 0 || owner.cells != nil {
		t.Fatal("last row kept shared pools")
	}
}
