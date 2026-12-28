package inference

import (
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/planner"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestBranchAppendProtectsSharedPrefixes exercises admission and reservation
// without device allocations. The model replay exercises the same path with cells.
func TestBranchAppendProtectsSharedPrefixes(t *testing.T) {
	r := heldForTest(&Runner{})
	compiled := &executor.CompiledGraph{}
	plan := deviceCacheTargetPlan{}
	extend := func(past *deviceKVCache) *deviceKVCache {
		t.Helper()
		graph := deviceBatchGraph{pastTokens: past.Tokens, tokenCount: 1}
		_, storages, err := r.prepareDeviceCacheTargets(t.Context(), compiled, compiled.NewDeviceInputs(),
			[]deviceBatchGraph{graph}, []deviceBatchAppend{{Past: past}}, []deviceCacheTargetPlan{plan})
		testcheck.NoError(t, err)
		return &deviceKVCache{Tokens: past.Tokens + 1, storage: storages[0]}
	}
	base := &deviceKVCache{Tokens: 3, storage: &deviceCacheStorage{refs: 1}}
	branch := extend(base)
	if branch.storage != base.storage || r.reusableDeviceCacheStorage(branch, plan) != base.storage {
		t.Fatal("next decode would copy a live shorter prefix")
	}
	decode := extend(branch)
	if decode.storage != base.storage || r.reusableDeviceCacheStorage(branch, plan) != nil || r.reusableDeviceCacheStorage(base, plan) != nil {
		t.Fatal("append must preserve the longest live reader")
	}
	testcheck.NoError(t, decode.Release())
	testcheck.NoError(t, branch.Release())
	if r.reusableDeviceCacheStorage(base, plan) != base.storage {
		t.Fatal("released branches kept the prefix pinned")
	}
	branch = extend(base)
	if !branch.storage.retain() {
		t.Fatal("expected a live storage")
	}
	r.promptCaches = []*cachedPrompt{{Device: branch, Boundaries: []*deviceKVCache{base}}}
	if r.reusableDeviceCacheStorage(branch, plan) != nil {
		t.Fatal("counting the same prompt twice hid an unknown reader")
	}
	testcheck.NoError(t, branch.storage.release())
	if r.reusableDeviceCacheStorage(branch, plan) != base.storage || r.reusableDeviceCacheStorage(base, plan) != nil {
		t.Fatal("a known prompt boundary was treated as longer than its own suffix")
	}
	testcheck.NoError(t, branch.Release())
	testcheck.NoError(t, base.Release())
}

func TestDecodeStateOutputsDoNotRetainLayerHistories(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1024, 1))
	firstHistory := builder.Scale(input, 2)
	firstState := builder.GroupSlice(firstHistory, 0, 1, 1, 1)
	secondHistory := builder.Scale(builder.Scale(firstHistory, 3), 4)
	secondState := builder.GroupSlice(secondHistory, 0, 1, 1, 1)
	logits := builder.Scale(secondHistory, 5)
	outputs := decodeGraphOutputs(deviceBatchGraph{
		logits: logits, keys: []*tensor.Tensor{firstState, secondState},
		values: []*tensor.Tensor{firstState, secondState}, states: make([]deviceGraphStates, 2),
	}, deviceOutputPlan{mode: deviceOutputLogits})
	if len(outputs) != 3 {
		t.Fatalf("decode outputs duplicated or omitted: %d", len(outputs))
	}
	contract := testcheck.Must(tensor.CompileOutputTargetContract(logits))(t)
	retained := make(map[*tensor.Tensor]struct{}, len(outputs))
	for _, output := range outputs {
		retained[output] = struct{}{}
	}
	plan := testcheck.Must(planner.BuildReleasing(outputs, contract.Alignment, nil, retained, nil))(t)
	historyBytes := testcheck.Must(firstHistory.Shape.Bytes(dtype.F32))(t)
	stateBytes := testcheck.Must(firstState.Shape.Bytes(dtype.F32))(t)
	if limit := 2*historyBytes + 2*stateBytes; plan.ArenaSize > limit {
		t.Fatalf("state collection retains full histories: arena=%d, live working-set bound=%d", plan.ArenaSize, limit)
	}
}

func TestParameterizedDecodeCapacityStaysWithinPageClass(t *testing.T) {
	const (
		contextTokens = uint32(16)
	)
	spec := model.Spec{CommonSpec: model.CommonSpec{
		Architecture: "llama", BlockCount: 1, ContextLength: contextTokens,
	}}
	runner := &Runner{preparedModel: preparedModel{
		spec: spec,
		program: modelrecipe.Plan{Model: fixtureProgram(spec, model.Weights{}).Model, Decode: modelrecipe.DecodePlan{
			Session: modelrecipe.DecodeSessionCapacity,
		}},
	}}
	appendFor := func(tokens uint32) []deviceBatchAppend {
		return []deviceBatchAppend{{
			Tokens: []tokenizer.TokenID{1},
			Past: &deviceKVCache{
				storage: &deviceCacheStorage{refs: 1}, Tokens: tokens,
				Selection: executor.DeviceValue{Pointer: driver.DevicePtr(1)}, Selected: 1,
			},
		}}
	}
	plan := deviceOutputPlan{mode: deviceOutputGreedy}
	if got := runner.cacheAppendPlan(appendFor(2), plan); !got.replay ||
		got.CapacityTokens != cachePageCapacity(3, contextTokens, modelrecipe.DecodeSessionCapacity) {
		t.Fatalf("within-page capacity = %d/%t", got.CapacityTokens, got.replay)
	}
	if got := runner.cacheAppendPlan(appendFor(4), plan); !got.replay ||
		got.CapacityTokens != cachePageCapacity(5, contextTokens, modelrecipe.DecodeSessionCapacity) {
		t.Fatalf("boundary capacity = %d/%t", got.CapacityTokens, got.replay)
	}
	if got := runner.cacheAppendPlan(appendFor(2), deviceOutputPlan{}); !got.replay ||
		got.CapacityTokens != cachePageCapacity(3, contextTokens, modelrecipe.DecodeSessionCapacity) {
		t.Fatalf("buffered decode capacity = %d/%t", got.CapacityTokens, got.replay)
	}
	// Two pasts that append into the same target page can sit on pages of
	// different capacity: 4 tokens on a 4-token page and 6 on an 8-token
	// page both append into 8. The derivation reports the source page so
	// the session identity keeps them apart (the BBH chat fault: a session
	// compiled over a 512-token page served a 256-token past).
	on := runner.cacheAppendPlan(appendFor(4), plan)
	onBand, onBandSource, ok := on.CapacityTokens, on.SourceCapacityTokens, on.replay
	if !ok || onBand != 8 || onBandSource != 4 {
		t.Fatalf("on-band past = capacity %d source %d ok %t, want 8/4", onBand, onBandSource, ok)
	}
	past := runner.cacheAppendPlan(appendFor(6), plan)
	beyond, beyondSource, ok := past.CapacityTokens, past.SourceCapacityTokens, past.replay
	if !ok || beyond != 8 || beyondSource != 8 {
		t.Fatalf("beyond-band past = capacity %d source %d ok %t, want 8/8", beyond, beyondSource, ok)
	}
	var adapters [32]byte
	compiledBeyond := decodeSessionIdentity{capacity: beyond, source: beyondSource, branches: 1, tokenCount: 1, output: plan, adapters: adapters}
	if compiledBeyond.matches(onBand, onBandSource, 1, plan, false, adapters) {
		t.Fatal("a session compiled over the larger page matched the on-band past")
	}
	if !compiledBeyond.matches(beyond, beyondSource, 1, plan, false, adapters) {
		t.Fatal("the session does not match its own past class")
	}
	if compiledBeyond.matches(contextTokens, beyondSource, 1, plan, false, adapters) {
		t.Fatal("a different target capacity matched")
	}
	if compiledBeyond.matches(beyond, beyondSource, 1, plan, true, adapters) {
		t.Fatal("a session compiled without block selection matched a step that selects blocks")
	}
	runner.cellLayers = []bool{true}
	for _, pair := range []struct {
		a, b   uint32
		replay bool
	}{{5, 7, true}, {7, 5, true}, {4, 6, false}, {5, 8, false}} {
		got := runner.cacheAppendPlan(append(appendFor(pair.a), appendFor(pair.b)...), plan)
		if got.replay != pair.replay {
			t.Fatalf("cell pasts %d/%d replay=%t want %t", pair.a, pair.b, got.replay, pair.replay)
		}
	}
	mixed := append(appendFor(5), appendFor(7)...)
	mixed[1].Projected = &modelapi.ProjectedInputs{}
	if runner.cacheAppendPlan(mixed, deviceOutputPlan{}).replay {
		t.Fatal("replayed a projected input on the second branch")
	}
	runner.cellLayers = nil
	multiple := appendFor(2)
	multiple[0].Tokens = []tokenizer.TokenID{1, 2}
	if got := runner.cacheAppendPlan(multiple, deviceOutputPlan{}); got.CapacityTokens != 4 || got.replay {
		t.Fatalf("multi-token append must reuse storage without replay: %+v", got)
	}
}

// TestFlashNextDecodeReplaysItsStepInputs pins that a plan with a lexical
// table and block-sparse attention takes the capacity replay, and that its
// compiled step finds the per-step values a replay must write: the block
// selection's and the sparse attention's first query.
func TestFlashNextDecodeReplaysItsStepInputs(t *testing.T) {
	t.Parallel()
	const (
		pastTokens = uint32(7)
		blocks     = uint32(2)
		budget     = uint32(4)
		ratio      = uint32(2)
		width      = uint64(2)
		context    = uint32(16)
		embedding  = uint32(4)
		values     = uint32(3)
		streams    = uint32(4)
		ngram      = uint32(3)
		kernel     = uint32(4)
	)
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen4exp", BlockCount: 1, ContextLength: context, EmbeddingLength: embedding, VocabularySize: 1},
		AttentionSpec: model.AttentionSpec{KeyLength: uint32(width), ValueLength: values, HeadCountKV: 1}}
	spec.RecurrentLayers, spec.CompressRatios = []bool{false}, []uint32{ratio}
	spec.IndexerKeyLength, spec.IndexerTopK, spec.HyperConnectionCount = uint32(width), budget, streams
	spec.NGram = &model.NGramSpec{Size: ngram, ConvKernel: kernel}
	runner := fixtureRunner(spec, model.Weights{Layers: []model.LayerWeights{{}}})
	runner.program.Decode.Session = modelrecipe.DecodeSessionCapacity
	appends := []deviceBatchAppend{{Tokens: []tokenizer.TokenID{0}, Past: &deviceKVCache{
		storage: &deviceCacheStorage{refs: 1}, Tokens: pastTokens,
		Selection: executor.DeviceValue{Pointer: driver.DevicePtr(1)},
	}}}
	if got := runner.cacheAppendPlan(appends, deviceOutputPlan{mode: deviceOutputGreedy}); !got.replay {
		t.Fatalf("a lexical block-sparse decode step was refused replay: %+v", got)
	}
	if !runner.program.Model.SelectsAttentionBlocks(pastTokens+1) || runner.program.Model.SelectsAttentionBlocks(budget) {
		t.Fatal("the block-sparse plan does not select blocks past its budget alone")
	}

	builder := tensor.NewBuilder()
	builder.SetCacheAppendPlan(tensor.CacheAppendPlan{ActiveTokens: pastTokens, CapacityTokens: blocks * budget})
	scores := builder.Input("scores", dtype.F32, tensor.MustShape(uint64(blocks*budget/ratio), 1))
	selected := builder.BlockTopK(scores, budget, ratio, pastTokens, blocks*budget)
	query := builder.Input("query", dtype.F32, tensor.MustShape(width, 1, 1))
	cache := builder.Input("cache", dtype.F32, tensor.MustShape(width, 1, uint64(blocks*budget)))
	attention := builder.SparseAttentionWithOffset(query, cache, cache, selected, 1, true, pastTokens)
	testcheck.NoError(t, builder.Err())
	compiled := testcheck.Must(executor.Compile(attention))(t)
	program := testcheck.Must(compileDecodeSessionPlan(
		compiled, []deviceBatchGraph{{logits: attention, tokenInput: scores}}, []deviceCacheTargetPlan{{}},
		decodeSessionIdentity{capacity: blocks * budget, branches: 1, tokenCount: 1, blockSelection: true},
	))(t)
	next := pastTokens - 1
	testcheck.NoError(t, program.updateBranch(0, []uint32{0}, next, next))
	refreshed := map[tensor.Op]uint32{}
	for _, slot := range program.dynamic {
		if slot.kind == decodeDynamicQueryStart {
			refreshed[slot.node.Op] = *slot.queryStart
		}
	}
	if refreshed[tensor.OpTopK] != next || refreshed[tensor.OpSparseAttention] != next || len(refreshed) != 2 {
		t.Fatalf("first queries after the update = %v, want the block selection and the sparse attention at %d", refreshed, next)
	}
}

// TestParameterizedDecodeRefreshesPerLayerRows pins that a replay looks the
// per-layer embeddings up by the step's token, as it does the token embedding:
// left at the first step's rows, every later token of a per-layer-embedding
// model would read the wrong row.
func TestParameterizedDecodeRefreshesPerLayerRows(t *testing.T) {
	builder := tensor.NewBuilder()
	table := builder.Input("table", dtype.F32, tensor.MustShape(2, 4))
	perLayerTable := builder.Input("per_layer_table", dtype.F32, tensor.MustShape(2, 4))
	tokenRows := builder.GetRows(table, []uint32{1})
	perLayerRows := builder.GetRows(perLayerTable, []uint32{1})
	logits := builder.Add(tokenRows, perLayerRows)
	testcheck.NoError(t, builder.Err())
	compiled, err := executor.Compile(logits)
	testcheck.NoError(t, err)
	program := testcheck.Must(compileDecodeSessionPlan(
		compiled,
		[]deviceBatchGraph{{logits: logits, tokenInput: tokenRows, perLayerRows: perLayerRows}},
		[]deviceCacheTargetPlan{{}},
		decodeSessionIdentity{capacity: 8, branches: 1, tokenCount: 1},
	))(t)
	if err = program.updateBranch(0, []uint32{3}, 5, 5); err != nil {
		t.Fatal(err)
	}
	refreshed := 0
	for _, slot := range program.dynamic {
		if slot.kind != decodeDynamicTokenRows {
			continue
		}
		rows := slot.value.(*tensor.GetRowsAttributes).Rows
		if len(rows) != 1 || rows[0] != 3 {
			t.Fatalf("token-row slot of %s holds %v after the update, want [3]", slot.node.Name, rows)
		}
		refreshed++
	}
	if refreshed != 2 {
		t.Fatalf("%d token-row slots refresh per step, want the token and per-layer lookups", refreshed)
	}
	// A projected step supplies its own main embedding. Its auxiliary
	// gather must keep the padding ID even when a new token is supplied.
	media := testcheck.Must(compileDecodeSessionPlan(
		compiled,
		[]deviceBatchGraph{{logits: logits, tokenInput: tokenRows, perLayerRows: perLayerRows}},
		[]deviceCacheTargetPlan{{}},
		decodeSessionIdentity{capacity: 8, branches: 1, tokenCount: 1, ownRow: true},
	))(t)
	testcheck.NoError(t, media.updateBranch(0, []uint32{3}, 5, 5))
	for _, slot := range media.dynamic {
		if slot.node == perLayerRows {
			t.Fatal("a projected replay would overwrite the padding row")
		}
	}
}

func TestParameterizedDecodeAttributesCoverDynamicNodes(t *testing.T) {
	const (
		activeTokens   = uint32(2)
		capacityTokens = uint32(4)
	)
	builder := tensor.NewBuilder()
	builder.SetCacheAppendPlan(tensor.CacheAppendPlan{
		ActiveTokens: activeTokens, CapacityTokens: capacityTokens,
	})
	cache := builder.Input("cache", dtype.F32, tensor.MustShape(2, 1, uint64(capacityTokens)))
	appendValue := builder.Input("append", dtype.F32, tensor.MustShape(2, 1, 1))
	key := builder.AppendCache(cache, appendValue, 2)
	table := builder.Input("table", dtype.F32, tensor.MustShape(2, 4))
	tokenRows := builder.GetRows(table, []uint32{1})
	query := builder.Reshape(tokenRows, 2, 1, 1)
	query = builder.RoPEWithOptions(query, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: []uint32{activeTokens}, RotaryDimensions: 2, FrequencyBase: 10_000, FrequencyScale: 1})
	output := builder.AttentionWithOptions(query, key, key, tensor.AttentionOptions{Scale: 1, Causal: true, QueryStart: activeTokens})
	testcheck.NoError(t, builder.Err())
	compiled, err := executor.Compile(output, key)
	testcheck.NoError(t, err)
	program := testcheck.Must(compileDecodeSessionPlan(
		compiled,
		[]deviceBatchGraph{{
			logits: output, tokenInput: tokenRows,
			keys: []*tensor.Tensor{key}, values: []*tensor.Tensor{key},
			states:      []deviceGraphStates{nil},
			cacheInputs: []layerGraphCacheInputs{{key: cache, value: cache}},
		}},
		[]deviceCacheTargetPlan{{}},
		decodeSessionIdentity{
			capacity: capacityTokens,
			branches: 1, tokenCount: 1,
		},
	))(t)
	rows := []uint32{2}
	if err = program.updateBranch(0, rows, 3, 3); err != nil {
		t.Fatal(err)
	}
	var updateErr error
	allocations := testing.AllocsPerRun(100, func() {
		updateErr = program.updateBranch(0, rows, 3, 3)
	})
	if updateErr != nil {
		t.Fatal(updateErr)
	}
	if allocations != 0 {
		t.Fatalf("decode attribute update allocations = %g", allocations)
	}

	// Binding a past whose page is smaller than the page the session was
	// compiled to read refuses: the append copy would otherwise read the
	// compiled extent off the end of the page (the BBH chat fault).
	session := &deviceDecodeSession{
		execution: &executor.IndexedGraph{Graph: compiled, Inputs: compiled.NewDeviceInputs()},
		program:   program,
	}
	needed, ok, err := compiled.InputBytes(program.branches[0].cacheInputs[0].key.slot)
	testcheck.NoError(t, err)
	if !ok || needed != 2*1*uint64(capacityTokens)*4 {
		t.Fatalf("compiled cache input bytes = %d/%t", needed, ok)
	}
	pastFor := func(capacityBytes uint64) []deviceBatchAppend {
		value := executor.DeviceValue{Pointer: driver.DevicePtr(1), CapacityBytes: capacityBytes}
		return []deviceBatchAppend{{
			Tokens: []tokenizer.TokenID{1},
			Past: &deviceKVCache{
				Keys: []executor.DeviceValue{value}, Values: []executor.DeviceValue{value},
				States: []deviceLayerStates{nil}, Selection: value,
			},
		}}
	}
	if err := bindParameterizedDecodeInputs(session, pastFor(needed/2), nil); err == nil {
		t.Fatal("a past page half the compiled extent was bound")
	}
	if err := bindParameterizedDecodeInputs(session, pastFor(needed), nil); err != nil {
		t.Fatalf("a past page of the compiled extent was refused: %v", err)
	}
}

// TestQSAPrefillBufferAccounting checks the new device bytes of a prompt
// separately from the mapped host pages and the cells already held at open.
func TestQSAPrefillBufferAccounting(t *testing.T) {
	const capacity = 2*qsaRingCells + tensor.QSABlockCells
	r := heldForTest(&Runner{})
	r.spec.ContextLength = capacity
	r.qsaLayers = []bool{true, false, true}
	plan := deviceCacheTargetPlan{qsaCapacity: capacity}
	layout := newQSACellLayout(capacity, r.qsaSlots(capacity), 2)
	if layout.hostTotal == 0 || testcheck.Must(executor.AllocatedBytes(layout.total))(t) == layout.total {
		t.Fatal("fixture needs mapped host pages and a fixed allocation below its size class")
	}
	if got := testcheck.Must(r.sequenceCacheBytes(capacity))(t); got != layout.total {
		t.Fatalf("sequence took %d bytes, want the fixed allocation of %d", got, layout.total)
	}
	if fit := testcheck.Must(r.usableContext(layout.total))(t); fit != capacity {
		t.Fatalf("exact fit admitted %d of %d tokens", fit, capacity)
	}
	if fit := testcheck.Must(r.usableContext(layout.total - 1))(t); fit != qsaRingCells {
		t.Fatalf("one byte short admitted %d tokens, want the resident prefix", fit)
	}

	graph := deviceBatchGraph{qsaInputs: make([][]*tensor.Tensor, len(r.qsaLayers))}
	build := func(stage bool) {
		builder := tensor.NewBuilder()
		for i, prefix := range []string{"first.", "", "last."} {
			if r.qsaLayers[i] {
				_, graph.qsaInputs[i] = qsaStateInputs(builder, func(s string) string { return prefix + s }, capacity, r.qsaSlots(capacity), stage)
			}
		}
		testcheck.NoError(t, builder.Err())
		if stage {
			graph.qsaStageCapacity = capacity
		}
	}
	check := func(past *deviceKVCache, want uint64) {
		t.Helper()
		buffers := testcheck.Must(r.prefillBuffers(plan, past, &graph))(t)
		if !slices.EqualFunc(buffers.Inputs, graph.qsaInputs, slices.Equal[[]*tensor.Tensor]) {
			t.Fatal("prefill lost the per-layer input views")
		}
		if got := testcheck.Must(buffers.AllocatedBytes())(t); got != want || len(buffers.Classed) != 0 {
			t.Fatalf("prefill took %d bytes, want %d fixed bytes", got, want)
		}
	}
	build(false)
	check(nil, layout.total+qsaRopeBytes(capacity))
	build(true)
	stage := qsaStageBytes(capacity)
	check(nil, layout.total+qsaRopeBytes(capacity)+stage)
	r.qsaRope = &qsaRope{rows: capacity}
	past := &deviceKVCache{Tokens: qsaRingCells, storage: &deviceCacheStorage{refs: 1, qsa: &qsaCells{capacity: capacity}}}
	check(past, stage)
	r.qsaStage = &qsaStage{capacity: capacity - tensor.QSABlockCells}
	check(past, stage)
	r.qsaStage.capacity = capacity
	check(past, 0)

	r.qsaSession = &qsaCells{capacity: capacity, session: true}
	check(nil, layout.total)
	r.qsaStreamed = true
	check(nil, 0)
	r.qsaSession.holders.Store(1)
	check(nil, layout.total)
	past.storage.refs = 2
	past.storage.qsa = r.qsaSession
	check(past, 0)
	// A longer cached suffix must survive the fork.
	r.promptCaches = []*cachedPrompt{{Device: &deviceKVCache{Tokens: past.Tokens + 1, storage: past.storage}}}
	check(past, layout.total)
	if r.qsaSession.holders.Load() != 1 || past.storage.holders() != 2 {
		t.Fatal("admission claimed a buffer")
	}
}

// TestQSAPrefillStageBoundary checks a resumed read on either side of a
// single resolve. An extra slot can avoid allocating the whole stage.
func TestQSAPrefillStageBoundary(t *testing.T) {
	const capacity, first, rows = 2 * qsaRingCells, qsaRingCells + 1, 8
	limit := rows * uint32(tensor.QSASelectionPages(int64(tensor.QSASelectionWidth(capacity))))
	price := func(slots, prefix uint32, kept bool) uint64 {
		t.Helper()
		r := heldForTest(&Runner{})
		r.spec.ContextLength = capacity
		r.qsaRing = slots * tensor.QSABlockCells
		r.qsaLayers = []bool{true, true}
		r.qsaRope = &qsaRope{rows: capacity}
		if kept {
			r.qsaStage = &qsaStage{capacity: capacity}
		}
		// Two live holders force a fresh target for this continuation.
		source := &qsaCells{capacity: capacity, slots: r.qsaSlots(capacity)}
		var past *deviceKVCache
		if prefix != 0 {
			past = &deviceKVCache{Tokens: prefix, storage: &deviceCacheStorage{refs: 2, qsa: source}}
		}
		graph := deviceBatchGraph{pastTokens: prefix, tokenCount: rows}
		if tensor.QSAStreamNeedsStage(prefix, rows, source.slots) {
			graph.qsaStageCapacity = capacity
		}
		buffers := testcheck.Must(r.prefillBuffers(deviceCacheTargetPlan{qsaCapacity: capacity}, past, &graph))(t)
		return testcheck.Must(buffers.AllocatedBytes())(t)
	}
	before, after := price(limit-1, first, false), price(limit, first, false)
	heldBefore, heldAfter := price(limit-1, first, true), price(limit, first, true)
	if before <= after || heldBefore >= heldAfter || before-heldBefore != qsaStageBytes(capacity) || after != heldAfter {
		t.Fatalf("at %d slots the new device bytes changed from %d to %d, with stage held from %d to %d", limit, before, after, heldBefore, heldAfter)
	}
	// At full residency the stream map and per-layer tables disappear.
	const full = capacity / tensor.QSABlockCells
	if price(full, first, false) >= price(full-1, first, false) {
		t.Fatal("the last page did not retire streaming metadata")
	}
	for _, slots := range []uint32{full - 1, full} {
		r := heldForTest(&Runner{})
		r.qsaRing = slots * tensor.QSABlockCells
		r.qsaLayers = []bool{true, true}
		cold, warm := price(slots, 0, false), price(slots, 0, true)
		var stage uint64
		if slots < full {
			stage = qsaStageBytes(capacity)
		}
		if warm != r.qsaCellBytes(capacity) || cold != warm+stage {
			t.Fatalf("ring %d: cold %d warm %d, want %d for staging", r.qsaRing, cold, warm, stage)
		}
	}
}

// TestCellPrefillBufferAccounting keeps ordinary cell storage in its size
// class while the per-layer page tables and pools are bound as views.
func TestCellPrefillBufferAccounting(t *testing.T) {
	const capacity = 1 << 16
	r := heldForTest(cardlessGemma4Runner(t, capacity))
	testcheck.NoError(t, r.ServeProjections(t.Context(), NativeProjections))
	if !slices.Equal(r.cellLayers, []bool{true, true}) {
		t.Fatalf("expected a sliding and a global cell layer, got %v", r.cellLayers)
	}
	builder := tensor.NewBuilder()
	graph := deviceBatchGraph{cellInputs: make([][]*tensor.Tensor, len(r.cellLayers))}
	for layer, prefix := range []string{"sliding.", "global."} {
		heads, width, _ := r.layerProgram(layer).AttentionCells()
		pages, _ := r.cellPoolPages(layer, capacity)
		_, graph.cellInputs[layer] = cellStateInputs(builder, func(s string) string { return prefix + s }, heads, width, capacity, pages*tensor.CellPageCells)
	}
	testcheck.NoError(t, builder.Err())
	plan := deviceCacheTargetPlan{cellCapacity: capacity}
	want := testcheck.Must(executor.AllocatedBytes(r.attentionCellBytes(capacity)))(t)
	prefix := &deviceKVCache{Tokens: 1, storage: &deviceCacheStorage{refs: 1, cells: &attentionCells{capacity: capacity}}}
	for _, past := range []*deviceKVCache{nil, prefix} {
		buffers := testcheck.Must(r.prefillBuffers(plan, past, &graph))(t)
		if len(buffers.Fixed) != 0 || !slices.EqualFunc(buffers.Inputs, graph.cellInputs, slices.Equal[[]*tensor.Tensor]) {
			t.Fatal("ordinary cells lost their class or input views")
		}
		if got := testcheck.Must(buffers.AllocatedBytes())(t); (past == nil && got != want) || (past != nil && got != 0) {
			t.Fatalf("ordinary cells took %d bytes with prefix %t, new storage costs %d", got, past != nil, want)
		}
	}
}

// TestQSAStageReservation checks the fallback's charge against the actual
// aligned layout, independent of the number of layers and resident slots.
func TestQSAStageReservation(t *testing.T) {
	for _, capacity := range []uint32{qsaRingCells + tensor.QSABlockCells, 2 * qsaRingCells, 240000} {
		for _, ring := range []uint32{4096, qsaRingCells} {
			var r Runner
			r.qsaRing = ring
			layout := newQSACellLayout(capacity, r.qsaSlots(capacity), 3)
			if size := qsaStageBytes(capacity); size != layout.hostLayer+layout.table || size == layout.hostTotal+layout.table {
				t.Errorf("capacity %d ring %d: charged %d B for a single %d B pool and %d B identity table", capacity, ring, size, layout.hostLayer, layout.table)
			}
		}
	}
}

// TestQSAResidencyByPhaseBudget checks both sides of the last safe verify
// window, the measured ring, and the separate fully resident alternative.
func TestQSAResidencyByPhaseBudget(t *testing.T) {
	const capacity, layers = 2 * qsaRingCells, 3
	const page = tensor.QSABlockCells
	const minimum = max(strataRoundMaxTokens, tensor.GatedDeltaWindowTokens) * (tensor.QSABudget/page + 2)
	const target = qsaRingCells / page
	cost := func(slots uint32) uint64 {
		return newQSACellLayout(capacity, slots, layers).total + qsaStageBytes(capacity)
	}
	host := newQSACellLayout(capacity, target, layers).hostTotal
	resident := newQSACellLayout(capacity, 0, layers).total
	for _, trial := range []struct {
		device, pinned uint64
		want           uint32
	}{
		{cost(target), host, qsaRingCells},
		{cost(target) - 1, host, (target - 1) * page},
		{cost(minimum), host, minimum * page},
		{cost(minimum) - 1, host, 0},
		{cost(minimum), host - 1, 0},
		{resident, host - 1, capacity},
		{resident - 1, host - 1, 0},
		{resident, host, qsaRingCells},
		{0, host, 0},
	} {
		got, err := qsaSessionRing(capacity, layers, trial.device, trial.pinned)
		if got != trial.want || (err != nil) != (trial.want == 0) {
			t.Fatalf("budget %+v: chose %d cells: %v", trial, got, err)
		}
	}
	// A one-layer stream's stage alone holds a full copy. A resident
	// session fits where even the smallest legal stream does not.
	small := newQSACellLayout(capacity, 0, 1).total
	if got := testcheck.Must(qsaSessionRing(capacity, 1, small, host))(t); got != capacity {
		t.Fatalf("missed the resident boundary at %d, got %d", capacity, got)
	}
	for _, cells := range []uint32{0, capacity + 1, 1 << 31} {
		if _, err := qsaSessionRing(cells, layers, resident, host); err == nil {
			t.Fatalf("accepted invalid capacity %d", cells)
		}
	}
}
