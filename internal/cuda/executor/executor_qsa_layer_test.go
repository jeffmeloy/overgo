package executor

import (
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

const strataRMSEpsilon = float32(1e-6)

// TestQSAWindowStepIsCaptured holds a verify window's QSA step to a captured graph, as verify.cpp record_window
// captures each window: its rows read their staged step records, so its next cells reach no kernel as launch
// arguments, while a step of several tokens over a copy of the fixed state passes its first cell and active blocks as
// launch arguments, which keeps its graph from being captured.
func TestQSAWindowStepIsCaptured(t *testing.T) {
	for _, inPlace := range []bool{false, true} {
		output := qsaTestStep(t, 2, inPlace, false)
		compiled := testcheck.Must(Compile(output))(t)
		runtime := compiled.NewRuntimeAttributes()
		next := output.Attrs.(tensor.QSAAttentionAttributes)
		next.Cells = []uint32{7, 8}
		testcheck.NoError(t, runtime.Set(output, next))
		if runtime.launchArguments == inPlace {
			t.Fatalf("in place %t: the step's next cells reach its kernels as launch arguments: %t", inPlace, runtime.launchArguments)
		}
	}
}

// qsaTestStep builds an ordinary prompt or a captured verification window over whole pages.
func qsaTestStep(t *testing.T, tokens uint64, inPlace, streamed bool) *tensor.Tensor {
	t.Helper()
	builder := tensor.NewBuilder()
	cells := make([]uint32, tokens)
	for i := range cells {
		cells[i] = 5 + uint32(i)
	}
	var slots uint32
	if streamed {
		slots = 1024
	}
	output := buildTestQSA(builder, cells, 8192, inPlace, slots, !inPlace)
	testcheck.NoError(t, builder.Err())
	return output
}

func buildTestQSA(builder *tensor.Builder, cells []uint32, capacity uint32, inPlace bool, slots uint32, bindStage bool) *tensor.Tensor {
	tokens := uint64(len(cells))
	input := func(name string, shape tensor.Shape) *tensor.Tensor { return builder.Input(name, dtype.F32, shape) }
	query := input("query", tensor.MustShape(tensor.QSAHeadWidth, tensor.QSAQueryHeads, tokens))
	key := input("key", tensor.MustShape(tensor.QSAHeadWidth, tensor.QSAKeyValueHeads, tokens))
	value := input("value", tensor.MustShape(tensor.QSAHeadWidth, tensor.QSAKeyValueHeads, tokens))
	indexerKey := input("indexer_key", tensor.MustShape(tensor.QSAIndexerWidth, 1, tokens))
	indexerQuery := input("indexer_query", tensor.MustShape(tensor.QSAIndexerWidth, tensor.QSAIndexerHeads, tokens))
	indexerNorm := input("indexer_norm", tensor.MustShape(tensor.QSAIndexerWidth))
	tail := input("indexer_tail", tensor.MustShape(tensor.QSAIndexerWidth, tensor.QSATailRows))
	spare := input("indexer_spare", tensor.MustShape(tensor.QSAIndexerWidth))
	var state []*tensor.Tensor
	for _, shape := range qsaStateShapes(uint64(capacity)) {
		state = append(state, builder.Input(shape.name, shape.kind, shape.shape))
	}
	qsaState := tensor.QSAState{
		KeyCodes: state[0], ValueCodes: state[1], KeyScales: state[2], ValueScales: state[3], PageTable: state[4],
		IndexerPooled: state[5], BlockPosition: state[6], Positions: state[7], RopeCos: state[8], RopeSin: state[9],
	}
	if slots > 0 {
		pool := func(prefix string, cells uint64) []*tensor.Tensor {
			var inputs []*tensor.Tensor
			for _, part := range qsaStateShapes(cells)[:4] {
				inputs = append(inputs, builder.Input(prefix+part.name, part.kind, part.shape))
			}
			return inputs
		}
		resident := pool("resident_", uint64(slots)*tensor.QSABlockCells)
		qsaState.KeyCodes, qsaState.ValueCodes = resident[0], resident[1]
		qsaState.KeyScales, qsaState.ValueScales = resident[2], resident[3]
		qsaState.Stream = &tensor.QSAStream{
			Slots: slots, HostKeyCodes: state[0], HostValueCodes: state[1], HostKeyScales: state[2], HostValueScales: state[3],
			Map: builder.Input("map", dtype.I32, tensor.MustShape(tensor.QSAStreamSlotArrays*uint64(slots)+uint64(slots%2)+tensor.QSAStreamControlInts)),
		}
		if bindStage {
			stage := pool("stage_", uint64(capacity))
			stream := qsaState.Stream
			stream.StageKeyCodes, stream.StageValueCodes = stage[0], stage[1]
			stream.StageKeyScales, stream.StageValueScales = stage[2], stage[3]
			stream.StageTable = builder.Input("stage_table", dtype.I32, state[4].Shape)
		}
	}
	attributes := tensor.QSAAttentionAttributes{Cells: cells, Capacity: capacity, Epsilon: strataRMSEpsilon}
	if inPlace {
		snapshot := input("indexer_snapshot", tail.Shape)
		return builder.QSAAttentionInPlace(query, key, value, indexerKey, indexerQuery, indexerNorm, tail, spare, snapshot,
			qsaState, attributes)
	}
	return builder.QSAAttention(query, key, value, indexerKey, indexerQuery, indexerNorm, tail, spare, qsaState, attributes)
}

// TestQSAScratchFollowsLiveBuffers checks the high water mark across selection and attention.
func TestQSAScratchFollowsLiveBuffers(t *testing.T) {
	const width = tensor.QSABudget + tensor.QSATailRows
	// At this capacity one score row exactly fills one query's output.
	// A page more would overwrite the fixed state after the last output.
	const fit = (tensor.QSAHeadWidth*tensor.QSAQueryHeads - tensor.QSAPooledSpare) * tensor.QSABlockCells
	for _, tc := range []struct {
		rows, scored int64
		inPlace      bool
	}{
		{1, 1, false}, {2, 2, false}, {256, 256, false}, {257, 256, false}, {3000, 256, false}, {8192, 256, false},
		{1, 1, true}, {8, 8, true}, {257, 257, true},
	} {
		cells := make([]uint32, tc.rows)
		for i := range cells {
			cells[i] = uint32(i)
		}
		// The larger context makes the scores exceed even the decode partials.
		for _, capacity := range []uint32{8192, fit, fit + tensor.QSABlockCells, 1 << 18, 1 << 20} {
			b := tensor.NewBuilder()
			node := buildTestQSA(b, cells, capacity, tc.inPlace, 0, false)
			testcheck.NoError(t, b.Err())
			graph := testcheck.Must(Compile(node))(t)
			layout := testcheck.Must(qsaScratchLayout(node))(t)
			ids := alignQSAScratch(uint64(tc.rows * width * i32Bytes))
			offset := ids
			scores := tc.scored * (int64(capacity)/tensor.QSABlockCells + tensor.QSAPooledSpare)
			var partials int64
			if tc.inPlace || tc.rows == 1 {
				partials = tc.rows * strataAttentionScratchFloats(width, tensor.QSAQueryHeads)
			} else if scores <= tc.rows*tensor.QSAQueryHeads*tensor.QSAHeadWidth {
				offset, scores = 0, 0
			}
			want := ids + alignQSAScratch(uint64(max(scores, partials)*f32Bytes))
			if layout.scores != offset || layout.total != want {
				t.Errorf("%d rows, in place %t, capacity %d: score offset %d, total %d, want %d and %d",
					tc.rows, tc.inPlace, capacity, layout.scores, layout.total, offset, want)
			}
			if graph.attentionScoreBytes != want {
				t.Errorf("%d rows: compiled graph reserved %d bytes, want %d", tc.rows, graph.attentionScoreBytes, want)
			}
			if tc.rows >= 3000 {
				t.Logf("%d rows, %d cells: %d bytes of scratch, score offset %d", tc.rows, capacity, layout.total, layout.scores)
			}
		}
	}
}

// TestQSAPrefixSkipsOnlyUnusedScores counts the launches for a prompt over the same graph at different offsets.
// Complete identity batches share one launch. Mixed batches still need scores.
func TestQSAPrefixSkipsOnlyUnusedScores(t *testing.T) {
	for _, streamed := range []bool{false, true} {
		for _, tc := range []struct {
			tokens            uint64
			batches, fromZero int
		}{
			{256, 1, 0}, {257, 2, 0}, {512, 2, 0}, {2051, 9, 0}, {2052, 9, 1}, {3000, 12, 4},
		} {
			tokens := tc.tokens
			node := qsaTestStep(t, tokens, false, streamed)
			graph := testcheck.Must(Compile(node))(t)
			next := node.Attrs.(tensor.QSAAttentionAttributes)
			next.Cells = make([]uint32, tokens)
			for _, offset := range []struct {
				first  uint32
				scored int
			}{
				{0, tc.fromZero}, {1539, max(0, tc.batches-2)}, {1795, tc.batches - 1}, {1796, tc.batches}, {2048, tc.batches},
			} {
				for i := range next.Cells {
					next.Cells[i] = offset.first + uint32(i)
				}
				override := graph.NewRuntimeAttributes()
				testcheck.NoError(t, override.Set(node, next))
				trace := probeAttention(t, graph, node, next)
				want := map[kernelFunctionID]int{
					kernelStrataBlockScoresTc: offset.scored, kernelStrataBlockScoresTail: offset.scored,
					kernelStrataBlockTopkReg: min(tc.batches, offset.scored+1), kernelStrataPromptAttnI8: 1,
					kernelStrataNativeIndexerAppendBlocks: 1, kernelStrataNativeIndexerAppendTail: 1,
				}
				if streamed {
					want[kernelStrataPrefillKvAppendQ8] = 1
					if offset.first != 0 {
						want[kernelCopyF32] = 6 // Fixed tail and spare, then four host pools.
					}
				} else {
					want[kernelStrataKvAppendQ8Steps] = 1
				}
				for id, count := range want {
					if trace[kernelFunctionNames[id]] != count {
						t.Errorf("streamed %t, cells %d..%d: want %d of %s, got %v", streamed, offset.first,
							next.Cells[len(next.Cells)-1], count, kernelFunctionNames[id], trace)
					}
				}
			}
		}
	}
}

// TestQSAStreamWindowFitsSlots checks that captured windows stay safe at later positions.
// Two disjoint selections at held lengths 8191 and 8192 can name 513 pages each.
// A one-cell tail and a two-cell threshold block can raise a row to 514 pages.
func TestQSAStreamWindowFitsSlots(t *testing.T) {
	// A graph built for two selected rows has no fallback pool. A shorter
	// prefix would need that missing pool. Reject it before running any node.
	b := tensor.NewBuilder()
	node := buildTestQSA(b, []uint32{6500, 6501}, 8192, false, 1541, false)
	testcheck.NoError(t, b.Err())
	replay := testcheck.Must(Compile(node))(t).NewRuntimeAttributes()
	next := node.Attrs.(tensor.QSAAttentionAttributes)
	next.Cells = []uint32{6504, 6505}
	testcheck.NoError(t, replay.Set(node, next))
	next.Cells = []uint32{0, 1}
	if replay.Set(node, next) == nil {
		t.Fatal("replay admitted a prefix that needs unbound staging")
	}

	const capacity = 65536
	for _, tc := range []struct {
		rows, slots, batches int
	}{
		{1, 1024, 1}, {2, 1024, 2}, {8, 1024, 8}, {5, 1028, 3}, {8, 8192, 1}, {16, 8192, 2},
	} {
		b := tensor.NewBuilder()
		cells := make([]uint32, tc.rows)
		for i := range cells {
			cells[i] = uint32(i)
		}
		node := buildTestQSA(b, cells, capacity, tc.rows > 1, uint32(tc.slots), false)
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		next := node.Attrs.(tensor.QSAAttentionAttributes)
		next.Cells = cells
		for _, end := range []int{tc.rows, capacity} {
			for i := range cells {
				cells[i] = uint32(end - tc.rows + i)
			}
			override := graph.NewRuntimeAttributes()
			testcheck.NoError(t, override.Set(node, next))
			trace := probeAttention(t, graph, node, next)
			if override.launchArguments || trace[kernelFunctionNames[kernelStrataBlockScoresMulti]]+trace[kernelFunctionNames[kernelStrataBlockScores]] != 1 ||
				trace[kernelFunctionNames[kernelStrataBlockTopkReg]] != 1 {
				t.Errorf("%+v ending at %d lost captured selection: %v", tc, end, trace)
			}
			for _, id := range []kernelFunctionID{kernelStrataKvStreamResolve, kernelStrataKvStreamCopy, kernelStrataAttnChunkQ8, kernelStrataAttnMerge} {
				if trace[kernelFunctionNames[id]] != tc.batches {
					t.Errorf("%+v ending at %d: want %d of %s, got %v", tc, end, tc.batches, kernelFunctionNames[id], trace)
				}
			}
		}
	}
}

// qsaStateShape is one state tensor's name, type and shape, in tensor.QSAState's order (the operation's inputs from
// its key codes).
type qsaStateShape struct {
	name  string
	kind  dtype.Type
	shape tensor.Shape
}

func qsaStateShapes(capacity uint64) []qsaStateShape {
	pages := capacity / tensor.QSABlockCells
	return []qsaStateShape{
		{"key_codes", dtype.I8, tensor.MustShape(tensor.QSAHeadWidth, tensor.QSAKeyValueHeads*capacity)},
		{"value_codes", dtype.I8, tensor.MustShape(tensor.QSAHeadWidth, tensor.QSAKeyValueHeads*capacity)},
		{"key_scales", dtype.F16, tensor.MustShape(tensor.QSAHeadWidth/tensor.QSAScaleGroup, tensor.QSAKeyValueHeads*capacity)},
		{"value_scales", dtype.F16, tensor.MustShape(tensor.QSAHeadWidth/tensor.QSAScaleGroup, tensor.QSAKeyValueHeads*capacity)},
		{"page_table", dtype.I32, tensor.MustShape(pages)},
		{"indexer_pooled", dtype.F32, tensor.MustShape(tensor.QSAIndexerWidth, pages+tensor.QSAPooledSpare)},
		{"block_position", dtype.I32, tensor.MustShape(1)},
		{"positions", dtype.I32, tensor.MustShape(tensor.QSAPositionAxes, capacity)},
		{"rope_cos", dtype.F32, tensor.MustShape(tensor.QSARotated/2, capacity)},
		{"rope_sin", dtype.F32, tensor.MustShape(tensor.QSARotated/2, capacity)},
	}
}

// TestQSAStreamMapAlignsCounters checks both routes to the CUDA resolve.
// Its three 64-bit counters follow four control words.
func TestQSAStreamMapAlignsCounters(t *testing.T) {
	const base = driver.DevicePtr(4096)
	const capacity = 8192
	for _, slots := range []uint32{1024, 1025, 1541, 1542} {
		builder := tensor.NewBuilder()
		node := buildTestQSA(builder, []uint32{0}, capacity, false, slots, true)
		testcheck.NoError(t, builder.Err())
		prompt := qsaStreamMap(node, 1, base, capacity)
		round := strataRoundStreamMap(StrataRoundQSAState{PageTable: 1, StreamMap: base, MaxCells: capacity}, int64(slots))
		end := base + driver.DevicePtr(node.Inputs[qsaInputStreamMap].Shape.Dims[0]*4)
		if prompt != round || prompt.ctl%8 != 0 || prompt.ctl < prompt.missSlot+driver.DevicePtr(slots)*4 ||
			prompt.ctl+tensor.QSAStreamControlInts*4 != end {
			t.Errorf("%d slots: prompt %+v round %+v, map ends at %d", slots, prompt, round, end)
		}
	}
}
