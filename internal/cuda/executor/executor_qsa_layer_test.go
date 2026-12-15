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
	output := buildTestQSA(builder, cells, 8192, inPlace, slots)
	testcheck.NoError(t, builder.Err())
	return output
}

func buildTestQSA(builder *tensor.Builder, cells []uint32, capacity uint32, inPlace bool, slots uint32) *tensor.Tensor {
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
		resident, stage := pool("resident_", uint64(slots)*tensor.QSABlockCells), pool("stage_", uint64(capacity))
		qsaState.KeyCodes, qsaState.ValueCodes = resident[0], resident[1]
		qsaState.KeyScales, qsaState.ValueScales = resident[2], resident[3]
		qsaState.Stream = &tensor.QSAStream{
			Slots: slots, HostKeyCodes: state[0], HostValueCodes: state[1], HostKeyScales: state[2], HostValueScales: state[3],
			Map:           builder.Input("map", dtype.I32, tensor.MustShape(tensor.QSAStreamSlotArrays*uint64(slots)+uint64(slots%2)+tensor.QSAStreamControlInts)),
			StageKeyCodes: stage[0], StageValueCodes: stage[1], StageKeyScales: stage[2], StageValueScales: stage[3],
			StageTable: builder.Input("stage_table", dtype.I32, state[4].Shape),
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
		node := buildTestQSA(builder, []uint32{0}, capacity, false, slots)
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
