package executor

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

const topKPairWidth = 2

const (
	// sparseAttentionGroupedThreads and sparseAttentionGroupedPairs mirror the
	// grouped kernel's block width and the (head, channel) outputs each of its
	// threads accumulates.
	sparseAttentionGroupedThreads = uint32(256)
	sparseAttentionGroupedPairs   = uint32(16)
	// sparseAttentionGroupedSharedLimit is the shared memory a launch takes
	// without the dynamic opt-in.
	sparseAttentionGroupedSharedLimit = uint64(48 << 10)
	// sparseAttentionGroupedMaxTile bounds the slots a tile stages.
	sparseAttentionGroupedMaxTile = uint32(64)
	// sparseAttentionGroupedHeadWords: a head's maximum and sum.
	sparseAttentionGroupedHeadWords = uint64(2)
	// sparseAttentionGroupedWideRows: a step whose query rows across the
	// key/value heads reach this many fills the card with whole head groups;
	// a shorter step, a decode step, gives each query head a block of its own.
	sparseAttentionGroupedWideRows = uint32(256)
)

const (
	// gatedDeltaNetWarpWidth, gatedDeltaNetRowColumns and gatedDeltaNetBlockRows
	// mirror the row kernel: a warp a state row, a lane at most 8 of the
	// row's columns in registers, 4 rows a block.
	gatedDeltaNetWarpWidth  = uint32(32)
	gatedDeltaNetRowColumns = uint32(8)
	gatedDeltaNetBlockRows  = uint32(4)
	// gatedDeltaNetKeyheadSize, Columns and Groups mirror the key-head kernel: a 128-wide state, a block
	// 32 value columns of every value head of a key head in 4 row groups. It reads a step of at least
	// gatedDeltaNetKeyheadTokens tokens, a prompt's; a decode step's single token spreads wider as rows.
	gatedDeltaNetKeyheadSize    = uint32(128)
	gatedDeltaNetKeyheadColumns = uint32(32)
	gatedDeltaNetKeyheadGroups  = uint32(4)
	gatedDeltaNetKeyheadTokens  = uint32(16)
)

// gatedDeltaNetKeyheadKernels are the key-head kernels for one value head a key head, then two, three and four.
var gatedDeltaNetKeyheadKernels = [...]kernelFunctionID{
	kernelGatedDeltaNetKeyhead1F32, kernelGatedDeltaNetKeyhead2F32, kernelGatedDeltaNetKeyhead3F32, kernelGatedDeltaNetKeyhead4F32,
}

const (
	// topKBlockThreads mirrors the block-per-row selection's block width.
	topKBlockThreads = uint32(256)
	// topKBlockKeyBytes: a candidate's 64-bit ordering key in shared memory.
	topKBlockKeyBytes = uint32(8)
	// topKBlockMaxCapacity bounds the selected keys a block sorts in shared
	// memory; a larger selection keeps the one-thread kernel.
	topKBlockMaxCapacity = uint32(4096)
)

// topKBlockCapacity reports the keys the block-per-row selection sorts for
// k selected, the power of two at or above k, or false past the bound.
func topKBlockCapacity(k uint32) (uint32, bool) {
	capacity := uint32(tensor.SingletonExtent)
	for capacity < k && capacity < topKBlockMaxCapacity {
		capacity *= tensor.PairedExtent
	}
	return capacity, k <= capacity
}

const (
	// sparseAttentionMMAWidth, sparseAttentionMMARows, sparseAttentionMMACells
	// and sparseAttentionMMAThreads mirror the tensor-core kernel: 256-channel
	// heads, at most 16 query heads a block, 32 slots a chunk, 4 warps.
	sparseAttentionMMAWidth   = uint32(256)
	sparseAttentionMMARows    = uint32(16)
	sparseAttentionMMACells   = uint32(32)
	sparseAttentionMMAThreads = uint32(128)
	// sparseAttentionMMARowPad: the row padding of its query and score
	// tiles, in floats.
	sparseAttentionMMARowPad = uint32(4)
	// sparseAttentionMMARowWords: a row's maximum, sum and rescale.
	sparseAttentionMMARowWords = uint32(3)
	// sparseAttentionMMASharedBytes: the query and score tiles, the rows'
	// words and the chunk's slot rows; the keys and values go from the cache
	// to the lanes' fragments.
	sparseAttentionMMASharedBytes = 4 * (sparseAttentionMMARows*(sparseAttentionMMAWidth+sparseAttentionMMARowPad) +
		sparseAttentionMMARows*(sparseAttentionMMACells+sparseAttentionMMARowPad) +
		sparseAttentionMMARowWords*sparseAttentionMMARows + sparseAttentionMMACells)
)

// mmaSparseAttention reports whether a step's selected attention runs on
// tensor cores: 256-channel keys and values, at most 16 query heads a
// key/value head, and a prompt wide enough to fill the card with blocks.
func mmaSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens uint32) bool {
	return keyWidth == sparseAttentionMMAWidth && valueWidth == sparseAttentionMMAWidth && keyValueHeads > 0 &&
		queryHeads%keyValueHeads == 0 && queryHeads/keyValueHeads <= sparseAttentionMMARows &&
		queryTokens*keyValueHeads >= sparseAttentionGroupedWideRows
}

const (
	// sparseAttentionSplitThreads, sparseAttentionSplitLanes, sparseAttentionSplitHeads and
	// sparseAttentionSplitKeyLanes mirror the split kernel: 8 warps of 32 lanes, at most
	// 16 query heads a key/value head, at most 8 key channels a lane.
	sparseAttentionSplitThreads  = uint32(256)
	sparseAttentionSplitLanes    = uint32(32)
	sparseAttentionSplitHeads    = uint32(16)
	sparseAttentionSplitKeyLanes = uint32(8)
	// sparseAttentionSplitBlocks is the blocks a step's spans aim to give the
	// card, about two a multiprocessor; a span holds at least
	// sparseAttentionSplitMinSpan slots, a warp's four, and at most
	// sparseAttentionSplitMaxSpan, which bounds the block's scores.
	sparseAttentionSplitBlocks  = uint32(256)
	sparseAttentionSplitMinSpan = uint32(32)
	sparseAttentionSplitMaxSpan = uint32(256)
)

// sparseAttentionSplit sizes a split sparse attention launch: the selected
// slots a block scores, the spans they split into, and the block's shared
// memory, its query heads' queries, their scores and the span's rows.
type sparseAttentionSplit struct {
	span, splits, sharedBytes uint32
}

// splitSparseAttention reports the split kernel's geometry for a step too
// narrow for tensor cores, a decode step's: spans that give the step about
// sparseAttentionSplitBlocks blocks, each of sparseAttentionSplitMinSpan to
// sparseAttentionSplitMaxSpan slots; false where a key/value head's query
// heads or a width exceed the kernel's.
func splitSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens, selected uint32) (sparseAttentionSplit, bool) {
	if keyWidth == 0 || valueWidth == 0 || keyValueHeads == 0 || queryTokens == 0 || selected == 0 || queryHeads%keyValueHeads != 0 ||
		queryHeads/keyValueHeads > sparseAttentionSplitHeads || keyWidth > sparseAttentionSplitKeyLanes*sparseAttentionSplitLanes ||
		valueWidth > sparseAttentionSplitThreads {
		return sparseAttentionSplit{}, false
	}
	rows := queryTokens * keyValueHeads
	splits := max(1, (sparseAttentionSplitBlocks+rows-1)/rows)
	span := min(max(sparseAttentionSplitMinSpan, (selected+splits-1)/splits), sparseAttentionSplitMaxSpan)
	group := queryHeads / keyValueHeads
	words := group*keyWidth + group*span + span
	return sparseAttentionSplit{span: span, splits: (selected + span - 1) / span, sharedBytes: words * uint32(f32ScalarBytes())}, true
}

// The inputs of a selected attention node: its queries, keys, values and
// selected slots.
const (
	sparseAttentionQuery = iota
	sparseAttentionKey
	sparseAttentionValue
	sparseAttentionIndices
)

// sparseAttentionTokenAxis is the queries' token axis, after their channels
// and heads.
const sparseAttentionTokenAxis = 2

// sparseAttentionBinding binds the selected reads to their packing or split layout. Each invocation
// supplies the selection and first query in device memory.
type sparseAttentionBinding struct {
	mma     bool
	split   sparseAttentionSplit
	grouped sparseAttentionGrouped
	scores  uint64
}

func bindSparseAttention(node *tensor.Tensor) sparseAttentionBinding {
	query, key := node.Inputs[sparseAttentionQuery].Shape, node.Inputs[sparseAttentionKey].Shape
	value, indices := node.Inputs[sparseAttentionValue].Shape, node.Inputs[sparseAttentionIndices].Shape
	keyWidth, valueWidth := uint32(query.Dims[0]), uint32(value.Dims[0])
	queryHeads, keyValueHeads := uint32(query.Dims[1]), uint32(key.Dims[1])
	queryTokens, selected := uint32(query.Dims[sparseAttentionTokenAxis]), uint32(indices.Dims[0])
	if mmaSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens) {
		// A cache token's FP16 key and value rows, of one width, take one f32 a channel.
		return sparseAttentionBinding{mma: true, scores: key.Dims[sparseAttentionTokenAxis] * key.Dims[1] * query.Dims[0] * f32ScalarBytes()}
	}
	if split, ok := splitSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens, selected); ok {
		rows := uint64(queryTokens) * uint64(queryHeads)
		return sparseAttentionBinding{split: split, scores: splitScoreBytes(rows, uint64(valueWidth), split.splits)}
	}
	grouped, _ := groupedSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens)
	return sparseAttentionBinding{grouped: grouped}
}

// sparseAttentionGrouped sizes a grouped sparse attention launch: the query
// heads a block takes, the selected slots each tile stages, and the shared
// memory the block holds.
type sparseAttentionGrouped struct {
	chunkHeads, tile, sharedBytes uint32
}

// groupedSparseAttention reports the grouped kernel's geometry, the widest
// head chunk whose tile of at least one slot fits the shared memory, or false
// when one head's outputs exceed a block's accumulators or one head and one
// slot exceed the shared memory, where the per-channel kernel serves.
func groupedSparseAttention(keyWidth, valueWidth, queryHeads, keyValueHeads, queryTokens uint32) (sparseAttentionGrouped, bool) {
	if keyWidth == 0 || valueWidth == 0 || keyValueHeads == 0 || queryHeads%keyValueHeads != 0 {
		return sparseAttentionGrouped{}, false
	}
	group := queryHeads / keyValueHeads
	chunkHeads := min(group, sparseAttentionGroupedThreads*sparseAttentionGroupedPairs/valueWidth)
	if queryTokens*keyValueHeads < sparseAttentionGroupedWideRows {
		chunkHeads = min(chunkHeads, tensor.SingletonExtent)
	}
	for ; chunkHeads > 0; chunkHeads-- {
		for tile := sparseAttentionGroupedMaxTile; tile > 0; tile /= tensor.PairedExtent {
			heads, slots := uint64(chunkHeads), uint64(tile)
			words := heads*uint64(keyWidth) + slots*uint64(keyWidth+1) + slots*uint64(valueWidth) +
				heads*slots + sparseAttentionGroupedHeadWords*heads + slots
			if bytes := words * f32ScalarBytes(); bytes <= sparseAttentionGroupedSharedLimit {
				return sparseAttentionGrouped{chunkHeads: chunkHeads, tile: tile, sharedBytes: uint32(bytes)}, true
			}
		}
	}
	return sparseAttentionGrouped{}, false
}

func launchRecurrentSelection(
	state *device.State,
	functions functionSet,
	blas *blasState,
	_ *q8InputState,
	node *tensor.Tensor,
	runtimeAttributes tensor.Attributes,
	pointers launchPointerFrame,
) error {
	output := pointers.output()
	switch node.Op {
	case tensor.OpGatedDeltaConv:
		return launchGatedDeltaConv(state, functions, node, pointers)
	case tensor.OpGatedDeltaGates:
		return launchGatedDeltaGates(state, functions, node, pointers)
	case tensor.OpGatedDeltaWindowConv:
		return launchGatedDeltaWindowConv(state, functions, node, pointers)
	case tensor.OpGatedDeltaWindowStep:
		return launchGatedDeltaWindowStep(state, functions, node, pointers)
	case tensor.OpGatedDeltaCommit:
		return launchGatedDeltaCommit(state, functions, node, pointers)
	case tensor.OpCopyIndexed:
		return launchCopyIndexed(state, functions, node, pointers)
	case tensor.OpSSMConv:
		count := shapeCount32(node.Shape)
		window := uint32(node.Inputs[0].Shape.Dims[0])
		channels, tokens := uint32(node.Shape.Dims[0]), uint32(node.Shape.Dims[1])
		input := pointers.input(0)
		weights := pointers.input(1)
		return launch1DABI(
			state, functions[kernelSsmConvF32], count,
			&input, &weights, &output, &window, &channels, &tokens, &count,
		)
	case tensor.OpSSMScan:
		stateDimensions := shapeDimensions32(node.Inputs[0].Shape)
		stateWidth, dimension, heads, sequences := stateDimensions[0], stateDimensions[1], stateDimensions[2], stateDimensions[3]
		tokens := uint32(node.Inputs[1].Shape.Dims[2])
		groups := uint32(node.Inputs[4].Shape.Dims[1])
		if uint64(heads)*uint64(sequences) > uint64(^uint32(0)) {
			return errors.New("SSMScan launch count exceeds uint32")
		}
		aWidth := uint32(node.Inputs[3].Shape.Dims[0])
		inputState := pointers.input(0)
		x := pointers.input(1)
		dt := pointers.input(2)
		a := pointers.input(3)
		beta := pointers.input(4)
		c := pointers.input(5)
		return launch1DABI(
			state, functions[kernelSsmScanF32], heads*sequences,
			&inputState, &x, &dt, &a, &beta, &c, &output, &stateWidth, &dimension,
			&heads, &tokens, &sequences, &groups, &aWidth,
		)
	case tensor.OpGatedDeltaNet:
		attributes := node.Attrs.(tensor.GatedDeltaNetAttributes)
		if attributes.Chunked {
			return launchDeltaChunk(state, functions, blas, node, pointers)
		}
		valueDimensions := shapeDimensions32(node.Inputs[2].Shape)
		valueWidth, heads, steps, sequences := valueDimensions[0], valueDimensions[1], valueDimensions[2], valueDimensions[3]
		keyWidth, tokens := uint32(node.Inputs[0].Shape.Dims[0]), uint32(node.Inputs[0].Shape.Dims[2])
		updates := steps / tokens
		qHeads, kHeads := uint32(node.Inputs[0].Shape.Dims[1]), uint32(node.Inputs[1].Shape.Dims[1])
		gateWidth := uint32(node.Inputs[3].Shape.Dims[0])
		if uint64(heads)*uint64(sequences) > uint64(^uint32(0)) {
			return errors.New("GatedDeltaNet launch count exceeds uint32")
		}
		count := heads * sequences
		repeatInterleave := kernelBool(attributes.RepeatInterleave)
		query := pointers.input(0)
		key := pointers.input(1)
		value := pointers.input(2)
		gate := pointers.input(3)
		beta := pointers.input(4)
		stateInput := pointers.input(5)
		single := updates == 1 && keyWidth == valueWidth
		if perKey := heads / max(kHeads, 1); single && perKey >= 1 && perKey <= uint32(len(gatedDeltaNetKeyheadKernels)) && keyWidth == gatedDeltaNetKeyheadSize &&
			gateWidth == 1 && qHeads == kHeads && heads%kHeads == 0 && tokens >= gatedDeltaNetKeyheadTokens {
			return launchGridABI(
				state, functions[gatedDeltaNetKeyheadKernels[perKey-1]],
				driver.Dim3{X: kHeads * (keyWidth / gatedDeltaNetKeyheadColumns) * sequences, Y: 1, Z: 1},
				driver.Dim3{X: gatedDeltaNetKeyheadColumns, Y: gatedDeltaNetKeyheadGroups, Z: 1},
				&query, &key, &value, &gate, &beta, &stateInput, &output,
				&kHeads, &heads, &tokens, &sequences, &repeatInterleave,
			)
		}
		// Grid Y counts blocks of value rows. The general kernel strides
		// over any remaining rows beyond CUDA's grid Y limit.
		grid := driver.Dim3{X: count, Y: min((valueWidth-1)/gatedDeltaNetBlockRows+1, math.MaxUint16), Z: 1}
		block := driver.Dim3{X: gatedDeltaNetBlockRows * gatedDeltaNetWarpWidth, Y: 1, Z: 1}
		if single && keyWidth <= gatedDeltaNetRowColumns*gatedDeltaNetWarpWidth {
			return launchGridABI(
				state, functions[kernelGatedDeltaNetRowsF32], grid, block,
				&query, &key, &value, &gate, &beta, &stateInput, &output,
				&keyWidth, &qHeads, &kHeads, &heads, &tokens, &sequences, &gateWidth, &repeatInterleave,
			)
		}
		return launchGridABI(
			state, functions[kernelGatedDeltaNetF32], grid, block,
			&query, &key, &value, &gate, &beta, &stateInput, &output,
			&keyWidth, &valueWidth, &updates, &qHeads, &kHeads, &heads, &tokens, &sequences, &gateWidth, &repeatInterleave,
		)
	case tensor.OpGatedLinearAttention:
		keyDimensions := shapeDimensions32(node.Inputs[0].Shape)
		width, keyHeads, tokens, sequences := keyDimensions[0], keyDimensions[1], keyDimensions[2], keyDimensions[3]
		heads := uint32(node.Inputs[2].Shape.Dims[1])
		if uint64(heads)*uint64(sequences) > uint64(^uint32(0)) {
			return errors.New("GatedLinearAttention launch count exceeds uint32")
		}
		key := pointers.input(0)
		value := pointers.input(1)
		receptance := pointers.input(2)
		decay := pointers.input(3)
		inputState := pointers.input(4)
		scale := node.Attrs.(tensor.GatedLinearAttentionAttributes).Scale
		return launch1DABI(
			state, functions[kernelGatedLinearAttentionF32], heads*sequences,
			&key, &value, &receptance, &decay, &inputState, &output,
			&width, &keyHeads, &heads, &tokens, &sequences, &scale,
		)
	case tensor.OpWKV6:
		dimensions := shapeDimensions32(node.Inputs[0].Shape)
		width, heads, tokens, sequences := dimensions[0], dimensions[1], dimensions[2], dimensions[3]
		if uint64(heads)*uint64(sequences) > uint64(^uint32(0)) {
			return errors.New("WKV6 launch count exceeds uint32")
		}
		key := pointers.input(0)
		value := pointers.input(1)
		receptance := pointers.input(2)
		first := pointers.input(3)
		decay := pointers.input(4)
		inputState := pointers.input(5)
		return launch1DABI(
			state, functions[kernelRwkv6F32], heads*sequences,
			&key, &value, &receptance, &first, &decay, &inputState, &output,
			&width, &heads, &tokens, &sequences,
		)
	case tensor.OpSumRows:
		width := uint32(node.Inputs[0].Shape.Dims[0])
		elements, err := node.Inputs[0].Shape.Elements()
		if err != nil || elements/uint64(width) > uint64(^uint32(0)) {
			return errors.Join(err, errors.New("SumRows row count exceeds uint32"))
		}
		rows := uint32(elements / uint64(width))
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelSumRowsF32], rows, &input, &output, &width, &rows)
	case tensor.OpFWHT:
		width, rows := rowWords(node.Inputs[0].Shape)
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelFwhtF32], rows, &input, &output, &width, &rows)
	case tensor.OpTopK:
		attributes := runtimeAttributes.(tensor.TopKAttributes)
		if attributes.K == 0 {
			return errors.New("invalid TopK attributes")
		}
		width, rows := rowWords(node.Inputs[0].Shape)
		input := pointers.input(0)
		k := attributes.K
		if k == 1 && attributes.BlockSize == 0 {
			// A row takes a block of argmaxThreads (ARGMAX_THREADS): a verify span's few wide rows took 248 us each on 256.
			return launchGridABI(
				state, functions[kernelArgmaxF32],
				kernel.Grid1D(int(rows)),
				driver.Dim3{X: argmaxThreads, Y: 1, Z: 1},
				&input, &output, &width, &rows,
			)
		}
		// A block selection reads its first query from the device, so a replay follows the step.
		blockSize, queryStart, outputWidth := attributes.BlockSize, pointers.attribute, uint32(node.Shape.Dims[0])
		if blockSize != 0 && queryStart == 0 {
			return errors.New("block selection first-query storage is unavailable")
		}
		if capacity, ok := topKBlockCapacity(k); ok && rows > 0 {
			return launchGridSharedABI(
				state, functions[kernelTopKBlockF32],
				driver.Dim3{X: rows, Y: 1, Z: 1}, driver.Dim3{X: topKBlockThreads, Y: 1, Z: 1}, capacity*topKBlockKeyBytes,
				&input, &output, &width, &k, &rows, &blockSize, &queryStart, &outputWidth, &capacity,
			)
		}
		return launch1DABI(state, functions[kernelTopKF32], rows, &input, &output, &width, &k, &rows, &blockSize, &queryStart, &outputWidth)
	case tensor.OpTopKPairs:
		attributes := node.Attrs.(tensor.TopKAttributes)
		if attributes.K == 0 {
			return errors.New("invalid TopKPairs attributes")
		}
		chunks := uint32(node.Inputs[0].Shape.Dims[2])
		outputElements, err := node.Shape.Elements()
		if err != nil || outputElements%(uint64(attributes.K)*topKPairWidth) != 0 {
			return errors.Join(err, errors.New("TopKPairs output dimensions are invalid"))
		}
		rows := uint32(outputElements / (uint64(attributes.K) * topKPairWidth))
		input := pointers.input(0)
		k := attributes.K
		candidates := k * chunks
		return launchGridABI(
			state, functions[kernelTopKPairsF32],
			kernel.Grid1D(int(rows)), kernel.DefaultBlock1D(),
			&input, &output, &candidates, &k, &rows,
		)
	case tensor.OpTopKPartials:
		attributes := node.Attrs.(tensor.TopKAttributes)
		if attributes.K == 0 || attributes.Chunk == 0 {
			return errors.New("invalid TopKPartials attributes")
		}
		width, rows := rowWords(node.Inputs[0].Shape)
		chunks := uint32(node.Shape.Dims[2])
		if uint64(chunks)*uint64(rows) > uint64(^uint32(0)) {
			return errors.New("TopKPartials launch count exceeds uint32")
		}
		input := pointers.input(0)
		k, chunk := attributes.K, attributes.Chunk
		return launchGridABI(
			state, functions[kernelTopKPartialsF32],
			kernel.Grid1D(int(chunks*rows)),
			kernel.WarpBlock1D(),
			&input, &output, &width, &k, &chunk, &chunks, &rows,
		)
	case tensor.OpGatherLast:
		inputNode, indicesNode := node.Inputs[0], node.Inputs[1]
		inputRows := uint32(inputNode.Shape.Dims[inputNode.Shape.Rank-1])
		inputElements, err := inputNode.Shape.Elements()
		if err != nil || inputElements%uint64(inputRows) != 0 {
			return errors.Join(err, errors.New("GatherLast input dimensions are invalid"))
		}
		inner, err := uint32Checked(inputElements/uint64(inputRows), "GatherLast inner size")
		if err != nil {
			return err
		}
		indexElements, err := indicesNode.Shape.Elements()
		if err != nil {
			return err
		}
		indexCount, err := uint32Checked(indexElements, "GatherLast index count")
		if err != nil {
			return err
		}
		count := shapeCount32(node.Shape)
		input, indices := pointers.input(0), pointers.input(1)
		function := functions[kernelGatherLastF32]
		if inputNode.Type == dtype.Q8_0 {
			traits, _ := inputNode.Type.Traits()
			if uint64(inner)%traits.BlockSize != 0 {
				return errors.New("Q8_0 GatherLast inner size is not block aligned")
			}
			function = functions[kernelGatherLastQ80F32]
		}
		return launch1DABI(
			state, function, count,
			&input, &indices, &output, &inner, &indexCount, &inputRows, &count,
		)
	case tensor.OpIndexerScore:
		attributes := node.Attrs.(tensor.IndexerScoreAttributes)
		width, heads := uint32(node.Inputs[0].Shape.Dims[0]), uint32(node.Inputs[0].Shape.Dims[1])
		queryTokens, keyTokens := uint32(node.Inputs[0].Shape.Dims[2]), uint32(node.Inputs[1].Shape.Dims[2])
		count := shapeCount32(node.Shape)
		query, key, weights := pointers.input(0), pointers.input(1), pointers.input(2)
		scale, queryStart := attributes.Scale, attributes.QueryStart
		return launch1DABI(
			state, functions[kernelIndexerScoreF32], count,
			&query, &key, &weights, &output, &width, &heads, &queryTokens,
			&keyTokens, &scale, &queryStart, &count,
		)
	case tensor.OpWKV7:
		dimensions := shapeDimensions32(node.Inputs[0].Shape)
		width, heads, tokens, sequences := dimensions[0], dimensions[1], dimensions[2], dimensions[3]
		if uint64(heads)*uint64(sequences) > uint64(^uint32(0)) {
			return errors.New("WKV7 launch count exceeds uint32")
		}
		receptance := pointers.input(0)
		decay := pointers.input(1)
		key := pointers.input(2)
		value := pointers.input(3)
		a := pointers.input(4)
		bVector := pointers.input(5)
		inputState := pointers.input(6)
		return launch1DABI(
			state, functions[kernelRwkv7F32], heads*sequences,
			&receptance, &decay, &key, &value, &a, &bVector, &inputState, &output,
			&width, &heads, &tokens, &sequences,
		)
	default:
		return fmt.Errorf("unsupported CUDA operation %s", node.Op)
	}
}

// argmaxThreads is argmax_f32's block, its ARGMAX_THREADS.
const argmaxThreads = uint32(1024)

func (binding sparseAttentionBinding) launch(state *device.State, functions functionSet, blas *blasState, _ *q8InputState,
	node *tensor.Tensor, runtimeAttributes tensor.Attributes, pointers launchPointerFrame) error {
	if binding.scores != 0 && (blas == nil || blas.scores == 0 || binding.scores > blas.scoreBytes) {
		return errors.New("sparse attention staging is unavailable")
	}
	output := pointers.output()
	attributes := runtimeAttributes.(tensor.SparseAttentionAttributes)
	keyWidth, valueWidth := uint32(node.Inputs[0].Shape.Dims[0]), uint32(node.Inputs[2].Shape.Dims[0])
	queryHeads, keyValueHeads := uint32(node.Inputs[0].Shape.Dims[1]), uint32(node.Inputs[1].Shape.Dims[1])
	queryTokens, keyValueTokens := uint32(node.Inputs[0].Shape.Dims[2]), uint32(node.Inputs[1].Shape.Dims[2])
	selected := uint32(node.Inputs[3].Shape.Dims[0])
	count := shapeCount32(node.Shape)
	query, key := pointers.input(0), pointers.input(1)
	value, indices := pointers.input(2), pointers.input(3)
	scale := attributes.Scale
	causal := kernelBool(attributes.Causal)
	queryStart := pointers.attribute
	if queryStart == 0 {
		return errors.New("sparse attention first-query storage is unavailable")
	}
	if binding.mma {
		// The cache's keys and values convert to FP16 in the score staging, so each query token gathers half the bytes.
		cacheCount := keyValueTokens * keyValueHeads * keyWidth
		valueStage := blas.scores + driver.DevicePtr(uint64(cacheCount)*f16ScalarBytes())
		if err := launch1DABI(state, functions[kernelF32ToF16], cacheCount, &key, &blas.scores, &cacheCount); err != nil {
			return err
		}
		if err := launch1DABI(state, functions[kernelF32ToF16], cacheCount, &value, &valueStage, &cacheCount); err != nil {
			return err
		}
		return launchGridSharedABI(
			state, functions[kernelSparseAttentionMmaF32],
			driver.Dim3{X: queryTokens, Y: keyValueHeads, Z: 1},
			driver.Dim3{X: sparseAttentionMMAThreads, Y: 1, Z: 1}, sparseAttentionMMASharedBytes,
			&query, &blas.scores, &valueStage, &indices, &output,
			&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &selected,
			&scale, &causal, &queryStart,
		)
	}
	// A narrower step splits its slots across blocks, whose partials fold through the score staging where
	// it holds them: one block a query head walked 2,048 slots in 2.3 ms of each Flash-Next decode layer.
	if geometry := binding.split; geometry.splits != 0 {
		rows := uint64(queryTokens) * uint64(queryHeads)
		span, splits := geometry.span, geometry.splits
		var partials driver.DevicePtr
		if splits > 1 {
			partials = blas.scores
		}
		if err := launchGridSharedABI(
			state, functions[kernelSparseAttentionSplitF32],
			driver.Dim3{X: queryTokens, Y: keyValueHeads, Z: splits},
			driver.Dim3{X: sparseAttentionSplitThreads, Y: 1, Z: 1}, geometry.sharedBytes,
			&query, &key, &value, &indices, &output, &partials, &keyWidth, &valueWidth,
			&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &selected,
			&scale, &causal, &queryStart, &span, &splits,
		); err != nil || splits == 1 {
			return err
		}
		rowCount := uint32(rows)
		return launchGridABI(
			state, functions[kernelAttentionDecodeCombineF32],
			driver.Dim3{X: rowCount, Y: 1, Z: 1}, driver.Dim3{X: attentionDecodeThreads, Y: 1, Z: 1},
			&partials, &output, &valueWidth, &splits, &rowCount,
		)
	}
	if geometry := binding.grouped; geometry.tile != 0 {
		chunkHeads, tile := geometry.chunkHeads, geometry.tile
		grid := driver.Dim3{X: queryTokens, Y: keyValueHeads, Z: (queryHeads/keyValueHeads-1)/chunkHeads + 1}
		return launchGridSharedABI(
			state, functions[kernelSparseAttentionGroupedF32], grid,
			driver.Dim3{X: sparseAttentionGroupedThreads, Y: 1, Z: 1}, geometry.sharedBytes,
			&query, &key, &value, &indices, &output, &keyWidth, &valueWidth,
			&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &selected,
			&scale, &causal, &queryStart, &chunkHeads, &tile,
		)
	}
	return launch1DABI(
		state, functions[kernelSparseAttentionF32], count,
		&query, &key, &value, &indices, &output, &keyWidth, &valueWidth,
		&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &selected,
		&scale, &causal, &queryStart, &count,
	)
}
