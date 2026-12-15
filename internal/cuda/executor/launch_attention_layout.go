package executor

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// BF16 attention uses 128-channel tiles with zero-filled narrower heads.
// Native memory-efficient attention defines the 128-token probability panel.
// Thirty-two query rows and shared K/V storage keep the tile within consumer-device limits.
// Shared bytes mirror attention_native_bf16_f32.
const (
	attentionMinimumRank = 3
	attentionBF16Width   = uint32(128)
	// attentionBF16CopyChannels is one 16-byte asynchronous transfer of BF16 values.
	attentionBF16CopyChannels = uint64(8)
	attentionBF16RowTile      = uint32(32)
	attentionBF16KVTile       = uint32(128)
	attentionBF16Threads      = uint32(512)
	attentionBF16SharedBytes  = uint32(2*attentionBF16KVTile*(attentionBF16Width+8) + // K and V share one BF16 panel.
		2*attentionBF16RowTile*(attentionBF16Width+8) + // Q is the O spill alias base.
		4*attentionBF16RowTile*(attentionBF16KVTile+4) + // S is the O spill alias tail.
		2*attentionBF16RowTile*(attentionBF16KVTile+8) + // P holds BF16 probabilities.
		3*4*attentionBF16RowTile) // alpha/max/sum rows
)

// The BF16 attention that keeps its scores in registers (attention_registers_bf16_f32) takes 64 query rows a block,
// four warps of 16, and streams 64-key panels of K and V, one each, Q staged through V's storage before the first.
const (
	attentionRegistersRows        = uint32(64)
	attentionRegistersKeys        = uint32(64)
	attentionRegistersThreads     = uint32(128)
	attentionRegistersSharedBytes = uint32(2 * 2 * attentionRegistersKeys * (attentionBF16Width + 8))
	attentionFlashBF16SharedBytes = uint32(2 * 2 * attentionRegistersKeys * attentionBF16Width)
)

// The established BF16 attention contract uses 64-row tiles and 64-key panels.
// Shared storage follows attention_tiled_bf16_f32 including double-buffered K.
const (
	attentionBF16EstablishedRows   = uint32(64)
	attentionBF16EstablishedKeys   = uint32(64)
	attentionBF16EstablishedShared = uint32(2*2*attentionBF16EstablishedKeys*(attentionBF16Width+8) +
		2*attentionBF16EstablishedKeys*(attentionBF16Width+8) +
		2*attentionBF16EstablishedRows*(attentionBF16Width+8) +
		4*attentionBF16EstablishedRows*(attentionBF16EstablishedKeys+4) +
		2*attentionBF16EstablishedRows*(attentionBF16EstablishedKeys+8) +
		3*4*attentionBF16EstablishedRows)
)

// The native wide-head F32 kernel owns 32 query rows and one 128-key panel.
// Four padding floats avoid shared-bank conflicts and three rows hold max, sum and rescale.
// Sixteen threads per row reproduce the four-quad reduction order.
// These launch constants must follow attention_fast_f32 when its source policy changes.
const (
	attentionF32Rows        = uint32(32)
	attentionF32Keys        = uint32(tensor.AttentionF32PanelWidth)
	attentionF32Padding     = uint32(4)
	attentionF32Threads     = uint32(512)
	attentionF32SharedWords = attentionF32Rows*(attentionF32Keys+attentionF32Padding) + tensor.TripleExtent*attentionF32Rows
)

// configureLargeSharedKernels: one-time dynamic-shared opt-in for kernels
// above the 48KB default.
func configureLargeSharedKernels(lib *driver.Library, functions functionSet) error {
	if err := errors.Join(
		lib.FuncSetMaxDynamicShared(functions[kernelAttentionTiledBf16F32].function, attentionBF16EstablishedShared),
		lib.FuncSetMaxDynamicShared(functions[kernelAttentionNativeBf16F32].function, attentionBF16SharedBytes),
		lib.FuncSetPreferredSharedCarveout(functions[kernelAttentionFlashBf16F32].function, 100),
	); err != nil {
		return err
	}
	if err := lib.FuncSetMaxDynamicShared(functions[kernelSparseAttentionMmaF32].function, sparseAttentionMMASharedBytes); err != nil {
		return err
	}
	for _, product := range []kernelFunctionID{
		kernelInt8ConvrotProductBf16F32, kernelInt8ConvrotProductGatedAddBf16F32, kernelInt8ConvrotProductNormRotateBf16F32,
	} {
		if err := lib.FuncSetMaxDynamicShared(functions[product].function, int8ProductSharedBytes); err != nil {
			return err
		}
	}
	// A cell prompt attention's layout grows with its head: 88,864 bytes for a 512-wide one.
	for index, geometry := range tensor.CellAttentionGeometries {
		bytes := strataCellPromptSharedBytes(int64(geometry[0]))
		if err := lib.FuncSetMaxDynamicShared(functions[strataCellEntries[index].prompt].function, bytes); err != nil {
			return err
		}
	}
	if err := lib.FuncSetMaxDynamicShared(functions[kernelStrataBlockScoresTc].function, strataScoresTCSharedBytes); err != nil {
		return err
	}
	return configureStrataGRStaged(lib, functions)
}

// blasBF16AttentionStagingBytes: per-node BF16 K/V pack staging (the
// cp.async kernel consumes pre-rounded BF16 K/V from the shared score
// allocation).
func blasBF16AttentionStagingBytes(fusion bf16AttentionFusion) (uint64, bool) {
	if fusion.int8 {
		return fusionGeometry(fusion).int8StagingBytes(), true
	}
	elements, err := fusion.key.Shape.Elements()
	if err != nil || elements == 0 || elements > math.MaxUint64/4 {
		return 0, false
	}
	return elements * 2 * 2, true
}

// launchBF16Attention: the fused Attention(BF16Round(q/k/v)) tensor-core
// path; reads the pre-round F32 tensors, packs K/V to BF16 staging for the
// cp.async pipeline, and rounds Q on kernel stage-in.
func launchBF16Attention(
	state *device.State,
	functions functionSet,
	blas *blasState,
	node *tensor.Tensor,
	fusion bf16AttentionFusion,
	pointers launchPointerFrame,
) error {
	scale := fusion.scale
	if attributes, ok := node.Attrs.(tensor.AttentionAttributes); ok {
		scale = attributes.Scale
	}
	queryNode, keyNode := fusion.query, fusion.key
	keyWidth, err := uint32Checked(queryNode.Shape.Dims[0], "fused attention width")
	if err != nil {
		return err
	}
	if keyWidth == 0 || keyWidth > attentionBF16Width || uint64(keyWidth)%attentionBF16CopyChannels != 0 || (fusion.valueBias == nil && fusion.value.Shape.Dims[0] != uint64(keyWidth)) {
		return errors.New("fused attention requires equal head widths divisible by eight and at most 128")
	}
	queryHeads, err := uint32Checked(queryNode.Shape.Dims[1], "fused attention query heads")
	if err != nil {
		return err
	}
	keyValueHeads, err := uint32Checked(keyNode.Shape.Dims[1], "fused attention KV heads")
	if err != nil {
		return err
	}
	queryTokens, err := uint32Checked(queryNode.Shape.Dims[2], "fused attention query tokens")
	if err != nil {
		return err
	}
	keyValueTokens, err := uint32Checked(keyNode.Shape.Dims[2], "fused attention KV tokens")
	if err != nil {
		return err
	}
	sequences := uint32(1)
	if queryNode.Shape.Rank == 4 {
		sequences, err = uint32Checked(queryNode.Shape.Dims[3], "fused attention sequences")
		if err != nil {
			return err
		}
	}
	query := pointers.input(0)
	key := pointers.input(1)
	value := pointers.input(2)
	var keyBias, valueBias, addInput driver.DevicePtr
	nextInput := 3
	if fusion.keyBias != nil {
		keyBias = pointers.input(nextInput)
		nextInput++
	}
	if fusion.valueBias != nil {
		valueBias = pointers.input(nextInput)
		nextInput++
	}
	if fusion.addInput != nil {
		addInput = pointers.input(nextInput)
	}
	output := pointers.output()
	if fusion.int8 {
		if fusion.keyBias != nil || keyWidth != int8AttentionWidth || keyValueHeads == 0 || queryHeads%keyValueHeads != 0 {
			return errors.New("int8 attention requires heads of 128 channels in whole groups, with no key bias")
		}
		return launchInt8Attention(state, functions, blas, query, key, value, output, fusionGeometry(fusion), scale)
	}
	stagingBytes, ok := blasBF16AttentionStagingBytes(fusion)
	if !ok || blas == nil || blas.scores == 0 || stagingBytes > blas.scoreBytes {
		return errors.New("fused attention BF16 staging is unavailable")
	}
	keyValueCount := uint32(stagingBytes / 4)
	state.Profile.Phase(processmeasure.LaunchPhasePreparation)
	keyStage := blas.scores
	valueStage := blas.scores + driver.DevicePtr(uint64(keyValueCount)*2)
	if err := launch1DABI(
		state, functions[kernelF32ToBf16], keyValueCount,
		&key, &keyStage, &keyValueCount,
	); err != nil {
		return err
	}
	if fusion.valueBias != nil {
		biasWidth, err := uint32Checked(fusion.valueBias.Shape.Dims[0], "fused attention value bias width")
		if err != nil {
			return err
		}
		if err := launch1DABI(
			state, functions[kernelF32ToBf16Bias], keyValueCount,
			&value, &valueBias, &valueStage, &biasWidth, &keyValueCount,
		); err != nil {
			return err
		}
	} else {
		if err := launch1DABI(
			state, functions[kernelF32ToBf16], keyValueCount,
			&value, &valueStage, &keyValueCount,
		); err != nil {
			return err
		}
	}
	function, rows, shared, threads := functions[kernelAttentionTiledBf16F32], attentionBF16EstablishedRows, attentionBF16EstablishedShared, attentionBF16Threads
	flashPath := false
	switch {
	case fusion.registers && !fusion.native && keyWidth == attentionBF16Width:
		function, rows, shared, threads = functions[kernelAttentionFlashBf16F32], attentionRegistersRows, attentionFlashBF16SharedBytes, attentionRegistersThreads
		flashPath = true
	case fusion.registers && keyWidth == attentionBF16Width:
		function, rows, shared, threads = functions[kernelAttentionRegistersBf16F32], attentionRegistersRows, attentionRegistersSharedBytes, attentionRegistersThreads
	case fusion.native || fusion.registers:
		function, rows, shared = functions[kernelAttentionNativeBf16F32], attentionBF16RowTile, attentionBF16SharedBytes
	case keyWidth != attentionBF16Width:
		return errors.New("established BF16 attention requires 128-channel heads")
	}
	grid := driver.Dim3{
		X: (queryTokens + rows - 1) / rows,
		Y: queryHeads,
		Z: sequences,
	}
	state.Profile.Phase(processmeasure.LaunchPhaseKernel)
	if flashPath {
		var outputBF16 driver.DevicePtr
		if fusion.emitBF16 {
			outBytes := uint64(sequences) * uint64(queryTokens) * uint64(queryHeads) * uint64(keyWidth) * bf16ScalarBytes()
			if blas.staging == 0 || outBytes > blas.stagingBytes {
				return errors.New("fused attention BF16 output staging is unavailable")
			}
			outputBF16 = blas.staging
		}
		if err := launchGridSharedABI(
			state, function,
			grid, driver.Dim3{X: threads, Y: 1, Z: 1}, shared,
			&query, &keyStage, &valueStage, &keyBias, &output, &addInput, &outputBF16,
			&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens,
			&sequences, &keyWidth, &scale,
		); err != nil {
			return err
		}
		if fusion.emitBF16 {
			target := fusion.stagedTarget
			if target == nil {
				target = node
			}
			blas.stagedNode, blas.stagedType, blas.stagedPtr = target, dtype.BF16, outputBF16
		}
		return nil
	}
	return launchGridSharedABI(
		state, function,
		grid, driver.Dim3{X: threads, Y: 1, Z: 1}, shared,
		&query, &keyStage, &valueStage, &keyBias, &output,
		&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens,
		&sequences, &keyWidth, &scale,
	)
}

// attentionBlasQueryFloor: below this the SIMT tiled/online kernels win on
// launch overhead (same floor as the tiled kernel's 32-row tile).
const attentionBlasQueryFloor = uint32(32)

// Tensor-core flash attention geometry (attention_flash_<width>_f32): a block takes 64 rows, each a query token and one
// of its key/value head's query heads, in four warps of 16; key rows pad 8 floats and value rows 4, so a warp's fragment
// reads fall in distinct banks. The key tile narrows as the heads widen, so a block's accumulators and tiles leave room
// for two blocks a multiprocessor.
const (
	// attentionFlashValueInput is the values' place among an attention's inputs, after its queries and keys.
	attentionFlashValueInput                            = 2
	attentionFlashRows                                  = uint32(64)
	attentionFlashThreads                               = uint32(128)
	attentionFlashKeyPad                                = uint32(8)
	attentionFlashValuePad                              = uint32(4)
	attentionFlashNarrowWidth, attentionFlashNarrowKeys = uint32(64), uint32(64)
	attentionFlashMiddleWidth, attentionFlashMiddleKeys = uint32(128), uint32(32)
	attentionFlashWideWidth, attentionFlashWideKeys     = uint32(256), uint32(16)
)

// flashAttentionKernel answers the tensor-core kernel of a head width and the keys its tiles hold.
func flashAttentionKernel(width uint64) (kernelFunctionID, uint32, bool) {
	switch width {
	case uint64(attentionFlashNarrowWidth):
		return kernelAttentionFlash64F32, attentionFlashNarrowKeys, true
	case uint64(attentionFlashMiddleWidth):
		return kernelAttentionFlash128F32, attentionFlashMiddleKeys, true
	case uint64(attentionFlashWideWidth):
		return kernelAttentionFlash256F32, attentionFlashWideKeys, true
	}
	return 0, 0, false
}

// bf16CacheKernels are the kernels that read a BF16 cache, by the F32 cache's kernel each replaces.
var bf16CacheKernels = map[kernelFunctionID]kernelFunctionID{
	kernelAttentionDecodeF32:   kernelAttentionDecodeBf16CacheF32,
	kernelAttentionFlash64F32:  kernelAttentionFlash64Bf16CacheF32,
	kernelAttentionFlash128F32: kernelAttentionFlash128Bf16CacheF32,
	kernelAttentionFlash256F32: kernelAttentionFlash256Bf16CacheF32,
	kernelAttentionOnlineF32:   kernelAttentionOnlineBf16CacheF32,
}

// BF16CacheAttention reports whether a model's attention may keep its keys and values in a BF16 cache: every attention
// read of the cache then takes a kernel that widens BF16 as it reads, a prompt the tensor-core kernel (admitted, as
// AttentionAttributes.TensorCores, for causal attention without sinks, block masks, ALiBi or symmetric or chunked
// windows, heads as wide as it takes), a decode the decode kernel and anything else the online kernel. The
// strided-batched and tiled paths read F32 alone, so a prompt the tensor-core kernel would not take keeps an F32 cache.
func BF16CacheAttention(headWidth uint64) bool {
	_, _, ok := flashAttentionKernel(headWidth)
	return ok
}

// flashAttention reports a prompt's causal attention the tensor-core kernel reads, where its model admits the kernel
// (AttentionAttributes.TensorCores, from the profile; its products split into FP16 roundings and their remainders since
// one rounding of each moved dense models' held-out quality): grouped or not, with an optional
// window, softcap and key bias, its keys and values as wide as its queries and as a kernel takes, and at least the
// strided-batched path's floor of queries (a decode span keeps the decode kernel). An encoder's attention, which
// is not causal, keeps the f32 paths its reference tolerances hold (Gemma E4B's vision tower read half-precision
// keys 0.6 percent from its reference, past its 0.5 percent limit), as NaiveF32 does.
func flashAttention(node *tensor.Tensor, attributes tensor.AttentionAttributes) bool {
	if len(node.Inputs) <= attentionFlashValueInput || node.Inputs[0].Shape.Rank < attentionMinimumRank || node.Inputs[1].Shape.Rank < attentionMinimumRank {
		return false
	}
	query, key, value := node.Inputs[0].Shape.Dims, node.Inputs[1].Shape.Dims, node.Inputs[attentionFlashValueInput].Shape.Dims
	_, _, ok := flashAttentionKernel(query[0])
	return ok && key[0] == query[0] && value[0] == query[0] && key[1] != 0 && query[1]%key[1] == 0 &&
		query[attentionTokenAxis] >= uint64(attentionBlasQueryFloor) && attributes.TensorCores && !attributes.NaiveF32 &&
		attributes.RelativeBuckets == 0 && !attributes.HasSinks && !attributes.HasBlockMask && attributes.MaxALiBiBias == 0 &&
		!attributes.SymmetricWindow && !attributes.ChunkedWindow && attributes.Causal
}

// blasAttentionGeometry: strided-batched SGEMM attention admission
// (featureless dense attention, causal or not, with an optional causal
// sliding window and softcap, grouped-query heads batched per key-value
// head, logical KV within the capacity page) + the derived tile geometry.
// Query chunk: eight head-width row tiles saturate the SGEMM n dimension
// and cut K/V reloads 8x vs a single head-width tile. Key chunk: four
// head-width tiles keep the score tile (heads*chunk*keyChunk floats)
// L2-resident so the online softmax and PV accumulate never round-trip
// scores through DRAM. Returns (chunk, keyChunk, staging bytes, ok);
// staging = score tile + per-row stats (max+sum). Causal prompt prefill
// admitted here is what the per-query online kernel served before, at
// one key walk per block thread (the gemma-4 E4B 184-token prompt spent
// 71% of its GPU time there).
func blasAttentionGeometry(
	queryHeads, keyValueHeads, queryTokens, keyValueTokens, keyCapacityTokens, keyWidth, valueWidth uint32,
	attributes tensor.AttentionAttributes,
) (uint32, uint32, uint64, bool) {
	if attributes.NativeMath || attributes.MemoryEfficientF32 || attributes.HasBlockMask || attributes.HasSinks ||
		attributes.MaxALiBiBias != 0 ||
		attributes.SymmetricWindow || attributes.ChunkedWindow ||
		attributes.RelativeBuckets != 0 ||
		queryHeads == 0 || keyValueHeads == 0 || queryHeads%keyValueHeads != 0 ||
		keyWidth == 0 || keyWidth != valueWidth ||
		keyValueTokens == 0 || keyValueTokens > keyCapacityTokens ||
		(!attributes.Causal && (attributes.Window != 0 || attributes.QueryStart != 0)) ||
		(attributes.Causal && uint64(attributes.QueryStart)+uint64(queryTokens) > uint64(keyValueTokens)) ||
		queryTokens < attentionBlasQueryFloor {
		return 0, 0, 0, false
	}
	chunk, keyChunk := blasAttentionTiles(keyWidth, queryTokens, keyValueTokens)
	bytes := uint64(queryHeads) * uint64(chunk) * (uint64(keyChunk) + 2) * 4
	return chunk, keyChunk, bytes, true
}

// blasAttentionTiles: derived tile geometry shared by the F32 and BF16
// strided-batched attention paths (see blasAttentionGeometry).
func blasAttentionTiles(keyWidth, queryTokens, keyValueTokens uint32) (uint32, uint32) {
	chunk := min(8*keyWidth, queryTokens)
	keyChunk := min(4*keyWidth, keyValueTokens)
	return chunk, keyChunk
}

// Narrow value heads use finer partitions to fill the device. Wide heads retain
// their established reduction order: finer partitions changed guarded tokens.
// Partials hold maximum, sum and output.
const (
	attentionDecodeThreads    = uint32(256)
	attentionDecodeSplitSpan  = uint32(2048)
	attentionDecodeMaxSplits  = uint32(16)
	attentionDecodeMetaFloats = uint64(2)
)

// decodeSplits: blocks per head for a cache of the capacity.
func decodeSplits(keyCapacityTokens uint32, valueWidth uint64) uint32 {
	span := attentionDecodeSplitSpan
	if valueWidth < uint64(attentionDecodeThreads) {
		span = attentionDecodeThreads
	}
	splits := (keyCapacityTokens + span - 1) / span
	return max(1, min(splits, attentionDecodeMaxSplits))
}

// decodeAttention reports an attention the decode kernel serves: up to q8InputSpanColumns causal queries (a speculative verify span) that end at the last key, without relative bias, sinks, block mask, key bias, ALiBi, or symmetric or chunked window.
//   - the decode kernel reads the key count from the device and derives each query's from it, and every other attention path takes the key count and first query as launch arguments
//   - a span on the online kernel took 0.55 ms a layer (two Flash-Next queries over 100 keys), one block a query head walking the keys
func decodeAttention(node *tensor.Tensor, attributes tensor.AttentionAttributes) bool {
	keys := uint64(attributes.KeyValueTokens)
	if keys == 0 {
		keys = node.Inputs[1].Shape.Dims[attentionTokenAxis]
	}
	queries := node.Inputs[0].Shape.Dims[attentionTokenAxis]
	return queries >= 1 && queries <= q8InputSpanColumns && attributes.Causal && uint64(attributes.QueryStart)+queries == keys &&
		attributes.RelativeBuckets == 0 && !attributes.HasSinks && !attributes.HasBlockMask && !attributes.HasKeyBias &&
		attributes.MaxALiBiBias == 0 && !attributes.SymmetricWindow && !attributes.ChunkedWindow
}

// decodePartialBytes: compile-time staging reservation for the split
// partials of a causal attention node of up to q8InputSpanColumns
// queries; the score staging the strided-batched path reserves holds
// them, one stream at a time.
func decodePartialBytes(node *tensor.Tensor) (uint64, bool) {
	attributes, ok := node.Attrs.(tensor.AttentionAttributes)
	if !ok || !attributes.Causal || len(node.Inputs) < 3 {
		return 0, false
	}
	queryNode, keyNode, valueNode := node.Inputs[0], node.Inputs[1], node.Inputs[2]
	if queryNode.Shape.Rank < 3 || keyNode.Shape.Rank < 3 || queryNode.Shape.Dims[attentionTokenAxis] > q8InputSpanColumns {
		return 0, false
	}
	rows := queryNode.Shape.Dims[1] * queryNode.Shape.Dims[attentionTokenAxis]
	if queryNode.Shape.Rank == 4 {
		rows *= queryNode.Shape.Dims[3]
	}
	// A capacity past a launch word's uint32 has no decode split.
	if keyNode.Shape.Dims[2] > math.MaxUint32 {
		return 0, false
	}
	capacity := uint32(keyNode.Shape.Dims[2])
	splits := decodeSplits(capacity, valueNode.Shape.Dims[0])
	if splits == 1 {
		return 0, false
	}
	return rows * uint64(splits) * (valueNode.Shape.Dims[0] + attentionDecodeMetaFloats) * 4, true
}

// blasAttentionScoreBytes: compile-time score staging reservation for
// OpAttention nodes the strided-batched SGEMM path will accept.
func blasAttentionScoreBytes(node *tensor.Tensor) (uint64, bool) {
	attributes, ok := node.Attrs.(tensor.AttentionAttributes)
	if !ok || len(node.Inputs) < 3 || len(node.Inputs) > 4 ||
		(attributes.HasKeyBias != (len(node.Inputs) == 4)) {
		return 0, false
	}
	queryNode, keyNode, valueNode := node.Inputs[0], node.Inputs[1], node.Inputs[2]
	if queryNode.Shape.Rank < 3 || keyNode.Shape.Rank < 3 {
		return 0, false
	}
	dims := []uint64{
		queryNode.Shape.Dims[0], valueNode.Shape.Dims[0],
		queryNode.Shape.Dims[1], keyNode.Shape.Dims[1],
		queryNode.Shape.Dims[2], keyNode.Shape.Dims[2],
	}
	// A dimension past a launch word's uint32 has no such layout.
	checked := make([]uint32, len(dims))
	for i, dim := range dims {
		if dim > math.MaxUint32 {
			return 0, false
		}
		checked[i] = uint32(dim)
	}
	keyWidth, valueWidth := checked[0], checked[1]
	queryHeads, keyValueHeads := checked[2], checked[3]
	queryTokens, keyCapacityTokens := checked[4], checked[5]
	keyValueTokens := keyCapacityTokens
	if attributes.KeyValueTokens != 0 {
		keyValueTokens = attributes.KeyValueTokens
	}
	_, _, bytes, ok := blasAttentionGeometry(
		queryHeads, keyValueHeads, queryTokens, keyValueTokens, keyCapacityTokens,
		keyWidth, valueWidth, attributes,
	)
	return bytes, ok
}

// blasAttentionLaunch carries one admitted attention node's geometry and
// masks into the strided-batched SGEMM launcher.
type blasAttentionLaunch struct {
	queryHeads, keyValueHeads                      uint32
	queryTokens, keyValueTokens, keyCapacityTokens uint32
	keyWidth, sequences, chunk, keyChunk           uint32
	scale                                          float32
	queryStart, causal, window                     uint32
	softcap                                        float32
}

// launchBlasFullAttention: exact F32 attention as strided-batched SGEMM
// QK^T -> attention_online_softmax_f32 -> strided-batched SGEMM PV
// (beta=1 accumulate), tiled over query rows and key tokens so the score
// tile stays L2-resident. Interleaved [token][head][channel] layout is
// consumed and produced in place (head stride = width, token stride =
// heads*width). Port of the proven external online tiled attention
// structure.
func launchBlasFullAttention(
	state *device.State,
	functions functionSet,
	blas *blasState,
	query, key, value, keyBias, output driver.DevicePtr,
	geometry blasAttentionLaunch,
) error {
	// The softmax reads a row a warp, eight rows a block (ATTENTION_ONLINE_ROWS).
	const softmaxThreads = uint32(256)
	softmaxRows := softmaxThreads / uint32(kernel.WarpThreads())
	queryHeads, keyValueHeads := geometry.queryHeads, geometry.keyValueHeads
	queryTokens, keyValueTokens, keyWidth := geometry.queryTokens, geometry.keyValueTokens, geometry.keyWidth
	chunk, keyChunk, scale := geometry.chunk, geometry.keyChunk, geometry.scale
	queryStart, causal, window, softcap := geometry.queryStart, geometry.causal, geometry.window, geometry.softcap
	// Query rows are interleaved [token][head][channel]; key/value rows
	// [token][kvhead][channel]. Grouped-query heads batch per key-value
	// head with a zero key stride, so every query head of a group reads the
	// group's single K/V head without a repack.
	group := queryHeads / keyValueHeads
	d := uint64(queryHeads) * uint64(keyWidth)
	kvD := uint64(keyValueHeads) * uint64(keyWidth)
	rowBytes := d * 4
	kvRowBytes := kvD * 4
	headBytes := uint64(keyWidth) * 4
	// Plain heads, a key-value head each, batch whole in one call a product, each reading its key-value head a head
	// further on, as a group's heads read the group's head (the vision encoders' 16 heads launched 16 products a
	// tile pair); the key-value rows keep their width above.
	keyValueStride := int64(0)
	if group == 1 {
		group, keyValueHeads, keyValueStride = queryHeads, 1, int64(keyWidth)
	}
	scores := blas.scores
	stats := scores + driver.DevicePtr(uint64(queryHeads)*uint64(chunk)*uint64(keyChunk)*4)
	statRows := queryHeads * chunk
	scoreStride := int64(uint64(chunk) * uint64(keyChunk))
	scoreBytes := uint64(scoreStride) * 4
	for sequence := uint32(0); sequence < geometry.sequences; sequence++ {
		qBase := query + driver.DevicePtr(uint64(sequence)*uint64(queryTokens)*rowBytes)
		kBase := key + driver.DevicePtr(uint64(sequence)*uint64(geometry.keyCapacityTokens)*kvRowBytes)
		vBase := value + driver.DevicePtr(uint64(sequence)*uint64(geometry.keyCapacityTokens)*kvRowBytes)
		oBase := output + driver.DevicePtr(uint64(sequence)*uint64(queryTokens)*rowBytes)
		for start := uint32(0); start < queryTokens; start += chunk {
			rows := min(chunk, queryTokens-start)
			qChunk := qBase + driver.DevicePtr(uint64(start)*rowBytes)
			oChunk := oBase + driver.DevicePtr(uint64(start)*rowBytes)
			outputCount := rows * uint32(d)
			initCount := max(outputCount, statRows)
			if err := launch1DABI(
				state, functions[kernelAttentionOnlineInitF32], initCount,
				&oChunk, &stats, &outputCount, &statRows, &initCount,
			); err != nil {
				return err
			}
			// A causal chunk reads no key past its last row's position, and a
			// window reads none before its first row's window start; the key
			// tiles outside that range are skipped whole, the rest masked
			// per row in the softmax.
			chunkPosition := queryStart + start
			keyEnd := keyValueTokens
			keyBegin := uint32(0)
			if causal != 0 {
				keyEnd = min(keyValueTokens, chunkPosition+rows)
				if window > 0 && chunkPosition+1 > window {
					keyBegin = chunkPosition + 1 - window
				}
			}
			for keyStart := keyBegin; keyStart < keyEnd; keyStart += keyChunk {
				keys := min(keyChunk, keyEnd-keyStart)
				kTile := kBase + driver.DevicePtr(uint64(keyStart)*kvRowBytes)
				vTile := vBase + driver.DevicePtr(uint64(keyStart)*kvRowBytes)
				for keyValueHead := range keyValueHeads {
					kHead := kTile + driver.DevicePtr(uint64(keyValueHead)*headBytes)
					qHead := qChunk + driver.DevicePtr(uint64(keyValueHead)*uint64(group)*headBytes)
					scoreHead := scores + driver.DevicePtr(uint64(keyValueHead)*uint64(group)*scoreBytes)
					if !traceExternalCall(
						state, traceTagSGEMMStrided,
						uint64(kHead), uint64(qHead), uint64(scoreHead),
						uint64(keys), uint64(rows), uint64(keyWidth), uint64(group),
					) {
						if err := blas.library.SGEMMStridedBatched(
							blas.handle, cublas.OperationTranspose, cublas.OperationNone,
							int32(keys), int32(rows), int32(keyWidth), 1,
							kHead, int32(kvD), keyValueStride,
							qHead, int32(d), int64(keyWidth),
							0,
							scoreHead, int32(keyChunk), scoreStride,
							int32(group),
						); err != nil {
							return err
						}
					}
				}
				if err := launchGridSharedABI(
					state, functions[kernelAttentionOnlineSoftmaxF32],
					driver.Dim3{X: (queryHeads*rows + softmaxRows - 1) / softmaxRows, Y: 1, Z: 1},
					driver.Dim3{X: softmaxThreads, Y: 1, Z: 1}, 0,
					&scores, &oChunk, &stats,
					&keyBias, &keyStart, &keys, &keyChunk, &rows, &chunk, &keyWidth, &queryHeads, &scale,
					&chunkPosition, &causal, &window, &softcap,
				); err != nil {
					return err
				}
				for keyValueHead := range keyValueHeads {
					vHead := vTile + driver.DevicePtr(uint64(keyValueHead)*headBytes)
					oHead := oChunk + driver.DevicePtr(uint64(keyValueHead)*uint64(group)*headBytes)
					scoreHead := scores + driver.DevicePtr(uint64(keyValueHead)*uint64(group)*scoreBytes)
					if !traceExternalCall(
						state, traceTagSGEMMStrided,
						uint64(vHead), uint64(scoreHead), uint64(oHead),
						uint64(keyWidth), uint64(rows), uint64(keys), uint64(group),
					) {
						if err := blas.library.SGEMMStridedBatched(
							blas.handle, cublas.OperationNone, cublas.OperationNone,
							int32(keyWidth), int32(rows), int32(keys), 1,
							vHead, int32(kvD), keyValueStride,
							scoreHead, int32(keyChunk), scoreStride,
							1,
							oHead, int32(d), int64(keyWidth),
							int32(group),
						); err != nil {
							return err
						}
					}
				}
			}
			if err := launch1DABI(
				state, functions[kernelAttentionOnlineFinalizeF32], outputCount,
				&oChunk, &stats, &chunk, &keyWidth, &queryHeads, &outputCount,
			); err != nil {
				return err
			}
		}
	}
	return nil
}

func launchAttentionLayout(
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
	case tensor.OpQSAAttention:
		return launchQSAAttention(state, functions, blas, node, runtimeAttributes, pointers)
	case tensor.OpQSACommit:
		return launchQSACommit(state, functions, node, pointers)
	case tensor.OpCellAttention:
		return launchCellAttention(state, functions, blas, node, runtimeAttributes, pointers)
	case tensor.OpReshape:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelCopyF32], count, &input, &output, &count)
	case tensor.OpAttention:
		attributes := runtimeAttributes.(tensor.AttentionAttributes)
		if attributes.NativeMath {
			return launchNativeAttention(state, functions, blas, node, pointers)
		}
		if attributes.EightBit {
			sm89, err := kernel.SupportsSM89(state.Driver)
			if err != nil {
				return err
			}
			if sm89 {
				return launchEightBitAttention(state, functions, blas, node, attributes, pointers)
			}
		}
		if attributes.Int8 {
			if !int8AttentionNode(node, attributes) {
				return errors.New("int8 attention requires heads of 128 channels in whole groups, with no key bias")
			}
			return launchInt8Attention(state, functions, blas, pointers.input(0), pointers.input(1), pointers.input(2), output,
				eightBitGeometryOf(node), attributes.Scale)
		}
		count := shapeCount32(node.Shape)
		queryNode := node.Inputs[0]
		keyNode := node.Inputs[1]
		valueNode := node.Inputs[2]
		keyWidth, valueWidth := uint32(queryNode.Shape.Dims[0]), uint32(valueNode.Shape.Dims[0])
		queryHeads, keyValueHeads := uint32(queryNode.Shape.Dims[1]), uint32(keyNode.Shape.Dims[1])
		queryTokens, keyCapacityTokens := uint32(queryNode.Shape.Dims[2]), uint32(keyNode.Shape.Dims[2])
		keyValueTokens := keyCapacityTokens
		if attributes.KeyValueTokens != 0 {
			keyValueTokens = attributes.KeyValueTokens
		}
		if keyValueTokens > keyCapacityTokens {
			return errors.New("attention logical KV tokens exceed capacity")
		}
		sequences := uint32(1)
		if queryNode.Shape.Rank == 4 {
			sequences = uint32(queryNode.Shape.Dims[3])
		}
		if sequences > 1 && keyValueTokens != keyCapacityTokens {
			return errors.New("parameterized attention capacity requires one sequence")
		}
		query := pointers.input(0)
		key := pointers.input(1)
		value := pointers.input(2)
		bf16Cache := keyNode.Type == dtype.BF16
		kernelFor := func(function kernelFunctionID) (kernelFunctionID, error) {
			if !bf16Cache {
				return function, nil
			}
			if replacement, ok := bf16CacheKernels[function]; ok {
				return replacement, nil
			}
			return 0, errors.New("attention over a BF16 cache reaches a path that reads F32 alone")
		}
		var relativeBias driver.DevicePtr
		var sinks driver.DevicePtr
		var blockIDs driver.DevicePtr
		var keyBias driver.DevicePtr
		// Optional inputs follow q/k/v from index 3 in a fixed order:
		// (bias|sinks), blockIDs, keyBias -- each present per its attribute flag.
		optIdx := 3
		if attributes.RelativeBuckets != 0 && optIdx < len(node.Inputs) {
			relativeBias = pointers.input(optIdx)
			optIdx++
		} else if attributes.HasSinks && optIdx < len(node.Inputs) {
			sinks = pointers.input(optIdx)
			optIdx++
		}
		if attributes.HasBlockMask && optIdx < len(node.Inputs) {
			blockIDs = pointers.input(optIdx)
			optIdx++
		}
		if attributes.HasKeyBias && optIdx < len(node.Inputs) {
			keyBias = pointers.input(optIdx)
			optIdx++
		}
		relativeBuckets := attributes.RelativeBuckets
		relativeBidirectional := kernelBool(attributes.RelativeBidirectional)
		scale := attributes.Scale
		softcap := attributes.Softcap
		maxALiBiBias := attributes.MaxALiBiBias
		causal := kernelBool(attributes.Causal)
		queryStart := attributes.QueryStart
		window := attributes.Window
		type windowMode uint32
		const (
			windowModeNone windowMode = iota
			windowModeSymmetric
			windowModeChunked
		)
		symmetricWindow := uint32(windowModeNone)
		if attributes.SymmetricWindow {
			symmetricWindow = uint32(windowModeSymmetric)
		} else if attributes.ChunkedWindow {
			symmetricWindow = uint32(windowModeChunked)
		}
		const (
			attentionDecodeSharedLimit   = uint64(48 * 1024)
			attentionDecodePartialFloats = uint64(attentionDecodeThreads)
			f32Bytes                     = uint64(4)
			// attentionDecodeTileTokens: keys one tile of the decode kernel
			// scores in shared memory; with the partials it stays under the
			// launch limit, and the kernel walks the capacity tile by tile.
			attentionDecodeTileTokens = uint32(8192)
		)
		// Logical KV count is device-resident.
		tokenCountPointer := pointers.attribute
		hasTokenCount := tokenCountPointer != 0
		// The keys are split across blocks so a long cache fills the device
		// (one block per head walked 16k keys on 14 of the SMs); the split
		// partials combine through the score staging when it holds them,
		// and a graph without that staging decodes in one block per head.
		splits := decodeSplits(keyCapacityTokens, uint64(valueWidth))
		rows := uint64(queryHeads) * uint64(queryTokens) * uint64(sequences)
		partialBytes := rows * uint64(splits) * (uint64(valueWidth) + attentionDecodeMetaFloats) * f32Bytes
		if splits > 1 && (blas == nil || blas.scores == 0 || partialBytes > blas.scoreBytes) {
			splits = 1
		}
		// Reserve scores for this split, not the whole cache. Each block also
		// holds its reduction partials and running output.
		tileTokens := min((keyCapacityTokens+splits-1)/splits, attentionDecodeTileTokens)
		sharedBytes := (uint64(tileTokens) + attentionDecodePartialFloats + uint64(valueWidth)) * f32Bytes
		var partials driver.DevicePtr
		if splits > 1 {
			partials = blas.scores
		}
		// The decode kernel owns every single-query causal step, including a
		// causal sliding window and a softcap: the online kernel serves those
		// only through one thread per block walking the keys, which cost the
		// gemma-4 sliding layers 1.3 ms per layer at a 250-token context, and
		// the batched GEMM path below reads the whole capacity as keys, so a
		// step the kernel cannot serve is refused rather than computed wrong.
		if decodeAttention(node, attributes) && hasTokenCount {
			if sharedBytes > attentionDecodeSharedLimit {
				return fmt.Errorf("decode attention tile of %d keys needs %d bytes of shared memory, past the %d limit", tileTokens, sharedBytes, attentionDecodeSharedLimit)
			}
			blocks := rows * uint64(splits)
			if blocks > math.MaxUint32 {
				return errors.New("decode attention launch size exceeds uint32")
			}
			decode, err := kernelFor(kernelAttentionDecodeF32)
			if err != nil {
				return err
			}
			if err := launchGridSharedABI(
				state, functions[decode],
				driver.Dim3{X: uint32(blocks), Y: 1, Z: 1},
				driver.Dim3{X: attentionDecodeThreads, Y: 1, Z: 1}, uint32(sharedBytes),
				&query, &key, &value, &output, &keyWidth, &valueWidth,
				&queryHeads, &keyValueHeads, &tokenCountPointer, &keyCapacityTokens,
				&sequences, &queryTokens, &scale, &window, &softcap, &tileTokens, &splits, &partials,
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
		// A prompt's dense attention reads on tensor cores, its scores in registers.
		if function, keys, ok := flashAttentionKernel(uint64(keyWidth)); ok && flashAttention(node, attributes) {
			rows := uint64(queryTokens) * uint64(queryHeads/keyValueHeads)
			blocks := (rows + uint64(attentionFlashRows) - 1) / uint64(attentionFlashRows)
			if blocks > math.MaxUint32 {
				return errors.New("flash attention launch size exceeds uint32")
			}
			sharedBytes := uint64(keys) * uint64(keyWidth+attentionFlashKeyPad+valueWidth+attentionFlashValuePad) * f32Bytes
			function, err := kernelFor(function)
			if err != nil {
				return err
			}
			return launchGridSharedABI(
				state, functions[function],
				driver.Dim3{X: uint32(blocks), Y: keyValueHeads, Z: sequences},
				driver.Dim3{X: attentionFlashThreads, Y: 1, Z: 1}, uint32(sharedBytes),
				&query, &key, &value, &keyBias, &output, &queryHeads, &keyValueHeads, &queryTokens,
				&keyValueTokens, &keyCapacityTokens, &scale, &queryStart, &causal, &window, &softcap,
			)
		}
		// Strided-batched SGEMM path: exact F32 gemm+softmax+gemm with the
		// score tile bounded by the derived query chunk; owns every
		// qualifying dense-MHA workload when the score staging is resident.
		if attributes.MemoryEfficientF32 && !bf16Cache {
			return launchGridSharedABI(state, functions[kernelAttentionTiledF32],
				driver.Dim3{X: (queryTokens + attentionF32Rows - 1) / attentionF32Rows, Y: queryHeads, Z: sequences},
				driver.Dim3{X: attentionF32Threads, Y: 1, Z: 1}, attentionF32SharedWords*uint32(f32ScalarBytes()),
				&query, &key, &value, &keyBias, &output, &keyWidth, &valueWidth,
				&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &sequences, &scale)
		}
		if !attributes.NaiveF32 && !bf16Cache && blas != nil && blas.scores != 0 &&
			relativeBias == 0 && sinks == 0 && blockIDs == 0 {
			chunk, keyChunk, scoreBytes, ok := blasAttentionGeometry(
				queryHeads, keyValueHeads, queryTokens, keyValueTokens, keyCapacityTokens,
				keyWidth, valueWidth, attributes,
			)
			if ok && scoreBytes <= blas.scoreBytes {
				return launchBlasFullAttention(
					state, functions, blas,
					query, key, value, keyBias, output,
					blasAttentionLaunch{
						queryHeads: queryHeads, keyValueHeads: keyValueHeads,
						queryTokens: queryTokens, keyValueTokens: keyValueTokens,
						keyCapacityTokens: keyCapacityTokens, keyWidth: keyWidth,
						sequences: sequences, chunk: chunk, keyChunk: keyChunk,
						scale: scale, queryStart: queryStart, causal: causal,
						window: window, softcap: softcap,
					},
				)
			}
		}
		// Tiled exact path: large featureless non-causal workloads stream
		// K/V through shared memory with an online softmax (scores never
		// reach global memory); one block per 32-query-row tile per head.
		const (
			attentionTiledTile     = uint32(32)
			attentionTiledMaxWidth = uint32(128)
			attentionTiledThreads  = uint32(256)
		)
		tiledShared := uint64(2*attentionTiledTile*keyWidth+attentionTiledTile*valueWidth) * f32Bytes
		if !bf16Cache && causal == 0 && relativeBias == 0 && sinks == 0 && blockIDs == 0 &&
			softcap == 0 && maxALiBiBias == 0 && window == 0 && symmetricWindow == 0 &&
			queryStart == 0 && keyValueTokens == keyCapacityTokens &&
			keyWidth <= attentionTiledMaxWidth && valueWidth <= attentionTiledMaxWidth &&
			queryTokens >= attentionTiledTile && tiledShared <= attentionDecodeSharedLimit {
			grid := driver.Dim3{
				X: (queryTokens + attentionTiledTile - 1) / attentionTiledTile,
				Y: queryHeads,
				Z: sequences,
			}
			return launchGridSharedABI(
				state, functions[kernelAttentionTiledF32],
				grid, driver.Dim3{X: attentionTiledThreads, Y: 1, Z: 1}, uint32(tiledShared),
				&query, &key, &value, &keyBias, &output, &keyWidth, &valueWidth,
				&queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens,
				&sequences, &scale,
			)
		}
		const attentionOnlineThreads = uint32(256)
		if valueWidth <= attentionOnlineThreads {
			blocks := uint64(queryHeads) * uint64(queryTokens) * uint64(sequences)
			if blocks > math.MaxUint32 {
				return errors.New("online attention launch size exceeds uint32")
			}
			online, err := kernelFor(kernelAttentionOnlineF32)
			if err != nil {
				return err
			}
			return launchGridABI(
				state, functions[online],
				driver.Dim3{X: uint32(blocks), Y: 1, Z: 1},
				driver.Dim3{X: attentionOnlineThreads, Y: 1, Z: 1},
				&query, &key, &value, &relativeBias, &sinks, &blockIDs, &keyBias, &output,
				&keyWidth, &valueWidth, &queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &sequences,
				&scale, &softcap, &maxALiBiBias, &causal, &queryStart, &window, &symmetricWindow,
				&relativeBuckets, &relativeBidirectional,
			)
		}
		naive, err := kernelFor(kernelAttentionF32)
		if err != nil {
			return err
		}
		return launch1DABI(
			state, functions[naive], count,
			&query, &key, &value, &relativeBias, &sinks, &blockIDs, &keyBias, &output,
			&keyWidth, &valueWidth, &queryHeads, &keyValueHeads, &queryTokens, &keyValueTokens, &sequences,
			&scale, &softcap, &maxALiBiBias, &causal, &queryStart, &window, &symmetricWindow,
			&relativeBuckets, &relativeBidirectional, &count,
		)
	case tensor.OpConcat:
		axis := runtimeAttributes.(tensor.ConcatAttributes).Axis
		if axis >= uint32(node.Shape.Rank) {
			return errors.New("invalid concat attributes")
		}
		count := shapeCount32(node.Shape)
		left := pointers.input(0)
		right := pointers.input(1)
		// A BF16 cache's rows join as BF16.
		copyKernel, concatKernel := kernelCopyF32, kernelConcatF32
		if node.Type == dtype.BF16 {
			copyKernel, concatKernel = kernelCopyBf16, kernelConcatBf16
		}
		if output == left && axis+1 == uint32(node.Shape.Rank) {
			leftBytes, sizeErr := node.Inputs[0].Shape.Bytes(node.Type)
			if sizeErr != nil || uint64(output) > math.MaxUint64-leftBytes {
				return errors.New("concat append offset overflows")
			}
			rightCount := shapeCount32(node.Inputs[1].Shape)
			destination := output + driver.DevicePtr(leftBytes)
			return launch1DABI(
				state, functions[copyKernel], rightCount,
				&right, &destination, &rightCount,
			)
		}
		var inner uint64 = 1
		for dimension := uint32(0); dimension < axis; dimension++ {
			inner *= node.Shape.Dims[dimension]
		}
		innerSize, err := uint32Checked(inner, "concat inner size")
		if err != nil {
			return err
		}
		leftAxis, rightAxis := uint32(node.Inputs[0].Shape.Dims[axis]), uint32(node.Inputs[1].Shape.Dims[axis])
		return launch1DABI(
			state, functions[concatKernel], count,
			&left, &right, &output, &innerSize, &leftAxis, &rightAxis, &axis, &count,
		)
	case tensor.OpCacheStore:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelF32ToBf16], count, &input, &output, &count)
	case tensor.OpCacheAppend:
		attributes := runtimeAttributes.(tensor.CacheAppendAttributes)
		if attributes.Axis+1 != uint32(node.Shape.Rank) {
			return errors.New("invalid cache append attributes")
		}
		left := pointers.input(0)
		right := pointers.input(1)
		leftCount, rightCount := shapeCount32(node.Inputs[0].Shape), shapeCount32(node.Inputs[1].Shape)
		outputCount := shapeCount32(node.Shape)
		// A BF16 cache copies its rows as they are and rounds the appended F32 rows to BF16.
		copyKernel, appendKernel := kernelCopyF32, kernelCopyTokenOffsetF32
		if node.Type == dtype.BF16 {
			copyKernel, appendKernel = kernelCopyBf16, kernelCopyTokenOffsetBf16CacheF32
		}
		if output != left {
			if err := launch1DABI(
				state, functions[copyKernel], leftCount, &left, &output, &leftCount,
			); err != nil {
				return err
			}
		}
		inner := uint64(1)
		for dimension := uint32(0); dimension < attributes.Axis; dimension++ {
			if inner > math.MaxUint64/node.Shape.Dims[dimension] {
				return errors.New("cache append offset overflows")
			}
			inner *= node.Shape.Dims[dimension]
		}
		if inner != 0 && uint64(attributes.Offset) > math.MaxUint64/inner {
			return errors.New("cache append offset overflows")
		}
		offset := uint64(attributes.Offset) * inner
		if offset > uint64(outputCount) || uint64(rightCount) > uint64(outputCount)-offset {
			return errors.New("cache append range exceeds capacity")
		}
		// destination base stays fixed; the row offset is device-resident so
		// decode launches stay byte-identical across steps
		offsetPointer := pointers.attribute
		if offsetPointer == 0 {
			return errors.New("cache append offset storage is unavailable")
		}
		innerCount, err := uint32Checked(inner, "cache append inner size")
		if err != nil {
			return err
		}
		return launch1DABI(
			state, functions[appendKernel], rightCount,
			&right, &output, &offsetPointer, &innerCount, &rightCount,
		)
	default:
		return fmt.Errorf("unsupported CUDA operation %s", node.Op)
	}
}
