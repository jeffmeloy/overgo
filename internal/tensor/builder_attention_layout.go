package tensor

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/tensor/dtype"
)

const (
	UnitScale         = float32(1)
	NegativeUnitScale = -UnitScale
)

// AttentionF32PanelWidth is the native memory-efficient attention register limit.
// Wider heads use 128-key panels and global output accumulation.
// Reconsider this boundary when admitting another source attention policy.
const AttentionF32PanelWidth = 128

// EightBitAttentionWidth is the head width the 8-bit attention computes (AttentionAttributes.EightBit).
const EightBitAttentionWidth = 128

// Reshape: changes only logical dimensions and preserves contiguous order
func (b *Builder) Reshape(input *Tensor, dimensions ...uint64) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil {
		b.setError(errors.New("reshape input is nil"))
		return nil
	}
	shape, err := NewShape(dimensions...)
	if err != nil {
		b.setError(err)
		return nil
	}
	inputElements, err := input.Shape.Elements()
	if err != nil {
		b.setError(err)
		return nil
	}
	outputElements, err := shape.Elements()
	if err != nil {
		b.setError(err)
		return nil
	}
	if inputElements != outputElements {
		b.setError(fmt.Errorf("reshape changes element count from %d to %d", inputElements, outputElements))
		return nil
	}
	return b.add("", input.Type, shape, OpReshape, []*Tensor{input}, nil)
}

// Transpose2D materializes transpose of contiguous rank-2 tensor
func (b *Builder) Transpose2D(input *Tensor) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil || input.Shape.Rank != 2 {
		b.setError(errors.New("Transpose2D requires a rank-2 input"))
		return nil
	}
	shape, err := NewShape(input.Shape.Dims[1], input.Shape.Dims[0])
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add("", input.Type, shape, OpTranspose2D, []*Tensor{input}, nil)
}

// GroupSlice: extracts equally-strided groups from dimension zero; input
// rank must be 2 or 3 and result prepends [width, groups] to input's
// remaining dimensions
func (b *Builder) GroupSlice(
	input *Tensor,
	offset, width, groups, stride uint64,
) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil || (input.Shape.Rank != 2 && input.Shape.Rank != 3) {
		b.setError(errors.New("GroupSlice requires a rank-2/3 input"))
		return nil
	}
	if width == 0 || groups == 0 || stride < width ||
		groups-1 > (math.MaxUint64-offset-width)/stride ||
		offset+(groups-1)*stride+width > input.Shape.Dims[0] {
		b.setError(errors.New("GroupSlice range exceeds input dimension zero"))
		return nil
	}
	dimensions := []uint64{width, groups, input.Shape.Dims[1]}
	if input.Shape.Rank == 3 {
		dimensions = append(dimensions, input.Shape.Dims[2])
	}
	shape, err := NewShape(dimensions...)
	if err != nil {
		b.setError(err)
		return nil
	}
	storage := input.Type
	if (input.Op == OpMulMat || input.Op == OpCacheStore) && storage == dtype.F16 {
		storage = dtype.F32
	}
	return b.add(
		"",
		storage,
		shape,
		OpGroupSlice,
		[]*Tensor{input},
		GroupSliceAttributes{Offset: offset, Width: width, Groups: groups, Stride: stride},
	)
}

// FlatSlice: copies contiguous element range and gives it requested
// logical shape
func (b *Builder) FlatSlice(input *Tensor, offset uint64, dimensions ...uint64) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil {
		b.setError(errors.New("FlatSlice input is nil"))
		return nil
	}
	shape, err := NewShape(dimensions...)
	if err != nil {
		b.setError(err)
		return nil
	}
	inputElements, inputErr := input.Shape.Elements()
	outputElements, outputErr := shape.Elements()
	if inputErr != nil || outputErr != nil {
		b.setError(errors.Join(inputErr, outputErr))
		return nil
	}
	if offset > inputElements || outputElements > inputElements-offset {
		b.setError(errors.New("FlatSlice range exceeds input storage"))
		return nil
	}
	return b.add(
		"",
		input.Type,
		shape,
		OpFlatSlice,
		[]*Tensor{input},
		FlatSliceAttributes{Offset: offset},
	)
}

// CompressedAttention: raw plus reconstructed compressed attention.
func (b *Builder) CompressedAttention(
	query, cacheKV, cachePositions, sinks, compressorKV, compressorScore, compressorNorm,
	indexerQuery, indexerWeights, indexerKV, indexerScore, indexerNorm *Tensor,
	attributes CompressedAttentionAttributes,
) *Tensor {
	if b.err != nil {
		return nil
	}
	if query == nil || cacheKV == nil || cachePositions == nil || sinks == nil ||
		query.Type != dtype.F32 || cacheKV.Type != dtype.F32 || cachePositions.Type != dtype.F32 || sinks.Type != dtype.F32 ||
		query.Shape.Rank != 3 || cacheKV.Shape.Rank != 3 || sinks.Shape.Rank != 1 ||
		cacheKV.Shape.Dims[0] != query.Shape.Dims[0] || cacheKV.Shape.Dims[1] != 1 ||
		cachePositions.Shape != MustShape(1, 1, cacheKV.Shape.Dims[2]) ||
		sinks.Shape.Dims[0] != query.Shape.Dims[1] ||
		len(attributes.Positions) != int(query.Shape.Dims[2]) ||
		attributes.Heads != uint32(query.Shape.Dims[1]) || attributes.Window == 0 ||
		attributes.RotaryDimensions == 0 || attributes.RotaryDimensions%2 != 0 ||
		uint64(attributes.RotaryDimensions) > query.Shape.Dims[0] ||
		attributes.FrequencyBase <= 0 || attributes.FrequencyScale <= 0 || attributes.NormEpsilon <= 0 ||
		!attributes.Ratio.Valid() {
		b.setError(errors.New("compressed attention metadata or base inputs are invalid"))
		return nil
	}
	inputs := []*Tensor{query, cacheKV, cachePositions, sinks}
	tokens := cacheKV.Shape.Dims[2]
	if attributes.Ratio.Enabled() {
		coefficient := attributes.Ratio.KVWidthMultiplier()
		if compressorKV == nil || compressorScore == nil || compressorNorm == nil ||
			compressorKV.Type != dtype.F32 || compressorScore.Type != dtype.F32 || compressorNorm.Type != dtype.F32 ||
			compressorKV.Shape != MustShape(coefficient*query.Shape.Dims[0], 1, tokens) ||
			!compressorScore.Shape.Equal(compressorKV.Shape) ||
			compressorNorm.Shape != MustShape(query.Shape.Dims[0]) {
			b.setError(errors.New("compressed-attention compressor inputs are invalid"))
			return nil
		}
		inputs = append(inputs, compressorKV, compressorScore, compressorNorm)
	}
	if attributes.Ratio.UsesIndexer() {
		if attributes.IndexerHeads == 0 || attributes.IndexerTopK == 0 ||
			indexerQuery == nil || indexerWeights == nil || indexerKV == nil || indexerScore == nil || indexerNorm == nil ||
			indexerQuery.Type != dtype.F32 || indexerWeights.Type != dtype.F32 || indexerKV.Type != dtype.F32 ||
			indexerScore.Type != dtype.F32 || indexerNorm.Type != dtype.F32 ||
			indexerQuery.Shape.Rank != 3 || indexerQuery.Shape.Dims[1] != uint64(attributes.IndexerHeads) ||
			indexerQuery.Shape.Dims[2] != query.Shape.Dims[2] ||
			indexerWeights.Shape != MustShape(uint64(attributes.IndexerHeads), query.Shape.Dims[2]) ||
			indexerKV.Shape != MustShape(2*indexerQuery.Shape.Dims[0], 1, tokens) ||
			!indexerScore.Shape.Equal(indexerKV.Shape) || indexerNorm.Shape != MustShape(indexerQuery.Shape.Dims[0]) {
			b.setError(errors.New("compressed-attention indexer inputs are invalid"))
			return nil
		}
		inputs = append(inputs, indexerQuery, indexerWeights, indexerKV, indexerScore, indexerNorm)
	}
	attributes.Positions = slices.Clone(attributes.Positions)
	return b.add("", dtype.F32, query.Shape, OpCompressedAttention, inputs, attributes)
}

// SparseAttentionWithOffset: optional causal suffix attention.
func (b *Builder) SparseAttentionWithOffset(
	query, key, value, indices *Tensor,
	scale float32,
	causal bool,
	queryStart uint32,
) *Tensor {
	if b.err != nil {
		return nil
	}
	if query == nil || key == nil || value == nil || indices == nil {
		b.setError(errors.New("SparseAttention input is nil"))
		return nil
	}
	if query.Type != dtype.F32 || key.Type != dtype.F32 || value.Type != dtype.F32 || indices.Type != dtype.F32 {
		b.setError(errors.New("SparseAttention requires F32 inputs"))
		return nil
	}
	if query.Shape.Rank != 3 || key.Shape.Rank != 3 || value.Shape.Rank != 3 || indices.Shape.Rank != 2 {
		b.setError(errors.New("SparseAttention requires rank-3 Q/K/V and rank-2 indices"))
		return nil
	}
	if query.Shape.Dims[0] != key.Shape.Dims[0] ||
		key.Shape.Dims[1] != value.Shape.Dims[1] ||
		key.Shape.Dims[2] != value.Shape.Dims[2] ||
		query.Shape.Dims[1]%key.Shape.Dims[1] != 0 ||
		indices.Shape.Dims[0] == 0 || indices.Shape.Dims[0] > key.Shape.Dims[2] ||
		indices.Shape.Dims[1] != query.Shape.Dims[2] {
		b.setError(errors.New("SparseAttention input shapes are incompatible"))
		return nil
	}
	if uint64(queryStart) > key.Shape.Dims[2] ||
		query.Shape.Dims[2] > key.Shape.Dims[2]-uint64(queryStart) {
		b.setError(errors.New("SparseAttention query range exceeds KV tokens"))
		return nil
	}
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		b.setError(errors.New("SparseAttention scale must be finite"))
		return nil
	}
	shape, err := NewShape(value.Shape.Dims[0], query.Shape.Dims[1], query.Shape.Dims[2])
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add(
		"", dtype.F32, shape, OpSparseAttention,
		[]*Tensor{query, key, value, indices},
		SparseAttentionAttributes{Scale: scale, Causal: causal, QueryStart: queryStart},
	)
}

// IndexerScore: causal DSA head-reduced scores.
func (b *Builder) IndexerScore(
	query, key, weights *Tensor,
	scale float32,
	queryStart uint32,
) *Tensor {
	if b.err != nil {
		return nil
	}
	if query == nil || key == nil || weights == nil || query.Type != dtype.F32 ||
		key.Type != dtype.F32 || weights.Type != dtype.F32 {
		b.setError(errors.New("IndexerScore requires F32 inputs"))
		return nil
	}
	if query.Shape.Rank != 3 || key.Shape.Rank != 3 || weights.Shape.Rank != 2 ||
		query.Shape.Dims[0] != key.Shape.Dims[0] || key.Shape.Dims[1] != 1 ||
		weights.Shape.Dims[0] != query.Shape.Dims[1] ||
		weights.Shape.Dims[1] != query.Shape.Dims[2] ||
		uint64(queryStart) > key.Shape.Dims[2] ||
		query.Shape.Dims[2] > key.Shape.Dims[2]-uint64(queryStart) {
		b.setError(errors.New("IndexerScore input shapes are incompatible"))
		return nil
	}
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		b.setError(errors.New("IndexerScore scale must be finite"))
		return nil
	}
	shape, err := NewShape(key.Shape.Dims[2], query.Shape.Dims[2])
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add("", dtype.F32, shape, OpIndexerScore, []*Tensor{query, key, weights},
		IndexerScoreAttributes{Scale: scale, QueryStart: queryStart})
}

type attentionOptions struct {
	bias, sinks, blockIDs *Tensor
	keyBias               *Tensor
	scale, softcap        float32
	maxALiBiBias          float32
	causal                bool
	symmetricWindow       bool
	relativeBidirectional bool
	chunkedWindow         bool
	naiveF32              bool
	memoryEfficientF32    bool
	nativeMath            bool
	tensorCores           bool
	nonCausalFlash        bool
	eightBit              bool
	scoresInRegisters     bool
	int8                  bool
	routed                RoutedAttention
	queryStart, window    uint32
}

// AttentionOptions: attention graph controls.
type AttentionOptions struct {
	// NativeMath selects source F32 matrix and softmax arithmetic.
	NativeMath            bool
	Bias                  *Tensor
	Sinks                 *Tensor
	BlockIDs              *Tensor
	KeyBias               *Tensor
	Scale                 float32
	Softcap               float32
	MaxALiBiBias          float32
	Causal                bool
	SymmetricWindow       bool
	RelativeBidirectional bool
	ChunkedWindow         bool
	QueryStart            uint32
	Window                uint32
	// NaiveF32: route dense F32 attention through the per-query online kernel
	// (skip the blas-chunked scores path) for reference-parity reductions.
	NaiveF32 bool
	// MemoryEfficientF32 selects the native wide-head F32 panel arithmetic.
	MemoryEfficientF32 bool
	// TensorCores admits a prompt's causal attention to the half-precision tensor-core kernel (AttentionAttributes.TensorCores).
	TensorCores bool
	// NonCausalFlash selects the tensor-core path for unmasked 64-channel
	// heads or 96-channel MMQ self-attention with optional block IDs.
	NonCausalFlash bool
	// EightBit computes the attention in 8 bits (AttentionAttributes.EightBit).
	EightBit bool
	// ScoresInRegisters keeps a BF16 attention's scores in registers (AttentionAttributes.ScoresInRegisters).
	ScoresInRegisters bool
	// Int8 computes the attention as comfy_kitchen's int8_attention does (AttentionAttributes.Int8).
	Int8 bool
	// Routed attends through routed key blocks (AttentionAttributes.Routed).
	Routed RoutedAttention
}

// NativeAttentionSoftmaxWidth bounds the native F32 reductions validated through the source prompt limit.
// Reconsider the bound with native fixtures beyond the MOSS pipeline's 4096-token contract.
const NativeAttentionSoftmaxWidth = 4096

// AttentionWithOptions: typed attention construction.
func (b *Builder) AttentionWithOptions(
	query, key, value *Tensor,
	options AttentionOptions,
) *Tensor {
	if options.Window == 0 &&
		(options.SymmetricWindow || options.ChunkedWindow || options.BlockIDs != nil && !options.NonCausalFlash) {
		b.setError(errors.New("attention window must be positive"))
		return nil
	}
	return b.buildAttention(query, key, value, attentionOptions{
		bias: options.Bias, sinks: options.Sinks, blockIDs: options.BlockIDs,
		keyBias: options.KeyBias,
		scale:   options.Scale, softcap: options.Softcap, maxALiBiBias: options.MaxALiBiBias,
		causal: options.Causal, symmetricWindow: options.SymmetricWindow,
		relativeBidirectional: options.RelativeBidirectional,
		chunkedWindow:         options.ChunkedWindow, queryStart: options.QueryStart,
		window: options.Window, naiveF32: options.NaiveF32, memoryEfficientF32: options.MemoryEfficientF32,
		nativeMath:        options.NativeMath,
		tensorCores:       options.TensorCores,
		nonCausalFlash:    options.NonCausalFlash,
		eightBit:          options.EightBit,
		scoresInRegisters: options.ScoresInRegisters,
		int8:              options.Int8,
		routed:            options.Routed,
	})
}

// AttentionWithOffset: query suffix at queryStart in cached key/value sequence.
func (b *Builder) buildAttention(
	query, key, value *Tensor,
	options attentionOptions,
) *Tensor {
	if b.err != nil {
		return nil
	}
	if query == nil || key == nil || value == nil {
		b.setError(errors.New("attention input is nil"))
		return nil
	}
	// F32 queries read a BF16 cache's keys and values on the decode, tensor-core and online kernels, which widen each as
	// they read it; the other attention paths read F32 alone.
	bf16Cache := query.Type == dtype.F32 && key.Type == dtype.BF16 && value.Type == dtype.BF16
	if (query.Type != key.Type || query.Type != value.Type) && !bf16Cache {
		b.setError(errors.New("attention input types differ"))
		return nil
	}
	if bf16Cache && (options.naiveF32 || options.memoryEfficientF32 || options.nativeMath) {
		b.setError(errors.New("attention over a BF16 cache takes the decode, tensor-core or online kernel"))
		return nil
	}
	if options.memoryEfficientF32 && (query.Type != dtype.F32 || options.naiveF32 ||
		options.causal || options.symmetricWindow || options.relativeBidirectional || options.chunkedWindow ||
		options.queryStart != 0 || options.window != 0 || options.softcap != 0 || options.maxALiBiBias != 0 ||
		options.bias != nil || options.sinks != nil || options.blockIDs != nil || query.Shape.Dims[0] <= AttentionF32PanelWidth) {
		b.setError(errors.New("memory-efficient F32 attention requires unmasked F32 heads wider than 128 channels"))
		return nil
	}
	if (query.Shape.Rank != 3 && query.Shape.Rank != 4) ||
		query.Shape.Rank != key.Shape.Rank || query.Shape.Rank != value.Shape.Rank {
		b.setError(errors.New("attention inputs must have matching rank 3 or 4"))
		return nil
	}
	if query.Shape.Dims[0] != key.Shape.Dims[0] {
		b.setError(errors.New("attention query/key widths differ"))
		return nil
	}
	if options.nativeMath && (query.Type != dtype.F32 || options.naiveF32 || options.memoryEfficientF32 ||
		options.symmetricWindow || options.relativeBidirectional || options.chunkedWindow ||
		options.queryStart != 0 || options.window != 0 || options.softcap != 0 || options.maxALiBiBias != 0 ||
		options.bias != nil || options.sinks != nil || options.blockIDs != nil || options.keyBias != nil ||
		key.Shape.Dims[PairedExtent] > NativeAttentionSoftmaxWidth || math.IsInf(float64(options.scale), 0) || math.IsNaN(float64(options.scale))) {
		b.setError(fmt.Errorf("native math attention requires F32 inputs, at most %d keys, finite scale and only an optional causal mask", NativeAttentionSoftmaxWidth))
		return nil
	}
	if key.Shape.Dims[1] != value.Shape.Dims[1] {
		b.setError(errors.New("attention key/value head counts differ"))
		return nil
	}
	if key.Shape.Dims[2] != value.Shape.Dims[2] {
		b.setError(errors.New("attention key/value token counts differ"))
		return nil
	}
	if query.Shape.Rank == 4 &&
		(query.Shape.Dims[3] != key.Shape.Dims[3] || key.Shape.Dims[3] != value.Shape.Dims[3]) {
		b.setError(errors.New("attention sequence counts differ"))
		return nil
	}
	queryRangeExceeds := uint64(options.queryStart) > key.Shape.Dims[2] ||
		uint64(options.queryStart) <= key.Shape.Dims[2] &&
			query.Shape.Dims[2] > key.Shape.Dims[2]-uint64(options.queryStart)
	if queryRangeExceeds && (options.causal || options.queryStart != 0) {
		b.setError(fmt.Errorf(
			"attention query range [%d,%d) exceeds key/value token count %d",
			options.queryStart,
			uint64(options.queryStart)+query.Shape.Dims[2],
			key.Shape.Dims[2],
		))
		return nil
	}
	if query.Shape.Dims[1]%key.Shape.Dims[1] != 0 {
		b.setError(errors.New("attention query head count is not divisible by KV head count"))
		return nil
	}
	if options.scale <= 0 {
		b.setError(errors.New("attention scale must be positive"))
		return nil
	}
	if options.softcap < 0 || math.IsNaN(float64(options.softcap)) ||
		math.IsInf(float64(options.softcap), 0) {
		b.setError(errors.New("attention softcap must be finite and non-negative"))
		return nil
	}
	if options.maxALiBiBias < 0 || math.IsNaN(float64(options.maxALiBiBias)) ||
		math.IsInf(float64(options.maxALiBiBias), 0) {
		b.setError(errors.New("attention ALiBi bias must be finite and non-negative"))
		return nil
	}
	if options.symmetricWindow &&
		(options.causal || options.queryStart != 0 || query.Shape.Dims[2] != key.Shape.Dims[2]) {
		b.setError(errors.New("symmetric-window attention requires a full bidirectional sequence"))
		return nil
	}
	var relativeBuckets uint32
	if options.bias != nil {
		if options.maxALiBiBias > 0 {
			b.setError(errors.New("attention cannot combine learned relative bias and ALiBi"))
			return nil
		}
		if options.window != 0 {
			b.setError(errors.New("relative-bias attention cannot use a window"))
			return nil
		}
		if options.bias.Type != query.Type || options.bias.Shape.Rank != 2 ||
			options.bias.Shape.Dims[0] != query.Shape.Dims[1] ||
			options.bias.Shape.Dims[1] < 4 || options.bias.Shape.Dims[1]%2 != 0 ||
			options.bias.Shape.Dims[1] > math.MaxUint32 {
			b.setError(errors.New("attention relative bias must have shape [query heads, even buckets >= 4]"))
			return nil
		}
		relativeBuckets = uint32(options.bias.Shape.Dims[1])
	}
	if options.relativeBidirectional && options.bias == nil {
		b.setError(errors.New("bidirectional relative attention requires learned bias"))
		return nil
	}
	if options.sinks != nil {
		if options.bias != nil {
			b.setError(errors.New("attention cannot combine learned relative bias and sinks"))
			return nil
		}
		if options.sinks.Type != query.Type || options.sinks.Shape.Rank != 1 ||
			options.sinks.Shape.Dims[0] != query.Shape.Dims[1] {
			b.setError(errors.New("attention sinks must have shape [query heads]"))
			return nil
		}
	}
	if options.blockIDs != nil &&
		(options.blockIDs.Type != query.Type || options.blockIDs.Shape.Rank != 1 ||
			options.blockIDs.Shape.Dims[0] != key.Shape.Dims[2]) {
		b.setError(errors.New("attention block IDs must have shape [key tokens] and match input type"))
		return nil
	}
	if options.keyBias != nil &&
		(options.keyBias.Type != query.Type || options.keyBias.Shape.Rank != 1 ||
			options.keyBias.Shape.Dims[0] != key.Shape.Dims[2]) {
		b.setError(errors.New("attention key bias must have shape [key tokens] and match input type"))
		return nil
	}
	dimensions := []uint64{value.Shape.Dims[0], query.Shape.Dims[1], query.Shape.Dims[2]}
	if query.Shape.Rank == 4 {
		dimensions = append(dimensions, query.Shape.Dims[3])
	}
	shape, err := NewShape(dimensions...)
	if err != nil {
		b.setError(err)
		return nil
	}
	inputs := []*Tensor{query, key, value}
	if options.bias != nil {
		inputs = append(inputs, options.bias)
	} else if options.sinks != nil {
		inputs = append(inputs, options.sinks)
	}
	if options.blockIDs != nil {
		inputs = append(inputs, options.blockIDs)
	}
	// keyBias is always the FINAL optional input; parsers walk from index 3 in
	// this same order (bias|sinks, blockIDs, keyBias) driven by the flags.
	if options.keyBias != nil {
		inputs = append(inputs, options.keyBias)
	}
	imageHeads := b.mulMatCompute == MulMatComputeMMQ && query.Shape.Dims[0] == 96 && query.Shape.Rank == 3 &&
		query.Shape.Equal(key.Shape) && query.Shape.Equal(value.Shape) && options.bias == nil && options.sinks == nil && options.keyBias == nil
	if options.nonCausalFlash && (query.Type != dtype.F32 || key.Type != dtype.F32 ||
		!imageHeads && (query.Shape.Dims[0] != 64 || value.Shape.Dims[0] != 64 || len(inputs) != 3) || options.causal || options.window != 0 ||
		options.queryStart != 0 || options.softcap != 0 || options.maxALiBiBias != 0 ||
		options.nativeMath || options.naiveF32 || options.scoresInRegisters || key.Op == OpCacheAppend) {
		b.setError(errors.New("non-causal flash attention requires unmasked 64-channel F32 heads or 96-channel MMQ self-attention"))
		return nil
	}
	if options.eightBit && (query.Type != dtype.F32 || key.Type != dtype.F32 || value.Type != dtype.F32 ||
		query.Shape.Dims[0] != EightBitAttentionWidth || value.Shape.Dims[0] != EightBitAttentionWidth ||
		options.causal || options.symmetricWindow || options.chunkedWindow || options.queryStart != 0 || options.window != 0 ||
		options.softcap != 0 || options.maxALiBiBias != 0 || options.bias != nil || options.sinks != nil ||
		options.blockIDs != nil || options.naiveF32 || options.memoryEfficientF32 || options.nativeMath ||
		options.tensorCores || key.Op == OpCacheAppend) {
		b.setError(fmt.Errorf("8-bit attention requires F32 heads of %d channels over every key, with no mask but a key bias", EightBitAttentionWidth))
		return nil
	}
	if options.int8 && (query.Type != dtype.F32 || key.Type != dtype.F32 || value.Type != dtype.F32 ||
		query.Shape.Dims[0] != EightBitAttentionWidth || key.Shape.Dims[0] != EightBitAttentionWidth ||
		value.Shape.Dims[0] != EightBitAttentionWidth || options.eightBit || options.scoresInRegisters ||
		options.causal || options.symmetricWindow || options.chunkedWindow || options.queryStart != 0 || options.window != 0 ||
		options.softcap != 0 || options.maxALiBiBias != 0 || options.bias != nil || options.sinks != nil ||
		options.blockIDs != nil || options.keyBias != nil || options.naiveF32 || options.memoryEfficientF32 ||
		options.nativeMath || options.tensorCores || key.Op == OpCacheAppend) {
		b.setError(fmt.Errorf("int8 attention requires F32 heads of %d channels over every key, with no mask", EightBitAttentionWidth))
		return nil
	}
	if routed := options.routed; routed != (RoutedAttention{}) {
		blocks := (query.Shape.Dims[2] + RoutedAttentionBlock - 1) / RoutedAttentionBlock
		if !(routed.Tau > 0) ||
			uint64(routed.SinkKeyBlocks) > blocks || routed.SinkQueryBlocks[0] > routed.SinkQueryBlocks[1] || uint64(routed.SinkQueryBlocks[1]) > blocks ||
			query.Type != dtype.F32 || key.Type != dtype.F32 || value.Type != dtype.F32 || query.Shape.Rank != 3 ||
			query.Shape != key.Shape || query.Shape != value.Shape || query.Shape.Dims[0] != EightBitAttentionWidth ||
			options.eightBit || options.scoresInRegisters ||
			options.causal || options.symmetricWindow || options.chunkedWindow || options.queryStart != 0 || options.window != 0 ||
			options.softcap != 0 || options.maxALiBiBias != 0 || options.bias != nil || options.sinks != nil ||
			options.blockIDs != nil || options.keyBias != nil || options.naiveF32 || options.memoryEfficientF32 ||
			options.nativeMath || key.Op == OpCacheAppend {
			b.setError(fmt.Errorf("routed attention is an unmasked self-attention over F32 heads of %d channels, its sinks within its blocks", EightBitAttentionWidth))
			return nil
		}
	}
	var keyValueTokens uint32
	if key.Op == OpCacheAppend {
		appendAttributes, ok := key.Attrs.(CacheAppendAttributes)
		if !ok || len(key.Inputs) != 2 || appendAttributes.Axis >= uint32(key.Shape.Rank) {
			b.setError(errors.New("attention cache append range is invalid"))
			return nil
		}
		added := key.Inputs[1].Shape.Dims[appendAttributes.Axis]
		if added > math.MaxUint32 ||
			uint64(appendAttributes.Offset)+added > math.MaxUint32 {
			b.setError(errors.New("attention cache append range is invalid"))
			return nil
		}
		keyValueTokens = appendAttributes.Offset + uint32(added)
	}
	return b.add(
		"",
		query.Type,
		shape,
		OpAttention,
		inputs,
		AttentionAttributes{
			NativeMath: options.nativeMath,
			Scale:      options.scale, Softcap: options.softcap, MaxALiBiBias: options.maxALiBiBias,
			Causal:                options.causal,
			HasSinks:              options.sinks != nil,
			HasBlockMask:          options.blockIDs != nil,
			SymmetricWindow:       options.symmetricWindow,
			ChunkedWindow:         options.chunkedWindow,
			QueryStart:            options.queryStart,
			KeyValueTokens:        keyValueTokens,
			Window:                options.window,
			RelativeBuckets:       relativeBuckets,
			RelativeBidirectional: options.relativeBidirectional,
			HasKeyBias:            options.keyBias != nil,
			NaiveF32:              options.naiveF32,
			MemoryEfficientF32:    options.memoryEfficientF32,
			MMQ:                   b.mulMatCompute == MulMatComputeMMQ,
			TensorCores:           options.tensorCores || options.nonCausalFlash || b.mulMatCompute == MulMatComputeMMQ,
			NonCausalFlash:        options.nonCausalFlash,
			EightBit:              options.eightBit,
			ScoresInRegisters:     options.scoresInRegisters,
			Int8:                  options.int8,
			Routed:                options.routed,
		},
	)
}
