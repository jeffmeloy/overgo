package tensor

import (
	"cmp"
	"errors"
	"fmt"
	"math"

	"overgo/internal/tensor/dtype"
)

const maxExactFloat32Integer = 1 << 24

// MaxTopKPairs: bounded device candidate width.
const MaxTopKPairs = uint32(64)

// Op: identifies typed graph operation
type Op uint16

const (
	OpInput Op = iota
	OpAdd
	OpMultiply
	OpScale
	OpRMSNorm
	OpSoftmax
	OpSiLU
	OpMulMat
	OpGetRows
	OpRoPENeoX
	OpReshape
	OpAttention
	OpConcat
	OpRoPENormal
	OpSigmoid
	OpSoftplus
	OpL2Norm
	OpSSMConv
	OpSSMScan
	OpGatedDeltaNet
	OpTranspose2D
	OpGroupSlice
	OpFlatSlice
	OpRoPEMulti
	OpGELU
	OpLayerNorm
	OpReLUSquared
	OpXIELU
	OpMoE
	OpRepeatHeads
	OpClamp
	OpGroupedMulMat
	OpTanh
	OpExp
	OpGatedLinearAttention
	OpWKV6
	OpSumRows
	OpWKV7
	OpFWHT
	OpTopK
	OpGatherLast
	OpSparseAttention
	OpIndexerScore
	OpReLU
	OpConv1DSame
	OpGroupNorm
	OpHyperConnectionInit
	OpHyperConnectionPre
	OpHyperConnectionPost
	OpHyperConnectionHead
	OpCompressedAttention
	OpLoRAMerge
	OpDivide
	OpBF16Round
	OpGELUErf
	OpConv2D
	OpWindowPartition2D
	OpWindowUnpartition2D
	OpSAMAttention
	OpTopKPairs
	OpTopKPartials
	OpCacheAppend
	OpMADNorm
	OpAtan
	OpPixelShuffle2D
	// OpSignedSqrt preserves sign while taking the square root of a floored magnitude.
	OpSignedSqrt
	// OpGatedDeltaConv convolves a gated-delta layer's qkv rows over its history, with the SiLU and the query and key
	// heads' L2 norms, and keeps the window after each token (Builder.GatedDeltaConv) or after the last
	// (Builder.GatedDeltaPromptConv).
	OpGatedDeltaConv
	// OpGatedDeltaGates projects a gated-delta layer's decay gate and beta from its input (Builder.GatedDeltaGates).
	OpGatedDeltaGates
	// OpQSAAttention is Strata's QSA layer between its projections over a per-sequence state (Builder.QSAAttention).
	OpQSAAttention
	// OpGatedDeltaWindowConv is Strata's gdn_conv_l2_multi over a window, the history left
	// (Builder.GatedDeltaWindowConv).
	OpGatedDeltaWindowConv
	// OpGatedDeltaWindowStep is Strata's gdn_step_norm_multi over a window, the state left (Builder.GatedDeltaWindowStep).
	OpGatedDeltaWindowStep
	// OpGatedDeltaCommit is Strata's gdn_conv_commit and gdn_step_commit, in place over a kept count
	// (Builder.GatedDeltaCommit).
	OpGatedDeltaCommit
	// OpQSACommit is Strata's commit of a QSA layer's indexer, in place (Builder.QSACommit).
	OpQSACommit
	// OpCopyIndexed is Strata's copy_indexed, in place (Builder.CopyIndexed).
	OpCopyIndexed
	// OpCellAttention is an attention layer over Strata's int8 K/V cells, appended in place (Builder.CellAttention).
	OpCellAttention
	// OpCacheStore holds a cache's F32 rows at the cache's type (Builder.StoreCache).
	OpCacheStore
	// OpMOSSSituHalves is MOSS's SiTU of a gate-and-up product's halves as comfy_kitchen's int8 quantizer computes it
	// (Builder.MOSSSituHalves).
	OpMOSSSituHalves
)

// GatedDeltaConvAttributes declares a gated-delta layer's state width, its key and value heads, the epsilon of its
// query and key heads' L2 norms, and whether it keeps only the window after its last token (a prompt's).
type GatedDeltaConvAttributes struct {
	StateWidth, KeyHeads, ValueHeads uint32
	Epsilon                          float32
	LastWindow                       bool
}

// Layout is the output's layout for qkv's tokens and weights' kernel.
func (a GatedDeltaConvAttributes) Layout(kernel, tokens uint64) GatedDeltaConvLayout {
	return GatedDeltaConvLayout{
		StateWidth: uint64(a.StateWidth), KeyHeads: uint64(a.KeyHeads), ValueHeads: uint64(a.ValueHeads),
		Kernel: kernel, Tokens: tokens, LastWindow: a.LastWindow,
	}
}

// SignedSqrtAttributes declares the positive magnitude floor and preserves exact zero.
type SignedSqrtAttributes struct{ Minimum float32 }

type ScaleAttributes struct {
	Value float32
}

type ClampAttributes struct {
	Minimum float32
	Maximum float32
}

type RMSNormAttributes struct {
	MMQ     bool
	Epsilon float32
	Native  bool
	// NativeMean preserves the vectorized source reduction and rounded count ratio.
	NativeMean bool
	// DoubleSum accumulates F32 squares in F64 before the rounded square root and reciprocal.
	DoubleSum bool
}

// NativeMathAttributes selects native F32 scalar arithmetic instead of fast approximations.
type NativeMathAttributes struct{}

// NativeBF16Attributes preserves native BF16 linear output and 128-key attention panels.
// Unmarked BF16 rounding retains the existing F32 producer arithmetic.
type NativeBF16Attributes struct{}

type MADNormAttributes struct {
	Epsilon float32
}

type LayerNormAttributes struct {
	Epsilon float32
	MMQ     bool
}

type L2NormAttributes struct {
	Epsilon    float32
	NativeBF16 bool
}

type XIELUAttributes struct {
	AlphaN  float32
	AlphaP  float32
	Beta    float32
	Epsilon float32
}

// MulMatCompute selects backend arithmetic. Zero preserves exact F32 operands.
type MulMatCompute uint8

const (
	MulMatComputeExact MulMatCompute = iota
	MulMatComputeBF16TensorCore
	// MulMatComputeNativeTensorCore allows native arithmetic for resident
	// weights, including rounding F32 inputs to half precision or quantizing
	// them in blocks for integer dot products. F32 weights stay exact.
	MulMatComputeNativeTensorCore
	// MulMatComputeMMQ selects block Q8 products with the matching prompt
	// RMS reduction, rotary coefficients and half attention arithmetic.
	MulMatComputeMMQ
)

// nativeTensorCoreApplies reports the products that admit native arithmetic.
func nativeTensorCoreApplies(left, right dtype.Type) bool {
	return (left == dtype.F16 || left == dtype.BF16 || left == dtype.F8E4M3 || left.IsQuantized()) && right == dtype.F32
}

type MulMatAttributes struct {
	Compute MulMatCompute
	// StageQ8 keeps the activations of a grouped Q8 read in half precision.
	StageQ8 bool
	// PairedBF16 uses two 16-lane dot products for each 64-element group.
	PairedBF16 bool
}

type GetRowsAttributes struct {
	Rows []uint32
}

type RoPEAttributes struct {
	MMQ bool
	// NativeBF16 preserves native BF16 coefficients, products and sums.
	NativeBF16       bool
	Positions        []uint32
	RotaryDimensions uint32
	FrequencyBase    float32
	FrequencyScale   float32
	OriginalContext  uint32
	ExtFactor        float32
	AttentionFactor  float32
	BetaFast         float32
	BetaSlow         float32
}

type RoPEMultiAttributes struct {
	// NativeBF16 preserves native BF16 coefficients, products and sums.
	NativeBF16          bool
	Layout              RoPELayout
	InterleavedSections bool
	Positions           [4][]uint32
	Sections            [4]int32
	RotaryDimensions    uint32
	FrequencyBase       float32
	FrequencyScale      float32
}

type AttentionAttributes struct {
	MMQ bool
	// NativeMath preserves source F32 matrix and softmax arithmetic.
	NativeMath            bool
	Scale                 float32
	Softcap               float32
	MaxALiBiBias          float32
	Causal                bool
	HasSinks              bool
	HasBlockMask          bool
	SymmetricWindow       bool
	ChunkedWindow         bool
	QueryStart            uint32
	KeyValueTokens        uint32
	Window                uint32
	RelativeBuckets       uint32
	RelativeBidirectional bool
	// HasKeyBias: an additive per-key score bias [key tokens] is the final input,
	// added to QK^T before softmax (0.0 attended, large-negative to drop a pad
	// key). Ports adaptive runtime_causal_gqa_masked_bf16's per-key pad mask as an
	// additive bias so masked keys underflow to 0 probability; non-breaking (the
	// input and flag are absent for every existing caller).
	HasKeyBias bool
	// NaiveF32: route dense F32 attention through the per-query online kernel
	// (skip the blas-chunked scores path) so the reduction matches a reference
	// per-query two-pass attn_fwd; opt-in for F32 parity-critical towers.
	NaiveF32 bool
	// MemoryEfficientF32 uses native TF32x3 products and 128-key panel accumulation.
	MemoryEfficientF32 bool
	// TensorCores admits the half-precision kernel for causal prompts and explicit NonCausalFlash reads. Off, the
	// attention keeps its f32 paths: the kernel's products moved dense models' held-out quality (gemma-4-12B-it-fp8's
	// BBH 0.657 to 0.643, restored to 0.657 by the f32 path at the same commit, 2026-10-24), which a speed path may not.
	TensorCores bool
	// NonCausalFlash admits bidirectional attention independently of the prompt's tensor-core policy.
	NonCausalFlash bool
	// EightBit computes a non-causal attention over F32 heads of 128 channels in 8 bits, after SageAttention2: Q and
	// K, smoothed by its mean, in INT8 per 64-token block, P and V in FP8 E4M3, on the 8-bit tensor cores. A speed
	// choice: its error against exact attention is FP8's (eight-bit-attention/kernel).
	EightBit bool
	// ScoresInRegisters computes an attention the executor fuses into its BF16 kernel, over heads of 128 channels, with
	// its scores, softmax and output in registers (attention_registers_bf16_f32): the native BF16 kernel's arithmetic
	// without its shared score and probability tiles, a row's sums gathered over its quad, so its result differs from the
	// native kernel's at that rounding. A speed choice: MOSS's attention took 28.9 ms a layer at 12432 tokens in the
	// native kernel, 44% of a pass (moss-attention).
	ScoresInRegisters bool
	// Int8 computes a non-causal attention over F32 heads of 128 channels as comfy_kitchen's int8_attention does
	// (v0.2.40, after SageAttention), ComfyUI's attention where comfy_kitchen is installed: each value rounded to BF16,
	// Q and K rotated by a signed H128 and quantized to INT8 a scale per small group of rows, K first less a sampled
	// anchor key where that narrows its range, V in INT8 per channel, the probabilities in U8, both products on the
	// INT8 tensor cores, and the output rounded to BF16. ComfyUI's arithmetic, held to comfy_kitchen's bit for bit
	// (moss-attention-pass). With Routed set, the int8 kernel routes: K less the routed centre in place of an anchor,
	// each exact key block scored in INT8, each pooled one's term in F32 as Routed defines it.
	Int8 bool
	// Routed attends through routed key blocks where its Tau is set (RoutedAttention).
	Routed RoutedAttention
}

// RoutedAttentionBlock is the rows of a query block and of a key block of a routed attention.
const RoutedAttentionBlock = 64

// RoutedAttention is a self-attention over F32 heads of 128 channels that reads only some keys exactly, as ComfyUI's
// BlockSparseAttention does in its sol-attn mode (comfy_kitchen 0.2.42's sol_attn, arXiv 2607.24027; the concept, from
// its eager reference and its documentation, and none of its code). Rows are taken in blocks of RoutedAttentionBlock.
// A query block's centroid, the mean of its queries, scores every key block by that block's mean key less the mean of
// all block means. Every row of the query block reads a key block's keys exactly where that score clears Tau spreads
// of the scores, the spread estimated a channel at a time from the centroid and the variance of the block means; where
// the key block is its own or a neighbour; and where it is one of the first SinkKeyBlocks. A query block from
// SinkQueryBlocks[0] up to SinkQueryBlocks[1] reads every key exactly. Each key block left over stays in the softmax as
// one term every row of the query block shares: the centroid's score of its mean key, weighing its summed values and
// counting its rows. The zero value is no routing.
type RoutedAttention struct {
	Tau             float32
	SinkKeyBlocks   uint32
	SinkQueryBlocks [2]uint32
}

type Conv1DAttributes struct {
	Depthwise bool
}

type Conv2DAttributes struct {
	StrideX, StrideY                     uint32
	PadLeft, PadRight, PadTop, PadBottom uint32
	Depthwise, HasBias                   bool
	// WinogradF32 requires deterministic cuDNN Winograd with full F32 arithmetic.
	WinogradF32 bool
}

type Window2DAttributes struct {
	Width, Height, Window uint32
}

type PixelShuffle2DAttributes struct {
	Scale uint32
}

type SAMAttentionAttributes struct {
	Scale, RelativeScale float32
	SpatialSize          uint32
}

type GroupNormAttributes struct {
	Groups  uint32
	Epsilon float32
	// Native selects the source Welford reduction over planar channel groups.
	Native bool
}

type MoEAttributes struct {
	Compute            MulMatCompute
	Experts            uint32
	ExpertIndexDivisor uint32
	TopK               uint32
	NormalizeTopKProb  bool
	Scale              float32
	Routing            MoERouting
	Activation         MoEActivation
	Gated              bool
	FusedGateUp        bool
	HasSelectionBias   bool
	HasExpertScale     bool
	HasRouterBias      bool
	HasExpertBiases    bool
	HasSelectedExperts bool
	SwiGLUClamp        float32
	// Prompt marks a prompt read's node (Builder.SetPromptExperts), whose groups take the grouped products at any size.
	Prompt bool
	// TensorCores takes a prompt group's expert products in half precision on tensor cores (Strata's prefill): an expert
	// of enough routed rows dequantized to f16, its rows' products by cuBLAS; the architecture's PromptTensorCores.
	TensorCores bool
}

type HyperConnectionAttributes struct {
	HyperConnections   uint32
	SinkhornIterations uint32
	NormEpsilon        float32
	Epsilon            float32
}

// CompressionRatio: serialized layer compression policy.
type CompressionRatio uint32

const (
	CompressionNone    CompressionRatio = 0
	CompressionOverlap CompressionRatio = 4
	CompressionWide    CompressionRatio = 128
)

func (r CompressionRatio) Valid() bool {
	return r == CompressionNone ||
		r == CompressionOverlap ||
		r == CompressionWide
}

func (r CompressionRatio) Enabled() bool {
	return r != CompressionNone
}

func (r CompressionRatio) UsesIndexer() bool {
	return r == CompressionOverlap
}

func (r CompressionRatio) KVWidthMultiplier() uint64 {
	if r.UsesIndexer() {
		return 2
	}
	return 1
}

type CompressedAttentionAttributes struct {
	Positions        []uint32
	Ratio            CompressionRatio
	Window           uint32
	Heads            uint32
	IndexerHeads     uint32
	IndexerTopK      uint32
	RotaryDimensions uint32
	FrequencyBase    float32
	FrequencyScale   float32
	OriginalContext  uint32
	ExtFactor        float32
	AttentionFactor  float32
	BetaFast         float32
	BetaSlow         float32
	NormEpsilon      float32
}

type GatedDeltaNetAttributes struct {
	RepeatInterleave bool
	Chunked          bool
}

type GatedLinearAttentionAttributes struct {
	Scale float32
}

type MoERouting uint32

const (
	MoERoutingSoftmax MoERouting = iota + 1
	MoERoutingSigmoid
	MoERoutingSelectedSoftmax
	MoERoutingSqrtSoftplus
)

type MoEActivation uint32

const (
	MoEActivationNone MoEActivation = iota
	MoEActivationSiLU
	MoEActivationReLU
	MoEActivationGELU
	MoEActivationSwiGLUOAI
	MoEActivationReLUSquared
)

type RepeatHeadsAttributes struct {
	Heads uint32
}

type ConcatAttributes struct {
	Axis uint32
}

type GroupSliceAttributes struct {
	Offset uint64
	Width  uint64
	Groups uint64
	Stride uint64
}

type FlatSliceAttributes struct {
	Offset uint64
}

// CacheAppendAttributes: bounded logical append into capacity storage.
type CacheAppendAttributes struct {
	Axis   uint32
	Offset uint32
}

type TopKAttributes struct {
	K          uint32
	Chunk      uint32
	BlockSize  uint32
	QueryStart uint32
}

type SparseAttentionAttributes struct {
	Scale      float32
	Causal     bool
	QueryStart uint32
}

type IndexerScoreAttributes struct {
	Scale      float32
	QueryStart uint32
}

// Tensor: immutable graph node descriptor
type Tensor struct {
	ID     uint64
	Name   string
	Type   dtype.Type
	Shape  Shape
	Stride [MaxDimensions]uint64
	Op     Op
	Inputs []*Tensor
	Attrs  Attributes
}

// EmbeddedInputAttributes: immutable graph-owned F32 feed.
type EmbeddedInputAttributes struct {
	Data []float32
}

// LoRADefinition: one named adapter projection.
type LoRADefinition struct {
	AName, BName   string
	AShape, BShape Shape
	AData, BData   []float32
	Scale          float32
	Embedding      bool
}

// LoRAMergeAttributes: one adapter scale.
type LoRAMergeAttributes struct {
	Scale float32
}

// LowRankHook is the adapter a projection of the weight it is set for adds to its output the way a PEFT forward hook
// at BF16 does (model.ArithmeticTransformersBF16): Scale·Up(Down·x), its factors graph inputs at BF16, each product
// rounded to BF16 before the next step and the sum rounded once more.
type LowRankHook struct {
	Down, Up *Tensor
	Scale    float32
}

// Builder: graph constructor and validator.
type Builder struct {
	nextID           uint64
	nodes            []*Tensor
	err              error
	loras            map[string][]LoRADefinition
	loraInputs       map[string]*Tensor
	hooks            map[string]LowRankHook
	cacheAppend      *CacheAppendPlan
	mulMatCompute    MulMatCompute
	bf16Projections  map[string]bool
	bf16Inputs       map[*Tensor]*Tensor
	promptExperts    bool
	groupedQ8Columns uint64
	// freshPromptCells is the policy SetFreshPromptCells sets.
	freshPromptCells bool
}

// SetFreshPromptCells marks each cell attention built from now on to read a prompt chunk that starts the cells over
// the keys and values the chunk computed, unrounded, rather than the int8 cells it writes them to, where the executor's
// prompt attention takes the chunk (CellAttentionAttributes.FreshPrompt); every later read, a decode step's or a later
// chunk's, reads the cells.
func (b *Builder) SetFreshPromptCells(fresh bool) {
	b.freshPromptCells = fresh
}

// SetGroupedQ8Columns pairs a routed read's grouped experts with its
// full-width native Q8 projections. Zero clears it for the next branch.
// A selection head reading just the final token keeps decode arithmetic.
func (b *Builder) SetGroupedQ8Columns(columns uint64) {
	b.groupedQ8Columns = columns
}

// SetPromptExperts marks the routed-expert nodes built from now on as a prompt read's (MoEAttributes.Prompt): a read
// of a few tokens after a long one, whose experts the long read moved to host memory, which the q8 decode products read
// over the link inside their kernels and the grouped products hand to the CPU (a 16K Flash-Next prompt's last-turn
// header of 7 tokens, 183 ms against 68).
func (b *Builder) SetPromptExperts(prompt bool) {
	b.promptExperts = prompt
}

// CacheAppendPlan: logical range inside fixed-capacity cache storage.
type CacheAppendPlan struct {
	ActiveTokens         uint32
	SourceCapacityTokens uint32
	CapacityTokens       uint32
}

// CacheWriteMode: compiled cache topology.
type CacheWriteMode uint8

const (
	CacheWriteConcat CacheWriteMode = iota
	CacheWriteAppend
)

func NewBuilder() *Builder {
	return &Builder{nextID: 1}
}

func (b *Builder) Err() error {
	return b.err
}

// SetMulMatCompute sets graph-default projection arithmetic.
func (b *Builder) SetMulMatCompute(compute MulMatCompute) {
	if b.err != nil {
		return
	}
	if len(b.nodes) != 0 {
		b.setError(errors.New("mul_mat compute policy must be set before graph construction"))
		return
	}
	if compute > MulMatComputeMMQ {
		b.setError(fmt.Errorf("mul_mat compute policy %d is invalid", compute))
		return
	}
	b.mulMatCompute = compute
}

// SetCacheAppendPlan: fixed-capacity cache construction.
func (b *Builder) SetCacheAppendPlan(plan CacheAppendPlan) {
	if b.err != nil {
		return
	}
	if plan.SourceCapacityTokens == 0 {
		plan.SourceCapacityTokens = plan.CapacityTokens
	}
	if plan.CapacityTokens == 0 || plan.ActiveTokens >= plan.CapacityTokens ||
		plan.SourceCapacityTokens > plan.CapacityTokens ||
		plan.ActiveTokens > plan.SourceCapacityTokens {
		b.setError(errors.New("cache append plan is invalid"))
		return
	}
	b.cacheAppend = &plan
}

// CacheTokenOffset: configured logical offset or fallback.
func (b *Builder) CacheTokenOffset(fallback uint32) uint32 {
	if b != nil && b.cacheAppend != nil {
		return b.cacheAppend.ActiveTokens
	}
	return fallback
}

// CacheSourceCapacity: configured source storage width.
func (b *Builder) CacheSourceCapacity() (uint32, bool) {
	if b == nil || b.cacheAppend == nil {
		return 0, false
	}
	return b.cacheAppend.SourceCapacityTokens, true
}

func (b *Builder) Input(name string, dataType dtype.Type, shape Shape) *Tensor {
	if b.err != nil {
		return nil
	}
	if name == "" {
		b.err = errors.New("input tensor name is empty")
		return nil
	}
	return b.add(name, dataType, shape, OpInput, nil, nil)
}

// SetLoRA: installs exact base-tensor adapter bindings.
func (b *Builder) SetLoRA(bindings map[string][]LoRADefinition) {
	if b.err != nil || len(bindings) == 0 {
		return
	}
	b.loras = make(map[string][]LoRADefinition, len(bindings))
	b.loraInputs = make(map[string]*Tensor)
	for base, definitions := range bindings {
		if base == "" {
			b.setError(errors.New("LoRA base tensor name is empty"))
			return
		}
		for _, definition := range definitions {
			if definition.AName == "" || definition.BName == "" ||
				definition.AName == definition.BName ||
				math.IsNaN(float64(definition.Scale)) || math.IsInf(float64(definition.Scale), 0) {
				b.setError(fmt.Errorf("LoRA binding for %q is invalid", base))
				return
			}
			for name, value := range map[string]struct {
				shape Shape
				data  []float32
			}{
				definition.AName: {definition.AShape, definition.AData},
				definition.BName: {definition.BShape, definition.BData},
			} {
				elements, err := value.shape.Elements()
				if err != nil || elements != uint64(len(value.data)) {
					b.setError(fmt.Errorf("LoRA tensor %q data shape is invalid", name))
					return
				}
			}
			b.loras[base] = append(b.loras[base], definition)
		}
	}
}

// SetLowRankHooks installs each weight's forward-hook adapter by the weight's name, in place of any set before.
func (b *Builder) SetLowRankHooks(hooks map[string]LowRankHook) {
	b.hooks = hooks
}

// Hook is the forward-hook adapter set for the weight named, and whether one is.
func (b *Builder) Hook(name string) (LowRankHook, bool) {
	hook, held := b.hooks[name]
	return hook, held
}

// EmbeddedInput gives an F32 input its graph-owned default feed. The
// caller transfers the slice to the graph and must leave it immutable.
func (b *Builder) EmbeddedInput(name string, shape Shape, data []float32) *Tensor {
	elements, err := shape.Elements()
	if err != nil || elements != uint64(len(data)) {
		b.setError(fmt.Errorf("embedded input %q has invalid dimensions", name))
		return nil
	}
	input := b.Input(name, dtype.F32, shape)
	if input != nil {
		input.Attrs = EmbeddedInputAttributes{Data: data}
	}
	return input
}

func (b *Builder) loraInput(name string, shape Shape, data []float32) *Tensor {
	if input := b.loraInputs[name]; input != nil {
		if !input.Shape.Equal(shape) {
			b.setError(fmt.Errorf("LoRA input %q has conflicting shapes", name))
			return nil
		}
		return input
	}
	input := b.EmbeddedInput(name, shape, data)
	b.loraInputs[name] = input
	return input
}

func (b *Builder) mergeLoRAWeight(base *Tensor) *Tensor {
	if b.err != nil || base == nil || base.Name == "" {
		return base
	}
	result := base
	for _, definition := range b.loras[base.Name] {
		if definition.Scale == 0 || definition.Embedding {
			continue
		}
		if result.Type != dtype.F32 || result.Shape.Rank < 2 || result.Shape.Rank > 3 {
			b.setError(fmt.Errorf("LoRA weight merge for %q requires rank-2/3 F32 base", base.Name))
			return nil
		}
		a := b.loraInput(definition.AName, definition.AShape, definition.AData)
		c := b.loraInput(definition.BName, definition.BShape, definition.BData)
		if a.Shape.Rank != base.Shape.Rank || c.Shape.Rank != base.Shape.Rank ||
			a.Shape.Dims[0] != base.Shape.Dims[0] || c.Shape.Dims[1] != base.Shape.Dims[1] ||
			a.Shape.Dims[1] != c.Shape.Dims[0] {
			b.setError(fmt.Errorf("LoRA weight merge for %q has incompatible pair", base.Name))
			return nil
		}
		if base.Shape.Rank == 3 &&
			(a.Shape.Dims[2] != base.Shape.Dims[2] || c.Shape.Dims[2] != base.Shape.Dims[2]) {
			b.setError(fmt.Errorf("LoRA weight merge for %q has incompatible groups", base.Name))
			return nil
		}
		if math.IsNaN(float64(definition.Scale)) || math.IsInf(float64(definition.Scale), 0) {
			b.setError(fmt.Errorf("LoRA weight merge for %q has invalid scale", base.Name))
			return nil
		}
		result = b.add("", dtype.F32, base.Shape, OpLoRAMerge,
			[]*Tensor{result, a, c}, LoRAMergeAttributes{Scale: definition.Scale})
	}
	return result
}

// Concat: joins tensors along one dimension.
func (b *Builder) Concat(left, right *Tensor, axis uint32) *Tensor {
	if b.err != nil {
		return nil
	}
	if left == nil || right == nil {
		b.setError(errors.New("concat input is nil"))
		return nil
	}
	if left.Type != right.Type {
		b.setError(errors.New("concat input types differ"))
		return nil
	}
	if left.Shape.Rank != right.Shape.Rank || left.Shape.Rank == 0 ||
		axis >= uint32(left.Shape.Rank) {
		b.setError(errors.New("concat axis exceeds input rank"))
		return nil
	}
	dimensions := left.Shape.Slice()
	for dimension := range left.Shape.Rank {
		if uint32(dimension) != axis && left.Shape.Dims[dimension] != right.Shape.Dims[dimension] {
			b.setError(errors.New("concat non-joined dimensions differ"))
			return nil
		}
	}
	if left.Shape.Dims[axis] > math.MaxUint64-right.Shape.Dims[axis] {
		b.setError(errors.New("concat joined dimension overflows"))
		return nil
	}
	dimensions[axis] += right.Shape.Dims[axis]
	shape, err := NewShape(dimensions...)
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add("", left.Type, shape, OpConcat, []*Tensor{left, right}, ConcatAttributes{Axis: axis})
}

// WriteCache: explicit cache-write topology.
func (b *Builder) WriteCache(left, right *Tensor, axis uint32, mode CacheWriteMode) *Tensor {
	if mode == CacheWriteConcat && left != nil && right != nil && left.Type == dtype.BF16 && right.Type == dtype.F32 {
		right = b.StoreCache(right, left.Type)
	}
	switch mode {
	case CacheWriteConcat:
		return b.Concat(left, right, axis)
	case CacheWriteAppend:
		return b.AppendCache(left, right, axis)
	default:
		if b != nil {
			b.setError(errors.New("cache write mode is invalid"))
		}
		return nil
	}
}

// StoreCache holds input's F32 values at a cache's type, rounding to nearest.
func (b *Builder) StoreCache(input *Tensor, cacheType dtype.Type) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil || input.Type != dtype.F32 || cacheType != dtype.BF16 && cacheType != dtype.F16 {
		b.setError(errors.New("a cache stores F32 values as BF16 or F16"))
		return nil
	}
	return b.add("", cacheType, input.Shape, OpCacheStore, []*Tensor{input}, nil)
}

// AppendCache: bounded fixed-capacity append. F32 rows append to a BF16 cache rounded to the nearest BF16.
func (b *Builder) AppendCache(left, right *Tensor, axis uint32) *Tensor {
	if b == nil {
		return nil
	}
	if b.cacheAppend == nil {
		b.setError(errors.New("cache append plan is unavailable"))
		return nil
	}
	if b.err != nil {
		return nil
	}
	if left == nil || right == nil || (left.Type != right.Type && (left.Type != dtype.BF16 || right.Type != dtype.F32)) ||
		left.Shape.Rank == 0 || left.Shape.Rank != right.Shape.Rank ||
		axis+1 != uint32(left.Shape.Rank) ||
		left.Shape.Dims[axis] != uint64(b.cacheAppend.SourceCapacityTokens) {
		b.setError(errors.New("cache append input shape is invalid"))
		return nil
	}
	for dimension := range left.Shape.Rank {
		if uint32(dimension) != axis && left.Shape.Dims[dimension] != right.Shape.Dims[dimension] {
			b.setError(errors.New("cache append non-token dimensions differ"))
			return nil
		}
	}
	added := right.Shape.Dims[axis]
	if added > math.MaxUint32 ||
		uint64(b.cacheAppend.ActiveTokens)+added > uint64(b.cacheAppend.CapacityTokens) {
		b.setError(errors.New("cache append exceeds capacity"))
		return nil
	}
	shape := left.Shape
	shape.Dims[axis] = uint64(b.cacheAppend.CapacityTokens)
	return b.add(
		"", left.Type, shape, OpCacheAppend, []*Tensor{left, right},
		CacheAppendAttributes{Axis: axis, Offset: b.cacheAppend.ActiveTokens},
	)
}

func (b *Builder) unary(op Op, input *Tensor, attrs Attributes) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil {
		b.setError(fmt.Errorf("%s input is nil", op))
		return nil
	}
	return b.add("", input.Type, input.Shape, op, []*Tensor{input}, attrs)
}

func (b *Builder) binary(op Op, left, right *Tensor) *Tensor {
	if b.err != nil {
		return nil
	}
	if left == nil || right == nil {
		b.setError(fmt.Errorf("%s input is nil", op))
		return nil
	}
	if left.Type != right.Type {
		b.setError(fmt.Errorf("%s input types differ: %s and %s", op, left.Type, right.Type))
		return nil
	}
	shape, err := broadcastShape(left.Shape, right.Shape)
	if err != nil {
		b.setError(fmt.Errorf("%s: %w", op, err))
		return nil
	}
	return b.add("", left.Type, shape, op, []*Tensor{left, right}, nil)
}

func broadcastShape(left, right Shape) (Shape, error) {
	rank := max(right.Rank, left.Rank)
	dimensions := make([]uint64, rank)
	for axis := range rank {
		leftDimension := left.Dims[axis]
		rightDimension := right.Dims[axis]
		if leftDimension != rightDimension && leftDimension != 1 && rightDimension != 1 {
			return Shape{}, fmt.Errorf(
				"input shapes %v and %v cannot broadcast at dimension %d",
				left.Slice(),
				right.Slice(),
				axis,
			)
		}
		dimensions[axis] = max(leftDimension, rightDimension)
	}
	return NewShape(dimensions...)
}

func (b *Builder) add(
	name string,
	dataType dtype.Type,
	shape Shape,
	op Op,
	inputs []*Tensor,
	attrs Attributes,
) *Tensor {
	if err := ValidateOperationAttributes(op, attrs); err != nil {
		b.setError(err)
		return nil
	}
	stride, err := contiguousStride(dataType, shape)
	if err != nil {
		b.setError(err)
		return nil
	}
	tensor := &Tensor{
		ID:     b.nextID,
		Name:   name,
		Type:   dataType,
		Shape:  shape,
		Stride: stride,
		Op:     op,
		Inputs: inputs,
		Attrs:  attrs,
	}
	b.nextID++
	b.nodes = append(b.nodes, tensor)
	return tensor
}

func (b *Builder) setError(err error) {
	b.err = cmp.Or(b.err, err)
}

func contiguousStride(dataType dtype.Type, shape Shape) ([MaxDimensions]uint64, error) {
	traits, ok := dataType.Traits()
	if !ok {
		return [MaxDimensions]uint64{}, fmt.Errorf("unknown tensor type %d", dataType)
	}
	if shape.Dims[0]%traits.BlockSize != 0 {
		return [MaxDimensions]uint64{}, fmt.Errorf(
			"row width %d is not divisible by %s block size %d",
			shape.Dims[0],
			traits.Name,
			traits.BlockSize,
		)
	}
	stride := [MaxDimensions]uint64{}
	stride[0] = traits.TypeSize
	rowBlocks := shape.Dims[0] / traits.BlockSize
	if rowBlocks > math.MaxUint64/stride[0] {
		return stride, errors.New("tensor row stride overflows uint64")
	}
	stride[1] = rowBlocks * stride[0]
	for index := 2; index < MaxDimensions; index++ {
		if shape.Dims[index-1] > math.MaxUint64/stride[index-1] {
			return stride, errors.New("tensor stride overflows uint64")
		}
		stride[index] = stride[index-1] * shape.Dims[index-1]
	}
	return stride, nil
}
