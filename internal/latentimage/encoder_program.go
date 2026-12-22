// Selected-layer text encoder graph. Reference and CUDA share topology.
// Activations: [feature,tokens]. Embedding rows remain caller-owned.
// Optional key bias excludes padded keys.

package latentimage

import (
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// EncoderProgram: the compiled selected-layer encoder graph for one prompt
// length. Weight inputs are named exactly as EncoderTensorShapes; rank-2
// projection weights take MatmulType storage (BF16 for the device tensor-core
// path), norms stay F32.
type EncoderProgram struct {
	E          TextEncoderSpec
	Eps        float32
	Seq        int
	MatmulType dtype.Type

	Embed *tensor.Tensor // (Hidden, seq)  host-fed per-token embedding rows

	// keyBias, when non-nil, is a graph Input [seq] carrying the additive per-key
	// pad mask (0.0 attended, padKeyBias for a pad KEY). keyBiasData holds
	// its constant per-prompt values, fed automatically by RunHostFeed / the
	// resident Encode. Absent (nil) => the maskless-causal program (unchanged).
	keyBias     *tensor.Tensor
	keyBiasData []float32
	// mask is the program's pad mask, which a block of it alone is compiled under (block).
	mask []bool

	weightInputs tensor.WeightBindings

	// Selected[i] is the residual stream captured after decoder layer
	// SelectLayers[i]-1 ([Hidden, seq], token-major). CaptureAfter[i] is that
	// 0-based decoder layer, for reporting.
	Selected     []*tensor.Tensor
	CaptureAfter []int
}

// padKeyBias is the additive score bias for a pad KEY: a query's dot with
// a pad key is driven to ~-inf so it underflows to 0 probability. Mirrors the
// adaptive runtime_causal_gqa_masked_bf16 sentinel (-3.402823466e38) so the
// masked softmax result is identical to adaptive's replace-with-lowest form.
const padKeyBias = float32(-3.402823466e38)

// CompileEncoderProgramMasked builds the encoder graph with an additive per-key
// pad mask applied in the causal GQA: mask[i]==false marks token i as an
// unattended KEY (the Krea [prefix][prompt][pad][suffix] pad region). len(mask)
// must equal seq. This makes the selected hidden states golden-exact against the
// adaptive masked encoder (runtime_causal_gqa_masked_bf16). The same graph runs
// on the reference backend (host oracle) and the CUDA generic executor (device).
func CompileEncoderProgramMasked(e TextEncoderSpec, eps float32, seq int, matmulType dtype.Type, mask []bool) (*EncoderProgram, error) {
	if !checked.Equal(len(mask), seq) {
		return nil, fmt.Errorf("encoder program: mask len=%d want seq=%d", len(mask), seq)
	}
	return compileEncoderProgram(e, eps, seq, matmulType, mask)
}

// compileEncoderProgram is the shared builder; mask==nil => maskless causal.
func compileEncoderProgram(e TextEncoderSpec, eps float32, seq int, matmulType dtype.Type, mask []bool) (*EncoderProgram, error) {
	if !checked.PositiveFinite32(eps) {
		return nil, fmt.Errorf("encoder program: eps must be positive, got %g", eps)
	}
	if !checked.PositiveInts(seq) {
		return nil, fmt.Errorf("encoder program: seq must be positive, got %d", seq)
	}
	if !checked.PositiveInts(e.Intermediate) {
		return nil, fmt.Errorf("encoder program: intermediate must be positive, got %d", e.Intermediate)
	}
	if !slices.Contains([]dtype.Type{dtype.F32, dtype.BF16}, matmulType) {
		return nil, fmt.Errorf("encoder program: matmul weight type %s unsupported", matmulType)
	}
	slots, err := captureSlots(e)
	if err != nil {
		return nil, err
	}

	h := uint64(e.Hidden)

	// Qwen3-VL mrope collapses to standard rope for a pure-text sequence (all
	// three position sections share one index): the index is the token's place
	// among the attended tokens (attendedPositions).
	positions := attendedPositions(seq, mask)

	p := &EncoderProgram{
		E: e, Eps: eps, Seq: seq, MatmulType: matmulType, mask: mask,
	}
	b := tensor.NewBuilder()
	setBuilderMatmulCompute(b, matmulType)
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weightInputs, MatrixType: matmulType}

	p.Embed = b.Input("encoder_embed", dtype.F32, tensor.MustShape(h, uint64(seq)))
	hidden := p.Embed

	// Optional additive per-key pad mask: build the [seq] bias input + its
	// constant values (0.0 attended, padKeyBias for a pad key).
	if mask != nil {
		p.keyBias = b.Input("encoder_key_bias", dtype.F32, tensor.MustShape(uint64(seq)))
		p.keyBiasData = make([]float32, seq)
		for i, attended := range mask {
			if !attended {
				p.keyBiasData[i] = padKeyBias
			}
		}
	}

	// selected outputs, ordered by their capture slot.
	p.Selected = make([]*tensor.Tensor, len(e.SelectLayers))
	p.CaptureAfter = make([]int, len(e.SelectLayers))
	maxNeeded := e.SelectLayers[len(e.SelectLayers)-1]

	for l := 0; l < e.HiddenLayers && l < maxNeeded; l++ {
		hidden = encoderLayer(b, bind, e, eps, seq, positions, p.keyBias, hidden, l)
		if slot, ok := slots[l+1]; ok {
			p.Selected[slot] = hidden
			p.CaptureAfter[slot] = l
		}
	}
	for i, s := range p.Selected {
		if s == nil {
			return nil, fmt.Errorf("encoder program: selected slot %d never captured", i)
		}
	}
	if err := b.Err(); err != nil {
		return nil, fmt.Errorf("encoder program graph: %w", err)
	}
	return p, nil
}

// encoderBlock is one decoder layer of the selected-layer encoder compiled
// alone: it reads the residual stream before the layer, the prompt's
// embedding rows at the first, and gives the stream after it.
type encoderBlock struct {
	Hidden, Output *tensor.Tensor
	keyBias        *tensor.Tensor
	weightInputs   tensor.WeightBindings
}

// block compiles decoder layer l of the program alone, under its length,
// mask and storage, so a device can hold one layer of the encoder at a time.
func (p *EncoderProgram) block(l int) (*encoderBlock, error) {
	if l < 0 || l >= p.E.HiddenLayers {
		return nil, fmt.Errorf("encoder program: no layer %d of %d", l, p.E.HiddenLayers)
	}
	b := tensor.NewBuilder()
	setBuilderMatmulCompute(b, p.MatmulType)
	block := &encoderBlock{}
	bind := tensor.WeightInputs{Builder: b, Bindings: &block.weightInputs, MatrixType: p.MatmulType}
	block.Hidden = b.Input("encoder_embed", dtype.F32, p.Embed.Shape)
	if p.keyBias != nil {
		block.keyBias = b.Input("encoder_key_bias", dtype.F32, p.keyBias.Shape)
	}
	block.Output = encoderLayer(b, bind, p.E, p.Eps, p.Seq, attendedPositions(p.Seq, p.mask), block.keyBias, block.Hidden, l)
	if err := b.Err(); err != nil {
		return nil, fmt.Errorf("encoder block graph: %w", err)
	}
	return block, nil
}

// encoderLayer adds decoder layer l to b over the residual stream hidden and
// returns the stream after it: a causal GQA self-attention, under the pad
// mask keyBias where there is one, and a SwiGLU MLP.
func encoderLayer(b *tensor.Builder, bind tensor.WeightInputs, e TextEncoderSpec, eps float32, seq int, positions []uint32, keyBias, hidden *tensor.Tensor, l int) *tensor.Tensor {
	h := uint64(e.Hidden)
	headDim := uint64(e.HeadDim)
	qDim := uint64(e.Heads) * headDim
	kvDim := uint64(e.KVHeads) * headDim
	inter := uint64(e.Intermediate)
	prefix := fmt.Sprintf("%slayers.%d.", textEncoderPrefix, l)
	w := model.LayerGraphWeights{
		AttentionNorm:   bind.Input(prefix+"input_layernorm.weight", h),
		AttentionQ:      bind.Input(prefix+"self_attn.q_proj.weight", h, qDim),
		AttentionK:      bind.Input(prefix+"self_attn.k_proj.weight", h, kvDim),
		AttentionV:      bind.Input(prefix+"self_attn.v_proj.weight", h, kvDim),
		AttentionQNorm:  bind.Input(prefix+"self_attn.q_norm.weight", headDim),
		AttentionKNorm:  bind.Input(prefix+"self_attn.k_norm.weight", headDim),
		AttentionOutput: bind.Input(prefix+"self_attn.o_proj.weight", qDim, h),
		FeedForwardNorm: bind.Input(prefix+"post_attention_layernorm.weight", h),
		FeedForwardGate: bind.Input(prefix+"mlp.gate_proj.weight", h, inter),
		FeedForwardUp:   bind.Input(prefix+"mlp.up_proj.weight", h, inter),
		FeedForwardDown: bind.Input(prefix+"mlp.down_proj.weight", inter, h),
	}
	return encoderResidual(b, &w, e, eps, seq, positions, keyBias, hidden)
}

// encoderResidual builds the same masked decoder block from either checkpoint's bound weights.
func encoderResidual(b *tensor.Builder, w *model.LayerGraphWeights, e TextEncoderSpec, eps float32, seq int, positions []uint32, keyBias, hidden *tensor.Tensor) *tensor.Tensor {
	headDim := uint64(e.HeadDim)
	heads := uint64(e.Heads)
	kvHeads := uint64(e.KVHeads)
	qDim := heads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	theta := float32(e.RopeTheta)

	// --- causal GQA self-attention (standard RMSNorm, per-head q/k norm) ---
	n1 := b.WeightedRMSNorm(hidden, w.AttentionNorm, eps)
	q := b.MulMat(w.AttentionQ, n1)
	k := b.MulMat(w.AttentionK, n1)
	v := b.MulMat(w.AttentionV, n1)

	q = b.Reshape(q, headDim, heads, uint64(seq))
	k = b.Reshape(k, headDim, kvHeads, uint64(seq))
	v = b.Reshape(v, headDim, kvHeads, uint64(seq))
	q = b.WeightedRMSNorm(q, w.AttentionQNorm, eps)
	k = b.WeightedRMSNorm(k, w.AttentionKNorm, eps)
	q = b.RoPEWithOptions(q, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: uint32(headDim), FrequencyBase: theta, FrequencyScale: tensor.SingletonExtent})
	k = b.RoPEWithOptions(k, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: uint32(headDim), FrequencyBase: theta, FrequencyScale: tensor.SingletonExtent})

	attn := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{KeyBias: keyBias, Scale: scale, Causal: true})
	attn = b.Reshape(attn, qDim, uint64(seq))
	attn = b.MulMat(w.AttentionOutput, attn)
	hidden = b.Add(hidden, attn)

	// --- SwiGLU MLP (standard RMSNorm) ---
	n2 := b.WeightedRMSNorm(hidden, w.FeedForwardNorm, eps)
	g := b.MulMat(w.FeedForwardGate, n2)
	u := b.MulMat(w.FeedForwardUp, n2)
	ff := b.MulMat(w.FeedForwardDown, b.SwiGLU(g, u))
	hidden = b.Add(hidden, ff)
	return hidden
}
