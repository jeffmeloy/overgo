package model

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"

	"overgo/internal/gguf"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

type loopProgram struct {
	count   uint32
	order   []uint32
	weights *loopWeights[gguf.TensorInfo]
	bf16    map[string]bool
}

// The pinned CPU reference converts each RHS to the matrix's vec_dot_type
// (ggml-cpu.c, BF16). Without that rounding the largest conditioning
// difference on the captured one-token prompt is 0.01053 instead of 4.8e-7.
func compileLoop(weights Weights) *loopProgram {
	if weights.Loop == nil {
		return nil
	}
	p := &loopProgram{weights: weights.Loop, bf16: make(map[string]bool)}
	for _, info := range weights.TensorInfos() {
		if info.Dimensions == 2 && info.Type == dtype.BF16 {
			p.bf16[info.Name] = true
		}
	}
	return p
}

// LoopContext lives for one forward graph. Build each physical layer in
// LoopSpec.Schedule order with its own virtual cache pair and this same
// context. Bind supplies the global projections once. The exposed nodes
// are the reference recorder's observation points, before the terminal norm.
type LoopContext struct {
	Count uint32
	Bind  func(gguf.TensorInfo) (*tensor.Tensor, error)

	DeltaInput, DeltaOutput, Input *tensor.Tensor
	Conditions, States             []*tensor.Tensor

	weights                                 loopWeights[*tensor.Tensor]
	order                                   []uint32
	next                                    int
	builder                                 *tensor.Builder
	one, alpha, state, loopInput, condition *tensor.Tensor
}

// BindLoop binds each physical layer once for a forward graph. Each visit
// adds its own side inputs to a copy of the shared graph weights. The first
// visit to the recurrent block binds the global projections through Bind.
func (w *Weights) BindLoop(bind func(gguf.TensorInfo) (*tensor.Tensor, error)) (*LoopContext, []LayerGraphWeights, error) {
	if w.Loop == nil {
		return nil, nil, nil
	}
	if bind == nil {
		return nil, nil, errors.New("loop graph requires a weight binder")
	}
	layers := make([]LayerGraphWeights, len(w.Layers))
	for i := range layers {
		err := BindLayerGraphInventory(&w.Layers[i], &layers[i], func(_ LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
			return bind(*info)
		})
		if err != nil {
			return nil, nil, err
		}
	}
	return &LoopContext{Bind: bind}, layers, nil
}

var loopGraphFields = sync.OnceValue(func() []graphWeightField {
	return compileGraphWeightFields(reflect.TypeFor[loopWeights[gguf.TensorInfo]](), reflect.TypeFor[loopWeights[*tensor.Tensor]]())
})

// ConditionFeatures follows build_condition in the pinned loader, with a
// 100-radian sinusoid for progress and budget, each cosine half before
// its sine half.
// Preserve its float operation boundaries before the learned projections.
func (l LoopSpec) ConditionFeatures(pass, count uint32) []float32 {
	const base = 100
	half := int(l.ConditioningWidth / 2)
	step := -float32(math.Log(base)) / float32(half)
	features := make([]float32, 4*half)
	for i := range half {
		freq := float32(math.Exp(float64(float32(i) * step)))
		for j, value := range [...]float32{float32(pass+1) / float32(count), float32(min(count, l.MaxLoops)) / float32(l.MaxLoops)} {
			phase := float64(freq * (base * value))
			features[2*j*half+i] = float32(math.Cos(phase))
			features[(2*j+1)*half+i] = float32(math.Sin(phase))
		}
	}
	return features
}

func loopLinear(b *tensor.Builder, x, w, bias *tensor.Tensor) *tensor.Tensor {
	return b.Add(b.MulMat(w, x), bias)
}

func (g *LoopContext) modulate(b *tensor.Builder, x *tensor.Tensor, w LayerGraphWeights) (*tensor.Tensor, *tensor.Tensor) {
	condition := func(weight, bias *tensor.Tensor) *tensor.Tensor {
		return loopLinear(b, g.condition, weight, bias)
	}
	scale := b.Add(condition(w.LoopGamma, w.LoopGammaBias), g.one)
	x = b.Add(b.Multiply(x, scale), condition(w.LoopBeta, w.LoopBetaBias))
	if w.LoopAdapterDown != nil {
		adapter := b.Multiply(b.MulMat(w.LoopAdapterDown, x), condition(w.LoopAdapterGate, w.LoopAdapterGateBias))
		x = b.Add(x, b.MulMat(w.LoopAdapterUp, adapter))
	}
	return x, b.Add(condition(w.LoopGate, w.LoopGateBias), g.one)
}

func (p CompiledLayerProgram) buildLoopLayer(options blockDispatchOptions) (DenseBlockResult, error) {
	c := &options.Context
	b, g, l := c.Builder, c.Loop, p.spec.Loop
	if g == nil || b == nil || c.Input == nil || p.loop == nil || g.Bind == nil {
		return DenseBlockResult{}, errors.New("loop graph requires its context, input and weight binder")
	}
	if c.Sequences > 1 || c.Window != nil || c.Cells != nil || len(c.Checkpoints) != 0 {
		return DenseBlockResult{}, errors.New("loop graph requires one sequence and ordinary layer caches")
	}
	if g.next == 0 {
		if p.loop.order != nil {
			g.Count, g.order = p.loop.count, p.loop.order
		} else {
			if g.Count == 0 {
				g.Count = l.DefaultLoops
			}
			g.order = l.Schedule(g.Count)
		}
		g.builder = b
		// Normalization is a property of the loop graph, independent
		// of which projections happen to be stored in BF16.
		b.SetHostProjectionArithmetic(p.loop.bf16)
	}
	if g.builder != b || g.next >= len(g.order) || g.order[g.next] != c.Layer {
		return DenseBlockResult{}, fmt.Errorf("invalid loop count or layer order at position %d", g.next)
	}
	w := &g.weights
	if c.Layer == l.InputLayers {
		pass := uint32(len(g.States))
		if pass == 0 {
			if err := bindGraphWeights(reflect.ValueOf(*p.loop.weights), reflect.ValueOf(w).Elem(), loopGraphFields(), g.Bind); err != nil {
				return DenseBlockResult{}, err
			}
			g.one = b.EmbeddedInput("loop.one", tensor.MustShape(1), []float32{1})
			g.alpha = b.Softplus(w.StateAlpha)
			g.Input, g.state = c.Input, c.Input
		}
		features := b.EmbeddedInput(fmt.Sprintf("loop.%d.features", pass), tensor.MustShape(2*uint64(l.ConditioningWidth), 1), l.ConditionFeatures(pass, g.Count))
		up := loopLinear(b, features, w.CondUp, w.CondUpBias)
		g.condition = loopLinear(b, b.SiLU(up), w.CondDown, w.CondDownBias)
		g.Conditions = append(g.Conditions, g.condition)
		g.loopInput = b.Add(g.state, g.Input)
		c.Input = g.loopInput
		if pass != 0 {
			scale := b.Add(loopLinear(b, g.condition, w.EntryGamma, w.EntryGammaBias), g.one)
			x := b.WeightedRMSNorm(c.Input, w.EntryNorm, p.spec.RMSNormEpsilon)
			c.Input = b.Add(b.Multiply(x, scale), loopLinear(b, g.condition, w.EntryBeta, w.EntryBetaBias))
			if l.InputMixing {
				mix := loopLinear(b, g.condition, w.InputMix, w.InputMixBias)
				c.Input = b.Add(c.Input, b.Multiply(g.Input, mix))
			}
		}
	}
	result, err := executeCompiledLayer(options)
	if err != nil {
		return DenseBlockResult{}, err
	}
	if c.Layer+1 == l.InputLayers+l.RecurrentLayers {
		// The step sees the unmodulated reinjection. Keep both subtractions:
		// the intermediate state rounds before the exit gate is applied.
		step := b.Multiply(b.Sigmoid(loopLinear(b, g.loopInput, w.StateUpdate, w.StateUpdateBias)), g.alpha)
		minusState := b.Scale(g.state, -1)
		next := b.Add(g.state, b.Multiply(step, b.Add(result.Output, minusState)))
		gate := loopLinear(b, g.condition, w.ExitGate, w.ExitGateBias)
		if len(g.States) == 0 {
			gate = b.Add(gate, g.one)
		}
		g.state = b.Add(g.state, b.Multiply(b.Add(next, minusState), gate))
		g.States = append(g.States, g.state)
		result.Output = g.state
	}
	g.next++
	return result, b.Err()
}

// The reference convolves [all V updates, all K updates, Q] per token.
// GatedDeltaNet consumes that expanded update axis directly and reads only
// after the last update. Adjacent value heads share a key head.
func buildDeltaProductMix(c CachedBlockContext, x *tensor.Tensor, s Spec, w LayerGraphWeights) (DenseBlockResult, error) {
	b, tokens := c.Builder, uint64(len(c.Positions))
	updates := uint64(s.Loop.Householders)
	sk, hk, hv := uint64(s.SSMStateSize), uint64(s.SSMGroupCount), uint64(s.SSMTimeStepRank)
	kd, vd := sk*hk, uint64(s.SSMInnerSize)
	sv, history := vd/hv, uint64(s.SSMConvKernel-1)
	if x == nil || !tensor.HasDimensions(x.Shape, uint64(s.EmbeddingLength), tokens) ||
		c.PastKey == nil || !tensor.HasDimensions(c.PastKey.Shape, history, s.deltaChannels()) ||
		c.PastValue == nil || !tensor.HasDimensions(c.PastValue.Shape, sk, sv, hv, 1) {
		return DenseBlockResult{}, errors.New("invalid delta product input or cache")
	}
	v, k, q := b.MulMat(w.AttentionV, x), b.MulMat(w.AttentionK, x), b.MulMat(w.AttentionQ, x)
	mixed := b.Concat(b.Concat(v, k, 0), q, 0)
	window := b.Concat(c.PastKey, b.Transpose2D(mixed), 0)
	nextWindow := b.Reshape(b.GroupSlice(window, tokens, history, 1, history), history, s.deltaChannels())
	conv := b.SiLU(b.SSMConv(window, w.SSMConv1D))
	norm := func(offset, steps uint64) *tensor.Tensor {
		heads := b.GroupSlice(conv, offset, sk, hk*steps, sk)
		heads = b.Reshape(heads, sk, hk, steps*tokens, 1)
		// build_gdn_l2_norm in models.h scales an RMS normalization.
		return b.Scale(b.RMSNorm(heads, s.Profile().Runtime.Recurrent.KeyNormEpsilon/float32(sk)), 1/float32(math.Sqrt(float64(sk))))
	}
	v = b.Reshape(b.GroupSlice(conv, 0, sv, hv*updates, sv), sv, hv, updates*tokens, 1)
	k, q = norm(updates*vd, updates), norm(updates*(vd+kd), 1)
	a := b.Softplus(b.Add(b.MulMat(w.SSMAlpha, x), w.SSMTimeStep))
	decay := b.Reshape(b.Multiply(a, w.SSMA), 1, hv, tokens, 1)
	beta := b.Reshape(b.Sigmoid(b.MulMat(w.SSMBeta, x)), 1, hv, updates*tokens, 1)
	packed := b.GatedDeltaNetRepeatInterleave(q, k, v, decay, beta, c.PastValue)
	out := b.FlatSlice(packed, 0, vd, tokens)
	state := b.FlatSlice(packed, vd*tokens, sk, sv, hv, 1)
	out = b.Multiply(out, b.SiLU(b.MulMat(w.AttentionGate, x)))
	out = b.RMSNorm(b.Reshape(out, vd/hk, hk, tokens), s.RMSNormEpsilon)
	out = b.MulMat(w.SSMOutput, b.Multiply(b.Reshape(out, vd, tokens), w.SSMNorm))
	if c.Loop.DeltaInput == nil {
		c.Loop.DeltaInput, c.Loop.DeltaOutput = x, out
	}
	return DenseBlockResult{Output: out, Key: nextWindow, Value: state}, b.Err()
}

// WithLoopCount schedules a compiled physical plan for inference. A visit
// selects a physical program and schema, but owns its own cache position.
// Keep the physical plan immutable so another count can share its weights.
func (p ModelPlan) WithLoopCount(count uint32) (ModelPlan, error) {
	l := p.spec.Loop
	if l == nil || p.loop == nil || l.KVCacheMode != "per_loop" {
		return ModelPlan{}, errors.New("loop schedule requires loop weights and per-loop cache")
	}
	if count == 0 {
		count = l.DefaultLoops
	}
	order := l.Schedule(count)
	if order == nil {
		return ModelPlan{}, fmt.Errorf("invalid loop count %d", count)
	}
	loop := *p.loop
	loop.order, loop.count = order, count
	p.loop, p.cacheLayers = &loop, uint32(len(order))
	return p, nil
}

// An out-of-range visit is also outside the physical table, since the
// shortest schedule visits every layer once.
func (p ModelPlan) physicalLayer(visit uint32) uint32 {
	if p.loop != nil && int(visit) < len(p.loop.order) {
		return p.loop.order[visit]
	}
	return visit
}
