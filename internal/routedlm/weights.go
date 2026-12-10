package routedlm

import (
	"fmt"

	"overgo/internal/safetensors"
)

// Layer tensor suffixes: the single vocabulary every branch-routed loader
// and trainer resolves through the binding.
const (
	suffixInputNorm = "input_layernorm.weight"
	suffixQProj     = "self_attn.q_proj.weight"
	suffixKProj     = "self_attn.k_proj.weight"
	suffixVProj     = "self_attn.v_proj.weight"
	suffixOProj     = "self_attn.o_proj.weight"
	suffixPostNorm  = "post_attention_layernorm.weight"
	suffixGateProj  = "mlp.gate_proj.weight"
	suffixUpProj    = "mlp.up_proj.weight"
	suffixDownProj  = "mlp.down_proj.weight"
)

// InputNormWeights: per-branch pre-attention RMSNorm scales.
type InputNormWeights struct {
	Text, Vision []float32
}

// QKVWeights: per-branch attention projections + per-branch per-head QK norm
// scales (binding sections concatenated to head_dim; a shared unforked
// section yields identical branch entries).
type QKVWeights struct {
	QText, KText, VText, OText         BF16Matrix
	QVision, KVision, VVision, OVision BF16Matrix
	QNorm, KNorm                       [2][]float32
}

// OutputWeights: per-branch post-attention norm + SiLU MLP.
type OutputWeights struct {
	PostText, PostVision             []float32
	GateText, UpText, DownText       BF16Matrix
	GateVision, UpVision, DownVision BF16Matrix
}

type LayerWeights struct {
	InputNorm InputNormWeights
	QKV       QKVWeights
	Output    OutputWeights
}

// BranchLayerWeights is one routed branch. Generation streams only the image
// branch; loading the unused text branch doubles checkpoint traffic.
type BranchLayerWeights struct {
	InputNorm, QNorm, KNorm, PostNorm []float32
	Q, K, V, O, Gate, Up, Down        BF16Matrix
}

// branchTensorPlan is one checked tensor of a branch layer: F32, F16 or BF16, and BF16 where it is a matrix.
type branchTensorPlan struct {
	tensor   safetensors.Tensor
	elements int
}

type branchLayerPlan struct {
	layer                    int
	inputNorm, q, k, v, o    branchTensorPlan
	qNorm, kNorm             []branchTensorPlan
	postNorm, gate, up, down branchTensorPlan
}

func compileBranchLayerPlans(src *safetensors.Source, cfg Config, b BranchBinding, branch int) ([]branchLayerPlan, error) {
	if src == nil || branch < 0 || branch > 1 {
		return nil, fmt.Errorf("routed lm branch plans: invalid source or branch")
	}
	if err := b.validate(); err != nil {
		return nil, err
	}
	h, f := cfg.HiddenSize, cfg.IntermediateSize
	qOut := cfg.NumAttentionHeads * cfg.HeadDim
	kvOut := cfg.NumKeyValueHeads * cfg.HeadDim
	plans := make([]branchLayerPlan, cfg.NumHiddenLayers)
	for layer := range plans {
		plan := branchLayerPlan{layer: layer}
		vector := func(suffix string, elements int) (branchTensorPlan, error) {
			return compileBranchTensor(src, b.LayerTensorName(layer, branch, suffix), elements, false)
		}
		matrix := func(suffix string, in, out int) (branchTensorPlan, error) {
			return compileBranchTensor(src, b.LayerTensorName(layer, branch, suffix), in*out, true)
		}
		var err error
		if plan.inputNorm, err = vector(suffixInputNorm, h); err != nil {
			return nil, err
		}
		if plan.q, err = matrix(suffixQProj, h, qOut); err != nil {
			return nil, err
		}
		if plan.k, err = matrix(suffixKProj, h, kvOut); err != nil {
			return nil, err
		}
		if plan.v, err = matrix(suffixVProj, h, kvOut); err != nil {
			return nil, err
		}
		if plan.o, err = matrix(suffixOProj, qOut, h); err != nil {
			return nil, err
		}
		if plan.qNorm, err = compileBranchSections(src, b, layer, branch, b.QNormSections, cfg.HeadDim); err != nil {
			return nil, err
		}
		if plan.kNorm, err = compileBranchSections(src, b, layer, branch, b.KNormSections, cfg.HeadDim); err != nil {
			return nil, err
		}
		if plan.postNorm, err = vector(suffixPostNorm, h); err != nil {
			return nil, err
		}
		if plan.gate, err = matrix(suffixGateProj, h, f); err != nil {
			return nil, err
		}
		if plan.up, err = matrix(suffixUpProj, h, f); err != nil {
			return nil, err
		}
		if plan.down, err = matrix(suffixDownProj, f, h); err != nil {
			return nil, err
		}
		plans[layer] = plan
	}
	return plans, nil
}

func compileBranchTensor(src *safetensors.Source, name string, elements int, matrix bool) (branchTensorPlan, error) {
	tensor, ok := src.Tensors[name]
	if !ok {
		return branchTensorPlan{}, fmt.Errorf("routed lm branch plan: missing %s", name)
	}
	if int(tensor.Elements()) != elements {
		return branchTensorPlan{}, fmt.Errorf("routed lm branch plan: %s elements=%d want=%d", name, tensor.Elements(), elements)
	}
	switch tensor.DType {
	case "F32", "F16", "BF16":
	default:
		return branchTensorPlan{}, fmt.Errorf("routed lm branch plan: %s dtype=%s", name, tensor.DType)
	}
	if matrix && tensor.DType != "BF16" {
		return branchTensorPlan{}, fmt.Errorf("routed lm branch plan: %s matrix dtype=%s", name, tensor.DType)
	}
	return branchTensorPlan{tensor: tensor, elements: elements}, nil
}

func compileBranchSections(src *safetensors.Source, b BranchBinding, layer, branch int, suffixes []string, total int) ([]branchTensorPlan, error) {
	plans := make([]branchTensorPlan, len(suffixes))
	elements := 0
	for index, suffix := range suffixes {
		name := b.LayerTensorName(layer, branch, suffix)
		tensor, ok := src.Tensors[name]
		if !ok || len(tensor.Shape) != 1 || tensor.Shape[0] == 0 {
			return nil, fmt.Errorf("routed lm branch plan: invalid norm section %s", name)
		}
		var err error
		plans[index], err = compileBranchTensor(src, name, int(tensor.Shape[0]), false)
		if err != nil {
			return nil, err
		}
		elements += plans[index].elements
	}
	if elements != total {
		return nil, fmt.Errorf("routed lm branch plan: norm elements=%d want=%d", elements, total)
	}
	return plans, nil
}

func (p branchLayerPlan) load() (BranchLayerWeights, error) {
	var weights BranchLayerWeights
	var err error
	if weights.InputNorm, err = p.inputNorm.loadVector(); err != nil {
		return weights, err
	}
	matrices := []struct {
		plan branchTensorPlan
		dst  *BF16Matrix
	}{
		{p.q, &weights.Q}, {p.k, &weights.K}, {p.v, &weights.V}, {p.o, &weights.O},
		{p.gate, &weights.Gate}, {p.up, &weights.Up}, {p.down, &weights.Down},
	}
	for _, matrix := range matrices {
		raw, readErr := matrix.plan.loadRaw()
		if readErr != nil {
			return weights, readErr
		}
		*matrix.dst = BF16Matrix{Raw: raw}
	}
	if weights.QNorm, err = loadBranchSections(p.qNorm); err != nil {
		return weights, err
	}
	if weights.KNorm, err = loadBranchSections(p.kNorm); err != nil {
		return weights, err
	}
	if weights.PostNorm, err = p.postNorm.loadVector(); err != nil {
		return weights, err
	}
	return weights, nil
}

func loadBranchSections(plans []branchTensorPlan) ([]float32, error) {
	total := 0
	for _, plan := range plans {
		total += plan.elements
	}
	out := make([]float32, 0, total)
	for _, plan := range plans {
		section, err := plan.loadVector()
		if err != nil {
			return nil, err
		}
		out = append(out, section...)
	}
	return out, nil
}

// loadRaw reads a BF16 matrix's bytes as they are stored.
func (p branchTensorPlan) loadRaw() ([]byte, error) {
	raw := make([]byte, p.elements*2)
	if _, err := p.tensor.ReadAt(raw, 0); err != nil {
		return nil, fmt.Errorf("routed lm branch plan read: %w", err)
	}
	return raw, nil
}

func (p branchTensorPlan) loadVector() ([]float32, error) {
	values, err := safetensors.ReadF32(p.tensor)
	if err != nil {
		return nil, fmt.Errorf("routed lm branch plan read: %w", err)
	}
	return values, nil
}

// LoadBranchLayerWeights loads one layer branch through the shared binding.
func LoadBranchLayerWeights(src *safetensors.Source, cfg Config, b BranchBinding, layer, branch int) (BranchLayerWeights, error) {
	if err := b.validate(); err != nil {
		return BranchLayerWeights{}, err
	}
	if layer < 0 || layer >= cfg.NumHiddenLayers || branch < 0 || branch > 1 {
		return BranchLayerWeights{}, fmt.Errorf("routed lm branch layer: layer=%d branch=%d", layer, branch)
	}
	h, f := cfg.HiddenSize, cfg.IntermediateSize
	qOut := cfg.NumAttentionHeads * cfg.HeadDim
	kvOut := cfg.NumKeyValueHeads * cfg.HeadDim
	var w BranchLayerWeights
	var err error
	mat := func(dst *BF16Matrix, suffix string, in, out int) {
		if err == nil {
			*dst, err = materializeBF16Raw(src, b.LayerTensorName(layer, branch, suffix), in, out)
		}
	}
	vec := func(dst *[]float32, suffix string, dim int) {
		if err == nil {
			*dst, err = materializeVectorF32(src, b.LayerTensorName(layer, branch, suffix), dim)
		}
	}
	sections := func(dst *[]float32, suffixes []string) {
		if err == nil {
			*dst, err = materializeNormSectionsF32(src, b.LayerTensorNames(layer, branch, suffixes), cfg.HeadDim)
		}
	}
	vec(&w.InputNorm, suffixInputNorm, h)
	mat(&w.Q, suffixQProj, h, qOut)
	mat(&w.K, suffixKProj, h, kvOut)
	mat(&w.V, suffixVProj, h, kvOut)
	mat(&w.O, suffixOProj, qOut, h)
	sections(&w.QNorm, b.QNormSections)
	sections(&w.KNorm, b.KNormSections)
	vec(&w.PostNorm, suffixPostNorm, h)
	mat(&w.Gate, suffixGateProj, h, f)
	mat(&w.Up, suffixUpProj, h, f)
	mat(&w.Down, suffixDownProj, f, h)
	if err != nil {
		return BranchLayerWeights{}, fmt.Errorf("routed lm branch layer %d/%d: %w", layer, branch, err)
	}
	return w, nil
}

func materializeBF16(src *safetensors.Source, name string, in, out int) (BF16Matrix, error) {
	t, err := bf16Tensor(src, name, in, out)
	if err != nil {
		return BF16Matrix{}, err
	}
	data, err := safetensors.ReadBF16(t)
	if err != nil {
		return BF16Matrix{}, fmt.Errorf("routed lm: %s read: %w", name, err)
	}
	return BF16Matrix{Data: data, In: in, Out: out}, nil
}

func materializeBF16Raw(src *safetensors.Source, name string, in, out int) (BF16Matrix, error) {
	t, err := bf16Tensor(src, name, in, out)
	if err != nil {
		return BF16Matrix{}, err
	}
	raw := make([]byte, in*out*2)
	if _, err := t.ReadAt(raw, 0); err != nil {
		return BF16Matrix{}, fmt.Errorf("routed lm: %s read: %w", name, err)
	}
	return BF16Matrix{Raw: raw, In: in, Out: out}, nil
}

// bf16Tensor is src's BF16 tensor name of in*out elements.
func bf16Tensor(src *safetensors.Source, name string, in, out int) (safetensors.Tensor, error) {
	t, ok := src.Tensors[name]
	if !ok {
		return safetensors.Tensor{}, fmt.Errorf("routed lm: missing tensor %s", name)
	}
	if t.DType != "BF16" {
		return safetensors.Tensor{}, fmt.Errorf("routed lm: tensor %s dtype %s, want BF16", name, t.DType)
	}
	if int(t.Elements()) != in*out {
		return safetensors.Tensor{}, fmt.Errorf("routed lm: tensor %s elements %d != %dx%d (shape %v)", name, t.Elements(), out, in, t.Shape)
	}
	return t, nil
}

func materializeVectorF32(src *safetensors.Source, name string, dim int) ([]float32, error) {
	t, ok := src.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("routed lm: missing tensor %s", name)
	}
	if int(t.Elements()) != dim {
		return nil, fmt.Errorf("routed lm: tensor %s elements %d != %d", name, t.Elements(), dim)
	}
	values, err := safetensors.ReadF32(t)
	if err != nil {
		return nil, fmt.Errorf("routed lm: %s: %w", name, err)
	}
	return values, nil
}

// materializeNormSectionsF32: 1-D norm sections concatenated in order;
// per-section lengths come from tensor shapes and must sum to total.
func materializeNormSectionsF32(src *safetensors.Source, names []string, total int) ([]float32, error) {
	out := make([]float32, 0, total)
	for _, name := range names {
		t, ok := src.Tensors[name]
		if !ok {
			return nil, fmt.Errorf("routed lm: missing tensor %s", name)
		}
		if len(t.Shape) != 1 || t.Shape[0] <= 0 {
			return nil, fmt.Errorf("routed lm: norm section %s shape %v, want 1-D", name, t.Shape)
		}
		section, err := materializeVectorF32(src, name, int(t.Shape[0]))
		if err != nil {
			return nil, err
		}
		out = append(out, section...)
	}
	if len(out) != total {
		return nil, fmt.Errorf("routed lm: norm sections %v elements %d != %d", names, len(out), total)
	}
	return out, nil
}

// LoadLayerWeights: one layer's dual-branch weight sets (matrices stay bf16);
// names resolved through the branch binding.
func LoadLayerWeights(src *safetensors.Source, cfg Config, b BranchBinding, layer int) (LayerWeights, error) {
	if err := b.validate(); err != nil {
		return LayerWeights{}, err
	}
	if layer < 0 || layer >= cfg.NumHiddenLayers {
		return LayerWeights{}, fmt.Errorf("routed lm layer: layer=%d outside [0,%d)", layer, cfg.NumHiddenLayers)
	}
	h, f := cfg.HiddenSize, cfg.IntermediateSize
	qOut := cfg.NumAttentionHeads * cfg.HeadDim
	kvOut := cfg.NumKeyValueHeads * cfg.HeadDim
	var w LayerWeights
	var err error
	mat := func(dst *BF16Matrix, branch int, suffix string, in, out int) {
		if err != nil {
			return
		}
		*dst, err = materializeBF16(src, b.LayerTensorName(layer, branch, suffix), in, out)
	}
	vec := func(dst *[]float32, branch int, suffix string, dim int) {
		if err != nil {
			return
		}
		*dst, err = materializeVectorF32(src, b.LayerTensorName(layer, branch, suffix), dim)
	}
	sections := func(dst *[]float32, branch int, suffixes []string) {
		if err == nil {
			*dst, err = materializeNormSectionsF32(src, b.LayerTensorNames(layer, branch, suffixes), cfg.HeadDim)
		}
	}
	vec(&w.InputNorm.Text, 0, suffixInputNorm, h)
	vec(&w.InputNorm.Vision, 1, suffixInputNorm, h)
	mat(&w.QKV.QText, 0, suffixQProj, h, qOut)
	mat(&w.QKV.KText, 0, suffixKProj, h, kvOut)
	mat(&w.QKV.VText, 0, suffixVProj, h, kvOut)
	mat(&w.QKV.OText, 0, suffixOProj, qOut, h)
	mat(&w.QKV.QVision, 1, suffixQProj, h, qOut)
	mat(&w.QKV.KVision, 1, suffixKProj, h, kvOut)
	mat(&w.QKV.VVision, 1, suffixVProj, h, kvOut)
	mat(&w.QKV.OVision, 1, suffixOProj, qOut, h)
	for branch := range 2 {
		sections(&w.QKV.QNorm[branch], branch, b.QNormSections)
		sections(&w.QKV.KNorm[branch], branch, b.KNormSections)
	}
	vec(&w.Output.PostText, 0, suffixPostNorm, h)
	vec(&w.Output.PostVision, 1, suffixPostNorm, h)
	mat(&w.Output.GateText, 0, suffixGateProj, h, f)
	mat(&w.Output.UpText, 0, suffixUpProj, h, f)
	mat(&w.Output.DownText, 0, suffixDownProj, f, h)
	mat(&w.Output.GateVision, 1, suffixGateProj, h, f)
	mat(&w.Output.UpVision, 1, suffixUpProj, h, f)
	mat(&w.Output.DownVision, 1, suffixDownProj, f, h)
	if err != nil {
		return LayerWeights{}, fmt.Errorf("routed lm layer %d: %w", layer, err)
	}
	return w, nil
}

// EmbeddingRows: token embedding rows by id.
func EmbeddingRows(src *safetensors.Source, cfg Config, b BranchBinding, tokenIDs []int) ([]float32, error) {
	t, ok := src.Tensors[b.EmbedName]
	if !ok {
		return nil, fmt.Errorf("routed lm embed: missing %s", b.EmbedName)
	}
	if len(t.Shape) != 2 || int(t.Shape[0]) != cfg.VocabSize || int(t.Shape[1]) != cfg.HiddenSize {
		return nil, fmt.Errorf("routed lm embed shape %v, want [%d,%d]", t.Shape, cfg.VocabSize, cfg.HiddenSize)
	}
	return safetensors.TensorRowsF32(t, cfg.HiddenSize, tokenIDs)
}

// TerminalWeights: per-branch final norms (f32; equal binding names load the
// same scales) + the head tensor handle (streamed).
type TerminalWeights struct {
	FinalNorm [2][]float32
	Head      safetensors.Tensor
}

// LoadTerminalWeights: per-branch final norms + head (lm_head, else tied
// embeddings).
func LoadTerminalWeights(src *safetensors.Source, cfg Config, b BranchBinding) (TerminalWeights, error) {
	if err := b.validate(); err != nil {
		return TerminalWeights{}, err
	}
	var out TerminalWeights
	for branch, name := range b.FinalNormName {
		if branch > 0 && name == b.FinalNormName[0] {
			out.FinalNorm[branch] = out.FinalNorm[0]
			continue
		}
		norm, err := materializeVectorF32(src, name, cfg.HiddenSize)
		if err != nil {
			return TerminalWeights{}, err
		}
		out.FinalNorm[branch] = norm
	}
	head, ok := src.Tensors[b.LMHeadName]
	if !ok {
		head, ok = src.Tensors[b.EmbedName]
	}
	if !ok {
		return TerminalWeights{}, fmt.Errorf("routed lm terminal: missing %s or %s", b.LMHeadName, b.EmbedName)
	}
	if len(head.Shape) != 2 || int(head.Shape[0]) != cfg.VocabSize || int(head.Shape[1]) != cfg.HiddenSize {
		return TerminalWeights{}, fmt.Errorf("routed lm terminal head shape %v, want [%d,%d]", head.Shape, cfg.VocabSize, cfg.HiddenSize)
	}
	out.Head = head
	return out, nil
}
