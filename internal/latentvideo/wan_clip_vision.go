package latentvideo

import (
	"errors"
	"fmt"

	"overgo/internal/hostmath"
	"overgo/internal/safetensors"
)

const wanImageProjectorEps = 1e-5

// WanImageProjector projects CLIP Vision ViT-H/14 penultimate hidden states
// ([tokens, 1280]) into Wan 2.1 Fun's cross-attention space ([tokens, 1536]),
// matching ComfyUI's MLPProj (LayerNorm -> Linear -> GELU -> Linear -> LayerNorm).
type WanImageProjector struct {
	InDim, OutDim   int
	norm0W, norm0B  []float32
	linear1W, bias1 []float32
	linear3W, bias3 []float32
	norm4W, norm4B  []float32
}

// LoadWanImageProjector loads img_emb.proj.{0,1,3,4} from a conditioned Wan
// checkpoint (InP, Control, or Camera).
func LoadWanImageProjector(path string) (*WanImageProjector, error) {
	source, err := openDenoiserSource(path)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	read := func(name string) ([]float32, []uint64, error) {
		t, ok := source.Tensors[name]
		if !ok {
			return nil, nil, fmt.Errorf("wan image projector: tensor %s is absent", name)
		}
		vals, err := safetensors.ReadF32(t)
		if err != nil {
			return nil, nil, fmt.Errorf("wan image projector: %s: %w", name, err)
		}
		return vals, t.Shape, nil
	}
	norm0W, s0, err := read("img_emb.proj.0.weight")
	if err != nil {
		return nil, err
	}
	norm0B, _, err := read("img_emb.proj.0.bias")
	if err != nil {
		return nil, err
	}
	linear1W, _, err := read("img_emb.proj.1.weight")
	if err != nil {
		return nil, err
	}
	bias1, _, err := read("img_emb.proj.1.bias")
	if err != nil {
		return nil, err
	}
	linear3W, s3, err := read("img_emb.proj.3.weight")
	if err != nil {
		return nil, err
	}
	bias3, _, err := read("img_emb.proj.3.bias")
	if err != nil {
		return nil, err
	}
	norm4W, _, err := read("img_emb.proj.4.weight")
	if err != nil {
		return nil, err
	}
	norm4B, _, err := read("img_emb.proj.4.bias")
	if err != nil {
		return nil, err
	}
	if len(s0) != 1 || len(s3) != 2 {
		return nil, fmt.Errorf("wan image projector: unexpected shapes norm0=%v linear3=%v", s0, s3)
	}
	inDim, outDim := int(s0[0]), int(s3[0])
	if int(s3[1]) != inDim || len(norm0B) != inDim || len(linear1W) != inDim*inDim || len(bias1) != inDim ||
		len(bias3) != outDim || len(norm4W) != outDim || len(norm4B) != outDim {
		return nil, fmt.Errorf("wan image projector: tensor shapes disagree for in=%d out=%d", inDim, outDim)
	}
	return &WanImageProjector{
		InDim: inDim, OutDim: outDim,
		norm0W: norm0W, norm0B: norm0B,
		linear1W: linear1W, bias1: bias1,
		linear3W: linear3W, bias3: bias3,
		norm4W: norm4W, norm4B: norm4B,
	}, nil
}

// Project maps flattened [tokens, InDim] CLIP vision penultimate hidden states
// to [tokens, OutDim] image cross-attention context tokens.
func (p *WanImageProjector) Project(penultimate []float32) ([]float32, error) {
	if p == nil || p.InDim <= 0 || p.OutDim <= 0 {
		return nil, errors.New("wan image projector: not loaded")
	}
	if len(penultimate) == 0 || len(penultimate)%p.InDim != 0 {
		return nil, fmt.Errorf("wan image projector: input len %d not a positive multiple of %d", len(penultimate), p.InDim)
	}
	tokens := len(penultimate) / p.InDim
	normed := make([]float32, len(penultimate))
	hostmath.LayerNormInto(normed, penultimate, p.norm0W, p.norm0B, tokens, p.InDim, wanImageProjectorEps)
	mid := make([]float32, len(penultimate))
	hostmath.LinearBias(mid, normed, p.linear1W, p.bias1, tokens, p.InDim, p.InDim)
	hostmath.GELUErfInPlace(mid)
	out := make([]float32, tokens*p.OutDim)
	hostmath.LinearBias(out, mid, p.linear3W, p.bias3, tokens, p.InDim, p.OutDim)
	hostmath.LayerNormInto(out, out, p.norm4W, p.norm4B, tokens, p.OutDim, wanImageProjectorEps)
	return out, nil
}
