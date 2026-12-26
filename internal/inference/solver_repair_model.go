//go:build modeltest

package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// SolverRepairVectors replays the last full-attention block at the first
// mistaken token. The key is the actual gated activation going into its
// down projection. The proposed residual direction increases the desired
// token's score relative to the emitted token through the final norm and
// tied head, holding the RMS denominator fixed.
func (r *Runner) SolverRepairVectors(ctx context.Context, prefix []tokenizer.TokenID, want, got tokenizer.TokenID) (key, direction []float32, err error) {
	h, err := r.lockOpen()
	if err != nil {
		return nil, nil, err
	}
	defer r.mu.Unlock()
	last := len(r.weights.Layers) - 1
	if last < 0 || len(prefix) == 0 || r.weights.Layers[last].Recurrent || len(r.loraAdapters) != 0 || want == got {
		return nil, nil, errors.New("solver probe needs a fresh decoder and divergent tokens")
	}
	_, _, hidden, err := h.forwardCachedExtractLayerInputsHeld(ctx, prefix, nil, []int32{int32(last)}, modelapi.ProjectedInputs{})
	if err != nil {
		return nil, nil, err
	}
	rt := h.newInferenceGraphRuntime(ctx)
	weights, err := rt.layer(r.weights.Layers[last], fmt.Sprintf("blk.%d.", last))
	if err != nil {
		return nil, nil, err
	}
	seq, err := r.planForwardSequence(prefix, 0, 0)
	if err != nil {
		return nil, nil, err
	}
	program := r.layerProgram(last)
	if _, err := bindLayerSideInputs(rt.builder, r.spec, seq.positions, program.Layer(), rt.host, &weights, layerSideInputs{}); err != nil {
		return nil, nil, err
	}
	block, err := program.Build(model.CachedBlockContext{Builder: rt.builder, Input: rt.input("input", hidden), Positions: seq.positions, TokenRows: seq.rows, Layer: uint32(last)}, weights)
	if err != nil {
		return nil, nil, err
	}
	nodes, err := tensor.Topological(block.Output)
	if err != nil {
		return nil, nil, err
	}
	for _, node := range nodes {
		if node.Op != tensor.OpMulMat || node.Inputs[0] != weights.FeedForwardDown {
			continue
		}
		input := node.Inputs[1]
		result, err := rt.execute(block.Output, input)
		if err != nil {
			return nil, nil, err
		}
		row, err := result[input].Rows(uint64(len(prefix)-1), 1)
		if err != nil {
			return nil, nil, err
		}
		key = slices.Clone(row.Data)
		break
	}
	if len(key) == 0 || !checked.AllFinite32(key) {
		return nil, nil, errors.New("missing or nonfinite down-projection input")
	}
	head, err := h.gatherTensor(ctx, r.outputTensor(), []uint32{uint32(want), uint32(got)})
	if err != nil {
		return nil, nil, err
	}
	norm, err := r.hostTensor(ctx, r.weights.OutputNorm)
	if err != nil {
		return nil, nil, err
	}
	direction = make([]float32, len(norm.Data))
	for i, v := range norm.Data {
		direction[i] = v * (head.Data[i] - head.Data[len(direction)+i])
	}
	return key, direction, nil
}

// SolverRepairAdapters binds only the last BF16 down projection. Attaching
// after residency leaves its original product intact even at scale zero.
// The runner owns detached copies. Passing no pairs restores its initial
// signature. Changes are confined to private model-test runners.
func (r *Runner) SolverRepairAdapters(base string, pairs ...model.LoRAWeight) error {
	h, err := r.lockOpen()
	if err != nil {
		return err
	}
	defer r.mu.Unlock()
	if base != r.ModelID().String() || len(r.weights.Layers) == 0 || h.card.projections != NativeProjections {
		return errors.New("wrong solver base or arithmetic")
	}
	w := r.weights.Layers[len(r.weights.Layers)-1].FeedForwardDown
	if w == nil || w.Type != dtype.BF16 || w.Dimensions != 2 {
		return errors.New("solver needs a BF16 down projection")
	}
	next := make([]loadedLoRA, len(pairs))
	for i, pair := range pairs {
		if pair.Embedding || !tensor.IsMatrix(pair.A.Shape, w.Shape[0], 1) || !tensor.IsMatrix(pair.B.Shape, 1, w.Shape[1]) ||
			len(pair.A.Data) != int(w.Shape[0]) || len(pair.B.Data) != int(w.Shape[1]) || !checked.AllFinite32(pair.A.Data) || !checked.AllFinite32(pair.B.Data) {
			return errors.New("invalid solver rank-one factors")
		}
		adapter := &model.LoRAAdapter{Alpha: 1, Weights: map[string]model.LoRAWeight{w.Name: {A: pair.A.Clone(), B: pair.B.Clone()}}}
		next[i] = loadedLoRA{adapter: adapter, signature: loRAStaticSignature(adapter)}
	}
	if _, err := releasePromptCaches(h.detachPromptCaches()); err != nil {
		return err
	}
	r.loraAdapters = next
	return nil
}

// SolverRepairProjection exercises the resident weight and the same LoRA
// graph as generation, independently of the rest of the decoder.
func (r *Runner) SolverRepairProjection(ctx context.Context, key []float32) ([]float32, error) {
	h, err := r.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	rt := h.newInferenceGraphRuntime(ctx)
	w, err := rt.weight(*r.weights.Layers[len(r.weights.Layers)-1].FeedForwardDown)
	if err != nil {
		return nil, err
	}
	if r.hasPreloadedWeights() && w.Type != dtype.BF16 || w.Shape.Dims[0] != uint64(len(key)) {
		return nil, errors.New("wrong resident solver projection")
	}
	in := rt.input("key", reference.Value{Shape: tensor.MustShape(uint64(len(key)), 1), Data: key})
	out := rt.builder.MulMat(w, in)
	if err := rt.builder.Err(); err != nil {
		return nil, err
	}
	result, err := rt.execute(out)
	if err != nil {
		return nil, err
	}
	return slices.Clone(result[out].Data), nil
}
