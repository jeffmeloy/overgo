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
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

type layerInputCapture struct {
	editLayer int
	edit      func([]float32) error
	order     []int32
	requested map[int32]struct{}
	values    map[int32]reference.Value
	// Optional exact-attention inputs.
	attnLayer int32
	attnScale float32
	attnHeads int
	attnKV    int
	attnDim   int
	attnQuery reference.Value
	attnKey   reference.Value
}

// AttentionCaptureLayers returns replayable layers.
func (r *Runner) AttentionCaptureLayers() []int32 {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || !r.forwardProgram().LayerCapture() {
		return nil
	}
	result := make([]int32, 0, len(r.weights.Layers))
	for layer := range r.weights.Layers {
		if r.layerProgram(layer).Layer().ExactAttentionReplay() {
			result = append(result, int32(layer))
		}
	}
	return result
}

// ExtractAttention captures one replay boundary.
func (r *Runner) ExtractAttention(ctx context.Context, tokenIDs []tokenizer.TokenID, layer int32) (modelapi.AttentionCapture, error) {
	if r == nil {
		return modelapi.AttentionCapture{}, errRunnerNil
	}
	held, err := r.lockOpen()
	if err != nil {
		return modelapi.AttentionCapture{}, err
	}
	defer r.mu.Unlock()
	return held.extractAttentionHeld(ctx, tokenIDs, layer)
}

// extractAttentionHeld is ExtractAttention with the runner held.
func (r heldRunner) extractAttentionHeld(ctx context.Context, tokenIDs []tokenizer.TokenID, layer int32) (modelapi.AttentionCapture, error) {
	if !r.forwardProgram().LayerCapture() {
		return modelapi.AttentionCapture{}, errors.New("inference: attention capture is unsupported for this architecture")
	}
	if layer < 0 || int(layer) >= len(r.weights.Layers) {
		return modelapi.AttentionCapture{}, fmt.Errorf("inference: attention layer %d is out of range", layer)
	}
	if !r.layerProgram(int(layer)).Layer().ExactAttentionReplay() {
		return modelapi.AttentionCapture{}, fmt.Errorf("inference: attention layer %d policy cannot be replayed exactly", layer)
	}
	capture := &layerInputCapture{
		requested: map[int32]struct{}{},
		attnLayer: layer,
	}
	if _, _, err := r.forwardCachedProjectedChunkModeLocked(
		ctx, tokenIDs, nil, modelapi.ProjectedInputs{}, true, capture,
	); err != nil {
		return modelapi.AttentionCapture{}, err
	}
	if capture.attnQuery.Data == nil || capture.attnKey.Data == nil {
		return modelapi.AttentionCapture{}, fmt.Errorf("inference: layer %d does not expose attention query (unsupported block type)", layer)
	}
	return modelapi.AttentionCapture{
		Layer: int(layer), Tokens: len(tokenIDs),
		Heads: capture.attnHeads, KVHeads: capture.attnKV, HeadDim: capture.attnDim,
		Scale: capture.attnScale, Query: capture.attnQuery, Key: capture.attnKey,
	}, nil
}

// ExtractLayerInputs: full-sequence pre-layer hidden rows.
func (r *Runner) ExtractLayerInputs(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	layerIDs []int32,
) (reference.Value, error) {
	_, _, features, err := r.ForwardCachedExtractLayerInputs(ctx, tokenIDs, nil, layerIDs)
	return features, err
}

// ForwardCachedExtractLayerInputs: cached forward plus pre-layer rows.
func (r *Runner) ForwardCachedExtractLayerInputs(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	layerIDs []int32,
) (reference.Value, *KVCache, reference.Value, error) {
	if r == nil {
		return reference.Value{}, nil, reference.Value{}, errRunnerNil
	}
	held, err := r.lockOpen()
	if err != nil {
		return reference.Value{}, nil, reference.Value{}, err
	}
	defer r.mu.Unlock()
	return held.forwardCachedExtractLayerInputsHeld(ctx, tokenIDs, cache, layerIDs)
}

// forwardCachedExtractLayerInputsHeld is ForwardCachedExtractLayerInputs with the runner held.
func (r heldRunner) forwardCachedExtractLayerInputsHeld(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	layerIDs []int32,
) (reference.Value, *KVCache, reference.Value, error) {
	if !r.forwardProgram().LayerCapture() {
		return reference.Value{}, nil, reference.Value{}, errors.New("inference: cached layer extraction is unsupported for this architecture")
	}
	capture, err := newLayerInputCapture(layerIDs, len(r.weights.Layers))
	if err != nil {
		return reference.Value{}, nil, reference.Value{}, err
	}
	hidden, next, err := r.forwardCachedProjectedChunkModeLocked(
		ctx, tokenIDs, cache, modelapi.ProjectedInputs{}, true, capture,
	)
	if err != nil {
		return reference.Value{}, nil, reference.Value{}, err
	}
	extracted, err := capture.result(int(r.spec.EmbeddingLength), len(tokenIDs))
	if err != nil {
		return reference.Value{}, nil, reference.Value{}, err
	}
	return hidden, next, extracted, nil
}

func newLayerInputCapture(layerIDs []int32, layers int) (*layerInputCapture, error) {
	if len(layerIDs) == 0 {
		return nil, errors.New("inference: extraction layer list is empty")
	}
	capture := &layerInputCapture{
		order:     slices.Clone(layerIDs),
		requested: make(map[int32]struct{}, len(layerIDs)),
		values:    make(map[int32]reference.Value, len(layerIDs)),
		attnLayer: -1,
	}
	for _, layer := range layerIDs {
		if layer < 0 || int(layer) >= layers {
			return nil, fmt.Errorf("inference: extraction layer %d is out of range", layer)
		}
		capture.requested[layer] = struct{}{}
	}
	return capture, nil
}

func (c *layerInputCapture) wants(layer int) bool {
	if c == nil {
		return false
	}
	_, ok := c.requested[int32(layer)]
	return ok
}

func (c *layerInputCapture) set(layer int, value reference.Value) {
	if !c.wants(layer) {
		return
	}
	c.values[int32(layer)] = value
}

func (c *layerInputCapture) result(expectedExtent, expectedTokens int) (reference.Value, error) {
	if c == nil || expectedExtent <= 0 || expectedTokens <= 0 {
		return reference.Value{}, errors.New("inference: layer extraction state is invalid")
	}
	result := reference.Value{
		Shape: tensor.MustShape(uint64(expectedExtent*len(c.order)), uint64(expectedTokens)),
		Data:  make([]float32, expectedExtent*len(c.order)*expectedTokens),
	}
	for order, layer := range c.order {
		value, ok := c.values[layer]
		extent, tokens, valid := value.MatrixExtents()
		if !ok || !valid || extent != expectedExtent || tokens != expectedTokens {
			return reference.Value{}, fmt.Errorf("inference: extraction layer %d was not captured", layer)
		}
		for token := range expectedTokens {
			source := token * expectedExtent
			destination := (token*len(c.order) + order) * expectedExtent
			copy(result.Data[destination:destination+expectedExtent], value.Data[source:source+expectedExtent])
		}
	}
	return result, nil
}

// intervene isolates a single edit from the activation that produced it.
// A failed edit cannot leak a partially written matrix into attention.
func (c *layerInputCapture) intervene(value *reference.Value) error {
	data := slices.Clone(value.Data)
	if err := c.edit(data); err != nil {
		return err
	}
	if !checked.AllFinite32(data) {
		return errors.New("inference: nonfinite layer intervention")
	}
	c.edit = nil
	value.Data = data
	return nil
}

// ProbeLayerLogits runs an uncached sequence with one intervention on the
// input to a layer and returns the trailing rows of vocabulary logits.
// The edit receives a private matrix in token order after a complete block.
// It runs under the runner lock and must not call back into the runner.
func (r *Runner) ProbeLayerLogits(ctx context.Context, ids []tokenizer.TokenID, layer, last int, edit func([]float32) error) ([]float32, error) {
	held, err := r.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	if !r.forwardProgram().LayerCapture() || r.hasPreloadedWeights() && r.program.Model.CachedGraph() == model.CachedGraphDense ||
		layer <= 0 || layer >= len(r.weights.Layers) || last <= 0 || last > len(ids) || edit == nil {
		return nil, errors.New("inference: invalid layer probe or unsupported capture path")
	}
	capture := &layerInputCapture{attnLayer: -1, editLayer: layer, edit: edit}
	hidden, _, err := held.forwardCachedProjectedChunkModeLocked(ctx, ids, nil, modelapi.ProjectedInputs{}, true, capture)
	if err != nil {
		return nil, err
	}
	if capture.edit != nil {
		return nil, errors.New("inference: layer intervention did not run")
	}
	tail, err := hidden.Rows(uint64(len(ids)-last), uint64(last))
	if err != nil {
		return nil, err
	}
	logits, err := held.logitsBatch(ctx, held.outputTensor(), tail)
	return logits.Data, err
}
