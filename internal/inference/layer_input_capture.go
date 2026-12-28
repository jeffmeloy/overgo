package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/representation"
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
	result := make([]int32, 0, r.program.Model.LayerCount())
	for layer := range r.program.Model.LayerCount() {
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
	if layer < 0 || int(layer) >= r.program.Model.LayerCount() {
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
	return r.ExtractProjectedLayerInputs(ctx, tokenIDs, modelapi.ProjectedInputs{}, layerIDs)
}

// ExtractProjectedLayerInputs reads the selected hidden rows of one complete prompt.
// The device path also exposes the final residual before output norm.
// A gated trunk reduces its intermediate streams and ends with the learned mix.
func (r *Runner) ExtractProjectedLayerInputs(ctx context.Context, ids []tokenizer.TokenID, inputs modelapi.ProjectedInputs, layers []int32) (reference.Value, error) {
	h, err := r.lockOpen()
	if err != nil {
		return reference.Value{}, err
	}
	defer r.mu.Unlock()
	hasMedia := inputs.MultiAxisPositions != nil || len(inputs.EmbeddingOverrides)+len(inputs.DeepstackEmbeddings)+len(inputs.BidirectionalAttentionBlocks)+len(inputs.VisualExpertBlocks) > 0
	// Text serving needs no projection support. A host-only media path
	// must still see the original overrides and attention blocks.
	if !r.persistentDeviceCache() || r.spec.NonCausalAttention || (hasMedia && !r.deviceProjectable(inputs, len(ids))) || inputs.Continues() || inputs.BlocksSplit() {
		if r.spec.GatedHyper() {
			return reference.Value{}, errors.New("inference: residual capture requires a complete device prompt")
		}
		_, _, rows, err := h.forwardCachedExtractLayerInputsHeld(ctx, ids, nil, layers, inputs)
		return rows, err
	}
	capture, err := newLayerInputCapture(layers, r.program.Model.LayerCount()+1)
	if err != nil {
		return reference.Value{}, err
	}
	encoder := &deviceEncoder{layerInputCapture: capture, limit: int(slices.Max(layers))}
	if err := h.captureDeviceLayers(ctx, ids, inputs, encoder); err != nil {
		return reference.Value{}, err
	}
	return capture.result(int(r.spec.EmbeddingLength), len(ids))
}

func (h heldRunner) captureDeviceLayers(ctx context.Context, ids []tokenizer.TokenID, inputs modelapi.ProjectedInputs, encoder *deviceEncoder) error {
	if _, err := h.compileProjectedRequestPlan(len(ids), false, inputs); err != nil {
		return err
	}
	// Keep the prompt's product and placement policy. The encoder publishes
	// only the requested taps and never seeds a speculative session.
	plan := h.promptReadPlan(deviceOutputPlan{}, len(ids))
	plan.streams = false
	plan.encoder = encoder
	request := deviceBatchAppend{Tokens: ids, Projected: &inputs}
	_, err := h.forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{request}, plan)
	return err
}

// deviceEncoder keeps only the requested taps. The device reduces the
// streams before readback, then layerInputCapture restores caller order.
type deviceEncoder struct {
	*layerInputCapture
	limit  int
	nodes  []*tensor.Tensor
	layers []int
	// A readout retains post-block residuals on the card, before the
	// structure view reduces streams to their mean.
	readout   *modelapi.LayerReadout
	residuals []*tensor.Tensor
}

func (e *deviceEncoder) tap(b *tensor.Builder, spec model.Spec, layer int, current *tensor.Tensor) {
	if e.readout != nil && layer > 0 {
		e.residuals = append(e.residuals, current)
	}
	if !e.wants(layer) || current == nil {
		return
	}
	if current.Shape.Rank == tensor.TripleExtent {
		current = spec.MeanResidualStreams(b, current)
	}
	e.nodes = append(e.nodes, current)
	e.layers = append(e.layers, layer)
}

// The last block already mixed its streams. Reuse its bound mixer for
// earlier taps, so each retained output needs just one row per position.
func (e *deviceEncoder) mixStreams(b *tensor.Builder, spec model.Spec, head model.LayerGraphWeights) error {
	for i, streams := range e.residuals[:len(e.residuals)-1] {
		mixed, err := model.BuildHyperDraftHeadInput(b, spec, streams, head.HyperHeadNorm, head.HyperHeadDown, head.HyperHeadUp)
		if err != nil {
			return err
		}
		e.residuals[i] = mixed
	}
	return nil
}

func (e *deviceEncoder) collect(ctx context.Context, retained *executor.RetainedOutputs) error {
	for i, node := range e.nodes {
		row, err := retained.CopyToHost(ctx, node)
		if err != nil {
			return err
		}
		e.set(e.layers[i], row)
	}
	return nil
}

// forwardCachedExtractLayerInputsHeld reads pre-layer rows with the runner held.
func (r heldRunner) forwardCachedExtractLayerInputsHeld(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	layerIDs []int32,
	inputs modelapi.ProjectedInputs,
) (reference.Value, *KVCache, reference.Value, error) {
	if !r.forwardProgram().LayerCapture() {
		return reference.Value{}, nil, reference.Value{}, errors.New("inference: cached layer extraction is unsupported for this architecture")
	}
	capture, err := newLayerInputCapture(layerIDs, r.program.Model.LayerCount())
	if err != nil {
		return reference.Value{}, nil, reference.Value{}, err
	}
	hidden, next, err := r.forwardCachedProjectedChunkModeLocked(
		ctx, tokenIDs, cache, inputs, true, capture,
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

func (c *layerInputCapture) result(width, tokens int) (reference.Value, error) {
	if c == nil {
		return reference.Value{}, errors.New("inference: missing layer capture")
	}
	return representation.StackTaps(c.order, c.values, width, tokens)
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
	if !r.forwardProgram().LayerCapture() || r.spec.Loop != nil || r.hasPreloadedWeights() && r.program.Model.CachedGraph() == model.CachedGraphDense ||
		layer <= 0 || layer >= r.program.Model.LayerCount() || last <= 0 || last > len(ids) || edit == nil {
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
