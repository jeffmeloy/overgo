//go:build modeltest

package inference

import (
	"context"
	"errors"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// ReplayBlockAttention builds a private, whole-prompt graph through the
// trunk's actual output head. The replay returns the logits node first and
// the attention inputs it needs beside it. No cache is kept across arms.
func (r *Runner) ReplayBlockAttention(ctx context.Context, ids []tokenizer.TokenID, replay func(
	*tensor.Builder, *tensor.Tensor, []model.LayerPlan, map[*tensor.Tensor]reference.Value,
) ([]*tensor.Tensor, error)) (map[*tensor.Tensor]reference.Value, error) {
	h, err := r.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	var layers []model.LayerPlan
	for i := range r.weights.Layers {
		plan := r.layerProgram(i).Layer()
		if plan.AttentionGraph.BlockSize != 0 {
			layers = append(layers, plan)
		}
	}
	if len(layers) == 0 || !r.persistentDeviceCache() || len(ids) <= int(r.spec.IndexerTopK) {
		return nil, errors.New("indexer replay needs a block-sparse device prompt past its budget")
	}
	// As in TestInt8KVDecodingMatchesPlainDecoding, use the model's
	// explicit block selector and floating-point K/V in every arm. The
	// fused QSA operator keeps both the selection and the keys private.
	cells := r.qsaLayers
	r.qsaLayers = nil
	defer func() { r.qsaLayers = cells }()
	rt := h.newInferenceGraphRuntime(ctx)
	plan := h.promptReadPlan(deviceOutputPlan{}, len(ids))
	rt.builder.SetPromptExperts(plan.promptExperts)
	var device tensor.InputBindings[driver.DevicePtr]
	graph, err := h.buildDeviceCachedBatchBranch(ctx, rt.builder, 0, ids, nil, executor.DeviceValue{}, 1, plan, tensor.CacheWriteConcat, rt.host, &device, nil, nil, 0, false, nil)
	if err != nil {
		return nil, err
	}
	outputs, err := replay(rt.builder, graph.logits, layers, rt.host)
	if err != nil {
		return nil, err
	}
	if graph.loadInputs != nil {
		if err := graph.loadInputs(); err != nil {
			return nil, err
		}
	}
	rt.feeds.AddDevice(device)
	results, err := rt.execute(outputs...)
	if err != nil {
		return nil, err
	}
	row := results[outputs[0]]
	row.Data = r.finalizeLogits(row.Data)
	results[outputs[0]] = row
	return results, nil
}
