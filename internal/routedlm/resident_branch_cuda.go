package routedlm

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/binaryschema"
	"overgo/internal/cuda/device"
	"overgo/internal/safetensors"
)

// DeviceBranchWeights is one branch's layer weights on the card, read and uploaded once and lent to each request's
// prefix stacks (branch 0) or generation session (branch 1) in place of their own upload: SenseNova's prepare read and
// uploaded both branches for every picture, about 16 GB each and 10.5 s of its 130 s at 2048 x 2048
// (guidance-ops/resident-branches). Each branch is read as its own path reads it, so the products are unchanged.
type DeviceBranchWeights struct {
	branch    int
	layers    []branchDeviceWeights
	resources device.AllocationSet
}

// BranchWeightBytes counts device storage from the checked headers before reading any payload.
// Matrices retain their BF16 bytes. Each norm is promoted to F32, including the Q/K sections.
func BranchWeightBytes(source *safetensors.Source, cfg Config, binding BranchBinding, branch int) (uint64, error) {
	plans, err := compileBranchLayerPlans(source, cfg, binding, branch)
	if err != nil {
		return 0, err
	}
	var bytes uint64
	for _, p := range plans {
		for _, matrix := range [...]branchTensorPlan{p.q, p.k, p.v, p.o, p.gate, p.up, p.down} {
			bytes += uint64(matrix.tensor.Size())
		}
		bytes += (uint64(p.inputNorm.elements) + uint64(p.postNorm.elements) + 2*uint64(cfg.HeadDim)) * binaryschema.Uint32Bytes
	}
	return bytes, nil
}

// NewDeviceBranchWeights reads and uploads a branch's every layer.
func NewDeviceBranchWeights(ctx context.Context, worker *device.Worker, source *safetensors.Source, cfg Config, binding BranchBinding, branch int) (*DeviceBranchWeights, error) {
	if worker == nil || source == nil || branch < 0 || branch > 1 {
		return nil, errors.New("routed lm branch weights: missing runtime or invalid branch")
	}
	plans, err := compileBranchLayerPlans(source, cfg, binding, branch)
	if err != nil {
		return nil, err
	}
	weights := &DeviceBranchWeights{branch: branch, layers: make([]branchDeviceWeights, cfg.NumHiddenLayers), resources: device.NewAllocationSet(worker)}
	var staging BranchLayerWeights
	for layer, plan := range plans {
		weights.layers[layer], err = uploadBranchWeights(ctx, &weights.resources, plan, &staging)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("routed lm branch %d layer %d: %w", branch, layer, err), weights.resources.Close(context.WithoutCancel(ctx)))
		}
	}
	return weights, nil
}

// streamPlans checks the weights a stack must upload when it cannot borrow a complete resident branch.
func (w *DeviceBranchWeights) streamPlans(source *safetensors.Source, cfg Config, binding BranchBinding, branch int) ([]branchLayerPlan, error) {
	if w != nil && w.branch == branch && len(w.layers) == cfg.NumHiddenLayers && len(w.layers) > 0 {
		return nil, nil
	}
	return compileBranchLayerPlans(source, cfg, binding, branch)
}

// Close frees the branch's weights from the card.
func (w *DeviceBranchWeights) Close(ctx context.Context) error {
	if w == nil {
		return nil
	}
	w.layers = nil
	return w.resources.Close(context.WithoutCancel(ctx))
}
