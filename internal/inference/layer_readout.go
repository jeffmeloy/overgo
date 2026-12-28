package inference

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// ExtractLayerReadout captures one pre-layer structure view and every
// post-layer readout in the same uncached text forward.
func (r *Runner) ExtractLayerReadout(ctx context.Context, ids []tokenizer.TokenID, layer int32) (reference.Value, *modelapi.LayerReadout, error) {
	h, err := r.lockOpen()
	if err != nil {
		return reference.Value{}, nil, err
	}
	defer r.mu.Unlock()
	count := r.program.Model.LayerCount()
	if !r.forwardProgram().LayerCapture() || r.spec.NonCausalAttention || r.spec.IsEncoderOnly() || count == 0 || r.spec.VocabularySize == 0 {
		return reference.Value{}, nil, fmt.Errorf("inference: layer readout requires a causal vocabulary head and layer taps: %w", errors.ErrUnsupported)
	}
	if _, draft, ok := r.lookupSingleHeadMTP(); ok && draft.MTPOnly {
		return reference.Value{}, nil, fmt.Errorf("inference: a draft alone has no target output for layer readout: %w", errors.ErrUnsupported)
	}
	if len(ids) < 2 || layer < 0 || int(layer) >= count {
		return reference.Value{}, nil, errors.New("inference: layer readout needs two or more positions and a valid structure layer")
	}
	var report modelapi.LayerReadout
	layers := []int32{layer}
	device := r.persistentDeviceCache()
	if !device {
		if r.spec.GatedHyper() {
			return reference.Value{}, nil, fmt.Errorf("inference: gated residual readout requires device stream taps: %w", errors.ErrUnsupported)
		}
		// Each intermediate output is the next block's input.
		layers = make([]int32, count)
		for i := range layers {
			layers[i] = int32(i)
		}
	}
	capture, err := newLayerInputCapture(layers, count)
	if err != nil {
		return reference.Value{}, nil, err
	}
	if device {
		encoder := &deviceEncoder{layerInputCapture: capture, limit: count, readout: &report}
		err = h.captureDeviceLayers(ctx, ids, modelapi.ProjectedInputs{}, encoder)
	} else {
		final, _, forwardErr := h.forwardCachedProjectedChunkModeLocked(ctx, ids, nil, modelapi.ProjectedInputs{}, false, capture)
		if forwardErr != nil {
			return reference.Value{}, nil, forwardErr
		}
		capture.values[int32(count)] = final
		err = h.readLayers(ctx, &report, len(ids), func(i int) (reference.Value, error) {
			hidden, err := h.runOutputNorm(ctx, capture.values[int32(i+1)])
			if err != nil {
				return reference.Value{}, err
			}
			return h.projectAllLogits(ctx, hidden)
		})
	}
	if err != nil {
		return reference.Value{}, nil, err
	}
	state := capture.values[layer]
	if rows, ok := r.spec.SequenceRows(state); !ok || rows != uint64(len(ids)) {
		return reference.Value{}, nil, errors.New("inference: incomplete structure tap")
	}
	return state, &report, nil
}

// Keep residuals on the card and project one layer at a time. Only the
// structure view and one layer's vocabulary rows need host storage.
func (r heldRunner) deviceLayerReadout(ctx context.Context, encoder *deviceEncoder, retained *executor.RetainedOutputs, positions int) error {
	if len(encoder.residuals) != r.program.Model.LayerCount() {
		return errors.New("inference: incomplete layer readout taps")
	}
	return r.readLayers(ctx, encoder.readout, positions, func(i int) (reference.Value, error) {
		node := encoder.residuals[i]
		value, ok := retained.Value(node)
		if !ok {
			return reference.Value{}, errors.New("inference: missing layer readout residual")
		}
		runtime := r.newInferenceGraphRuntime(ctx)
		input := runtime.builder.Input("readout.residual", node.Type, value.Shape)
		runtime.feeds.SetDevice(input, value.Pointer)
		hidden, err := r.buildOutputNorm(runtime.builder, input, runtime.weight)
		if err != nil {
			return reference.Value{}, err
		}
		return r.graphLogitsBatch(runtime, r.outputTensor(), hidden, uint64(positions))
	})
}

func (r heldRunner) readLayers(ctx context.Context, report *modelapi.LayerReadout, positions int, project func(int) (reference.Value, error)) error {
	order := make([]int, r.program.Model.LayerCount())
	for i := range order {
		order[i] = int(r.layerProgram(i).Layer().Layer)
	}
	return scoreLayerReadout(ctx, report, order, positions, int(r.spec.VocabularySize), project)
}

func scoreLayerReadout(ctx context.Context, report *modelapi.LayerReadout, order []int, positions, vocabulary int, project func(int) (reference.Value, error)) error {
	report.Visits = len(order)
	report.Layers = make([]modelapi.LayerPrediction, len(order))
	report.Emitted = make([]tokenizer.TokenID, positions)
	report.ControlPositions = make([]int, positions)
	for i := range positions {
		report.ControlPositions[i] = (i + 1) % positions
	}
	passes := make(map[int]int)
	for i, layer := range order {
		passes[layer]++
		report.Layers[i] = modelapi.LayerPrediction{Layer: layer, Pass: passes[layer], Tokens: make([]modelapi.TokenPrediction, positions)}
	}
	// Score the last visit first to fix every target before reading earlier layers.
	for i := len(order) - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return err
		}
		logits, err := project(i)
		if err != nil {
			return fmt.Errorf("inference: layer readout visit %d: %w", i, err)
		}
		if width, rows, ok := logits.MatrixExtents(); !ok || width != vocabulary || rows != positions {
			return errors.New("inference: incompatible layer readout logits")
		}
		layer := &report.Layers[i]
		var hits, control int
		for p := range positions {
			row := logits.Data[p*vocabulary : (p+1)*vocabulary]
			top := greedyTokenID(row)
			if i == len(order)-1 {
				report.Emitted[p] = top
			}
			target := int(report.Emitted[p])
			nll, err := negativeLogProbability(row, target)
			if err != nil {
				return err
			}
			rank := 1
			for id, value := range row {
				if value > row[target] || value == row[target] && id < target {
					rank++
				}
			}
			layer.Tokens[p] = modelapi.TokenPrediction{Top: top, Rank: rank, LogProbability: -nll}
			if rank == 1 {
				hits++
			}
		}
		for p, other := range report.ControlPositions {
			if layer.Tokens[other].Top == report.Emitted[p] {
				control++
			}
		}
		layer.Agreement = float64(hits) / float64(positions)
		layer.ControlAgreement = float64(control) / float64(positions)
	}
	return nil
}
