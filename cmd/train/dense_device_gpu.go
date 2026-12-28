package main

import (
	"fmt"

	"overgo/internal/cuda/device"
	"overgo/internal/densecausal"
	"overgo/internal/densecausaltrain"
	"overgo/internal/trainingworkflow"
)

// The dense-causal device trainer steps through the CUDA worker, which only
// the Windows build carries, so it registers itself here.
func init() { denseDevice = trainDenseResident }

// trainDenseResident trains the workflow's dense-causal model resident on
// the first device, one step a group of weighted sequences, refusing a model
// the resident backend cannot serve before it opens the device.
func trainDenseResident(model *densecausal.Model, groups [][]densecausal.WeightedSequence, learningRate, momentum float64, freezeLexical bool, resume *densecausal.TrainState, observe densecausal.TrainObserver, costs []trainingworkflow.RewardGroupCost) ([]float64, int, densecausal.TrainState, error) {
	if ok, reason := densecausal.DeviceTrainingSupported(model.Dims); !ok {
		return nil, 0, densecausal.TrainState{}, fmt.Errorf("CUDA training unsupported: %s", reason)
	}
	worker, err := device.New(0)
	if err != nil {
		return nil, 0, densecausal.TrainState{}, fmt.Errorf("CUDA training unavailable: %w", err)
	}
	defer worker.Close()
	if costs != nil && len(costs) != len(groups) {
		return nil, 0, densecausal.TrainState{}, fmt.Errorf("reward run: missing group costs")
	}
	result, err := densecausaltrain.TrainDeviceResidentWeighted(model, worker, groups, learningRate, momentum, densecausaltrain.Options{
		FrozenLexical: freezeLexical, Resume: resume, Observe: observe, Measure: costs != nil,
	})
	if costs != nil && err == nil {
		m := result.Measurement
		if len(m.ForwardBackwardSteps) != len(result.Losses) || len(m.DeviceUpdateSteps) != len(result.Losses) {
			return nil, 0, densecausal.TrainState{}, fmt.Errorf("reward run: incomplete resident step measurements")
		}
		step := 0
		for i := range costs {
			if costs[i].Skipped {
				continue
			}
			if step >= len(result.Losses) {
				return nil, 0, densecausal.TrainState{}, fmt.Errorf("reward run: missing update for group %d", i+1)
			}
			elapsed := m.ForwardBackwardSteps[step] + m.DeviceUpdateSteps[step]
			costs[i].Resident = &elapsed
			step++
		}
	}
	return result.Losses, result.Skipped, result.State, err
}
