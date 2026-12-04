//go:build cudatest

package hybridtrain

import (
	"math"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/optimizer"
	"overgo/internal/testcheck"
)

// TestHybridTrainHostMasterStreamedMatchesHost verifies the host-master
// streamed lane reproduces the host trajectory (same 8+2 FP32 Newton-Schulz
// schedule, so parity is tight).
func TestHybridTrainHostMasterStreamedMatchesHost(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()

	cfg := smallHybrid()
	ocfg := optimizer.Config{BaseLearningRate: testLearningRate, Momentum: testMomentum, Schedule: optimizer.ScheduleConstant}

	host := testcheck.Must(BuildModel(cfg, testSeed))(t)
	streamed := testcheck.Must(BuildModel(cfg, testSeed))(t)
	hostTraj := testcheck.Must(host.TrainHost(testSteps, ocfg, TrainingOptions{}))(t)
	observed := 0
	streamedTraj := testcheck.Must(streamed.TrainHostMasterStreamed(worker, testSteps, ocfg, TrainingOptions{Observe: func(step int, loss float64) error {
		if step != observed {
			t.Fatalf("observer saw step %d, want %d", step, observed)
		}
		observed++
		return nil
	}}))(t)
	if observed != testSteps {
		t.Fatalf("observer saw %d steps, want %d", observed, testSteps)
	}
	var maxRel float64
	for i := range hostTraj {
		r := math.Abs(hostTraj[i]-streamedTraj[i]) / (math.Abs(hostTraj[i]) + 1e-9)
		maxRel = max(maxRel, r)
		t.Logf("step %d  host=%.6f  streamed=%.6f  rel=%.3e", i, hostTraj[i], streamedTraj[i], r)
	}
	if !(streamedTraj[len(streamedTraj)-1] < streamedTraj[0]) {
		t.Fatalf("streamed loss did not decrease: %.6f -> %.6f", streamedTraj[0], streamedTraj[len(streamedTraj)-1])
	}
	const relTol = 5e-3
	if maxRel > relTol {
		t.Errorf("streamed trajectory parity maxRel %.3e > %.1e", maxRel, relTol)
	}
}

// TestHybridTrainLayerStreamedMatchesFullSlab proves the layer-streamed
// lifecycle (per-layer gradient scratch, Muon step fused into the backward
// walk) produces the SAME trajectory as the full-slab host-master lane. The
// per-group Muon math is identical work on identical inputs — a layer's step
// applies only after its own backward consumed its pre-step weights — so the
// tolerance is exact: bitwise-equal losses.
func TestHybridTrainLayerStreamedMatchesFullSlab(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()

	cfg := smallHybrid()
	ocfg := optimizer.Config{BaseLearningRate: testLearningRate, Momentum: testMomentum, Schedule: optimizer.ScheduleConstant}

	fullSlab := testcheck.Must(BuildModel(cfg, testSeed))(t)
	layered := testcheck.Must(BuildModel(cfg, testSeed))(t)
	fullTraj := testcheck.Must(fullSlab.TrainHostMasterStreamed(worker, testSteps, ocfg, TrainingOptions{}))(t)
	observed := 0
	layerTraj := testcheck.Must(layered.TrainHostMasterLayerStreamed(worker, testSteps, ocfg, TrainingOptions{Observe: func(step int, loss float64) error {
		if step != observed {
			t.Fatalf("observer saw step %d, want %d", step, observed)
		}
		observed++
		return nil
	}}))(t)
	if observed != testSteps {
		t.Fatalf("observer saw %d steps, want %d", observed, testSteps)
	}
	for i := range fullTraj {
		t.Logf("step %d  full-slab=%.9f  layer-streamed=%.9f", i, fullTraj[i], layerTraj[i])
		if layerTraj[i] != fullTraj[i] {
			t.Errorf("step %d trajectory diverged: full-slab %.17g, layer-streamed %.17g", i, fullTraj[i], layerTraj[i])
		}
	}
	if !(layerTraj[len(layerTraj)-1] < layerTraj[0]) {
		t.Fatalf("layer-streamed loss did not decrease: %.6f -> %.6f", layerTraj[0], layerTraj[len(layerTraj)-1])
	}
	// The trained masters must agree too, not just the loss scalars.
	for i := range fullSlab.matW {
		if fullSlab.matW[i] != layered.matW[i] {
			t.Fatalf("trained matrix masters diverged at element %d: %g vs %g", i, fullSlab.matW[i], layered.matW[i])
		}
	}
	for i := range fullSlab.vecW {
		if fullSlab.vecW[i] != layered.vecW[i] {
			t.Fatalf("trained vector params diverged at element %d: %g vs %g", i, fullSlab.vecW[i], layered.vecW[i])
		}
	}
}
