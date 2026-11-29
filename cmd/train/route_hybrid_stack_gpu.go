//go:build windows || linux

package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"time"

	"overgo/internal/checked"
	"overgo/internal/clioptions"
	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/hybridtrain"
	"overgo/internal/model"
	"overgo/internal/optimizer"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/quant"
	"overgo/internal/runrecord"
	"overgo/internal/tensor"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// The hybrid-stack route trains through the CUDA worker, which only the
// Windows build carries, so it registers itself here.
func init() { trainRoutes["hybrid-stack"] = trainHybridStack }

// The layer-streamed memory budget's arithmetic: an f32 is four bytes, the
// bounded lane keeps masters and momentum as two full slabs, and full
// triplication keeps masters, gradients and momentum, as vectors always do.
const (
	f32Bytes           = 4
	boundedMasterSlabs = 2
	tripledSlabs       = 3
)

// boundedBytes is the host memory the layer-streamed lane's budget holds:
// masters and momentum, one layer's gradient scratch, and the vectors'
// parameters, gradients and momentum.
func boundedBytes(budget hybridtrain.LayerStreamedBudget) int64 {
	return f32Bytes * int64(boundedMasterSlabs*budget.MasterElems+budget.ScratchElems+tripledSlabs*budget.VectorElems)
}

// setMemoryLimit sets the Go memory limit the layer-streamed lane runs under,
// its budget, and returns it. The masters and momentum are live for the whole
// run, so the collector's default pacing would let the heap grow to twice
// them; under the limit it collects as the heap nears the budget, which costs
// little, since the slabs hold no pointers to mark. On Qwen3.5-9B the limit at
// the budget held the process to 56.9 GB at most and stepped in 2m49s, where
// a hand-set 68 GiB held 72.2 GB and stepped in 3m04s.
func setMemoryLimit(budget hybridtrain.LayerStreamedBudget) int64 {
	limit := boundedBytes(budget)
	debug.SetMemoryLimit(limit)
	return limit
}

type servingFixture struct {
	Cases []struct {
		Name      string   `json:"name"`
		PromptIDs []uint32 `json:"prompt_ids"`
	} `json:"cases"`
}

// promptTokens returns the named case's token IDs from the serving fixture.
func promptTokens(path string, raw []byte, caseName string) ([]uint32, error) {
	var fixture servingFixture
	if err := json.Unmarshal(raw, &fixture); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	for _, item := range fixture.Cases {
		if item.Name == caseName {
			if len(item.PromptIDs) < shortestNextTokenWindow {
				return nil, fmt.Errorf("fixture case %q has %d token IDs, need at least %d", caseName, len(item.PromptIDs), shortestNextTokenWindow)
			}
			return item.PromptIDs, nil
		}
	}
	return nil, fmt.Errorf("fixture %s has no case %q", path, caseName)
}

// trainHybridStack is the hybrid-stack route: bounded observed full-stack
// training of a real hybrid artifact (a mixed full-attention and gated-delta
// decoder stack). It is the production driver of the host-master streamed
// training lane and the reproducible generator of its verification
// evidence: it binds every layer of the artifact as f32 masters decoded from
// the serving storage, derives the stack geometry and the Muon
// hyperparameters from the artifact's own declarations (base LR from the
// parameter count, momentum from the CLT effective-samples rule, a constant
// schedule), trains the model's hidden-state objective on real token rows,
// requires a strictly decreasing finite loss trajectory, and publishes the
// trained stack as a checkpoint. A first-step wall projection guard aborts a
// run that cannot finish inside -max-wall.
func trainHybridStack(ctx context.Context, flags *flag.FlagSet, args []string) (err error) {
	modelPath := flags.String("model", "", "GGUF artifact path")
	fixturePath := flags.String("fixture", filepath.Join("fixtures", "qwen35_4b_serving_golden.json"), "serving fixture holding the prompt token IDs")
	caseName := flags.String("case", "capital", "fixture case whose prompt IDs feed the objective")
	steps := clioptions.IntOverride(flags, "steps", "required observed training steps")
	maxWall := clioptions.DurationOverride(flags, "max-wall", "optional projected-wall bound")
	inspect := flags.Bool("inspect", false, "print the artifact census and exit without training")
	out := flags.String("out", "", "directory the trained stack's checkpoint publishes to")
	storePath := flags.String("store", "", "OvergoDB for the session observation, recipe authority and checkpoint record; empty resolves through the data root")
	lane := flags.String("lane", "full-slab", "training lane: full-slab (masters+gradients+momentum all full host slabs) or layer-streamed (bounded host triplication: gradients never exceed one layer)")
	roundTrip := flags.Bool("serving-roundtrip", false, "after training, requantize layer 0's mlp gate masters to their declared serving dtype and re-evaluate the objective through the round trip")
	proof := proofFlag(flags)
	if err := parseProving(flags, args, proof); err != nil {
		return err
	}
	if err := dataroot.ResolveStore(storePath); err != nil {
		return err
	}
	if *lane != "full-slab" && *lane != "layer-streamed" {
		return fmt.Errorf("%s: -lane must be full-slab or layer-streamed, got %q", flags.Name(), *lane)
	}
	if *modelPath == "" || (*out == "" && !*inspect) {
		return fmt.Errorf("%s: -model, and -out to train, are required", flags.Name())
	}
	if *inspect {
		return printCensus(*modelPath)
	}
	if *steps < tensor.PairedExtent {
		return fmt.Errorf("-steps must be at least %d to observe a loss decrease", tensor.PairedExtent)
	}

	store, err := overgodb.Open(*storePath)
	if err != nil {
		return err
	}
	defer store.Close()
	session, err := openSession(ctx, store, *modelPath, *fixturePath)
	if err != nil {
		return err
	}
	session.proof = *proof
	defer session.settle(ctx, &err)
	// The fixture is the bytes the session's recipe grounds.
	fixture := session.data
	tokens, err := promptTokens(*fixturePath, fixture, *caseName)
	if err != nil {
		return err
	}
	fmt.Printf("artifact: %s\n", *modelPath)
	fmt.Printf("objective tokens: case=%q ids=%v (%d prediction rows)\n", *caseName, tokens, len(tokens)-1)

	loadStart := time.Now()
	trained, err := hybridtrain.LoadStackArtifact(ctx, *modelPath, tokens)
	if err != nil {
		return err
	}
	loadWall := time.Since(loadStart)
	attention, recurrent := 0, 0
	for _, kind := range trained.Cfg.Types {
		if kind == hybridtrain.LinearAttention {
			recurrent++
		} else {
			attention++
		}
	}
	total := trained.MatrixParamCount() + trained.VectorParamCount()
	plan, err := trainingprogram.CompileProbeSessionPlan(trainingprogram.ProbeSpec{
		Objective: session.authority.Objective, Updates: *steps, MaximumSequence: len(tokens),
		MaxProjectedWall: *maxWall, Parameters: total, Optimizer: session.authority.Optimizer,
	})
	if err != nil {
		return err
	}
	config := plan.Optimizer()
	fmt.Printf("stack census: %d layers (%d attention, %d recurrent)\n", len(trained.Cfg.Types), attention, recurrent)
	fmt.Printf("trainable parameters: %d matrix + %d vector = %d total\n",
		trained.MatrixParamCount(), trained.VectorParamCount(), total)
	fmt.Printf("derived hyperparameters: baseLR=%.6g momentum=%.6g schedule=constant (no free knobs)\n",
		config.BaseLearningRate, config.Momentum)
	fmt.Printf("load wall: %s  program=%s\n", loadWall.Round(time.Millisecond), trained.Program().ID())
	session.observer.Phase(runrecord.PhaseLoad, loadWall)
	runtime.GC()
	if *lane == "layer-streamed" {
		budget, err := trained.LayerStreamedBudget()
		if err != nil {
			return err
		}
		fmt.Printf("memory budget (%s, bounded host triplication):\n", *lane)
		fmt.Printf("  masters       %14d bytes (%d f32, full host slab — the forward needs it)\n", f32Bytes*budget.MasterElems, budget.MasterElems)
		fmt.Printf("  momentum      %14d bytes (%d f32, full host slab — persists across steps)\n", f32Bytes*budget.MomentumElems, budget.MomentumElems)
		fmt.Printf("  grad scratch  %14d bytes (largest layer, %d f32 — gradients NEVER triplicate)\n", f32Bytes*budget.ScratchElems, budget.ScratchElems)
		fmt.Printf("  vectors       %14d bytes (%d f32, params+grads+momentum host-side)\n", tripledSlabs*f32Bytes*budget.VectorElems, budget.VectorElems)
		fmt.Printf("  bounded total %14d bytes vs %d bytes full triplication\n",
			boundedBytes(budget), f32Bytes*(tripledSlabs*budget.MasterElems+tripledSlabs*budget.VectorElems))
		fmt.Printf("  memory limit  %14d bytes (the bounded total)\n", setMemoryLimit(budget))
	}
	printPeakRSS("after artifact load")

	worker, err := device.New(device.DefaultOrdinal())
	if err != nil {
		return err
	}
	defer worker.Close()

	train := trained.TrainHostMasterStreamed
	if *lane == "layer-streamed" {
		train = trained.TrainHostMasterLayerStreamed
	}
	trainStart := time.Now()
	previous := trainStart
	var state optimizer.State
	trajectory, err := train(worker, plan.Updates(), config, hybridtrain.TrainingOptions{Checkpoint: func(final optimizer.State) error {
		state = final
		return nil
	}, Observe: func(step int, loss float64) error {
		// The run stops after the update its context ended during.
		if err := ctx.Err(); err != nil {
			return err
		}
		now := time.Now()
		wall := now.Sub(previous)
		previous = now
		session.observer.SampleStep()
		fmt.Printf("step %d/%d  loss=%.6f  wall=%s\n", step+1, plan.Updates(), loss, wall.Round(time.Millisecond))
		if !checked.Finite64(loss) {
			return fmt.Errorf("step %d loss is not finite: %g", step+1, loss)
		}
		if step == tensor.FirstOffset {
			projected := time.Duration(plan.Updates()) * wall
			fmt.Printf("projection: %d steps x %s = %s (guard %s)\n",
				plan.Updates(), wall.Round(time.Millisecond), projected.Round(time.Second), plan.MaxProjectedWall())
			if err := plan.AdmitStepWall(wall); err != nil {
				return err
			}
		}
		return nil
	}})
	trainWall := time.Since(trainStart)
	session.observer.Phase(runrecord.PhaseForwardBackward, trainWall)
	runErr := err
	if runErr == nil {
		for index, loss := range trajectory {
			if !checked.Finite64(loss) {
				runErr = fmt.Errorf("trajectory[%d] is not finite: %g", index, loss)
				break
			}
			if index > tensor.FirstOffset && loss >= trajectory[index-tensor.SingletonExtent] {
				runErr = fmt.Errorf("loss did not decrease at step %d: %v", index+tensor.SingletonExtent, trajectory)
				break
			}
		}
	}
	var checkpoint trainingprogram.Checkpoint
	if runErr == nil {
		runErr = ctx.Err()
	}
	if runErr == nil {
		// The fixture is the one record every update trains on, so the run
		// consumed as many records as it took updates. The checkpoint
		// publishes before the serving round trip requantizes a trained gate.
		var stream trainingdata.StreamState
		stream, runErr = trainingworkflow.TextStream(fixture, uint64(state.Step))
		if runErr == nil {
			checkpoint, runErr = session.publish(ctx, *out, trained.Program(), state, stream, func(stage string) error {
				return trained.SaveWeights(filepath.Join(stage, trainingprogram.CheckpointWeights))
			})
		}
	}
	if runErr == nil && *roundTrip {
		runErr = servingRoundTrip(*modelPath, trained)
	}
	printPeakRSS("after training")
	if err := session.finish(ctx, plan, runErr); err != nil {
		return err
	}
	fmt.Printf("trajectory: %v\n", trajectory)
	// A proof kept no file at -out, as its publication said.
	if !*proof {
		fmt.Printf("checkpoint: %s at %s\n", checkpoint.ID(), *out)
	}
	fmt.Printf("PASS: finite loss decreased over %d full-stack steps in %s\n", len(trajectory), trainWall.Round(time.Millisecond))
	return nil
}

// printPeakRSS reports the process RSS high-water mark; measurement failure is
// reported, never fatal — the run's own evidence stays primary.
func printPeakRSS(stage string) {
	peak, err := processmeasure.SelfPeakWorkingSet()
	if err != nil {
		fmt.Printf("process peak working set (%s): unavailable: %v\n", stage, err)
		return
	}
	fmt.Printf("process peak working set (%s): %d bytes\n", stage, peak)
}

// servingRoundTrip mirrors the organ cell's serving bar at full-stack scope:
// layer 0's trained mlp-gate masters requantize back to their DECLARED serving
// dtype (read from the artifact, never assumed) and the run's own objective is
// re-evaluated through the round trip, so the reported movement belongs to the
// serving-storage tensor rather than a float shadow.
func servingRoundTrip(modelPath string, trained *hybridtrain.Model) error {
	file, err := gguf.Open(modelPath)
	if err != nil {
		return err
	}
	defer file.Close()
	spec, err := model.ReadSpec(file)
	if err != nil {
		return err
	}
	weights, err := model.ReadWeights(file, spec)
	if err != nil {
		return err
	}
	if len(weights.Layers) == 0 || weights.Layers[0].FeedForwardGate == nil || len(trained.Weights) == 0 {
		return fmt.Errorf("serving round trip: layer 0 mlp gate is absent")
	}
	info := weights.Layers[0].FeedForwardGate
	gate := trained.Weights[0].MLP.Gate
	lossTrained := trained.EvaluateLoss()
	packed, err := quant.Quantize(info.Type, gate)
	if err != nil {
		return fmt.Errorf("serving round trip: requantize %q to %s: %w", info.Name, info.Type, err)
	}
	restored, err := quant.Dequantize(info.Type, packed, uint64(len(gate)))
	if err != nil {
		return fmt.Errorf("serving round trip: decode %q: %w", info.Name, err)
	}
	copy(gate, restored)
	lossRoundTrip := trained.EvaluateLoss()
	fmt.Printf("serving round trip (%s -> %s -> f32): trained-masters loss %.6f -> requantized %.6f (delta %+.6g)\n",
		info.Name, info.Type, lossTrained, lossRoundTrip, lossRoundTrip-lossTrained)
	if !checked.Finite64(lossRoundTrip) {
		return fmt.Errorf("serving round trip: loss is not finite: %g", lossRoundTrip)
	}
	return nil
}
