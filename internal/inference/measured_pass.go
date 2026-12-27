package inference

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"time"

	"overgo/internal/controlvector"
	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/tokenizer"
)

// MeasuredPass is what one pass of a paired serving measurement read on the runner's card (MeasurePass).
type MeasuredPass struct {
	// FirstOutput is the wall time from the prompt read's start to its first output token, selected on the card.
	FirstOutput time.Duration
	// Decode is the wall time the forced tokens' decode steps took after it.
	Decode time.Duration
	// PeakDeviceBytes is the most device memory the card held from the pass's start.
	PeakDeviceBytes uint64
	// Executed is how the pass's graphs computed (executor.RecordPrecision), its path's arithmetic (fellBack).
	Executed executor.ExecutedPrecision
	// DecodeExecuted is how the forced tokens' decode steps alone computed, recorded inside Executed: two passes whose
	// decodes computed alike did the same decode work.
	DecodeExecuted executor.ExecutedPrecision
	// GraphLaunches and GraphInstantiations are the captured graphs the decode steps launched and the captures they
	// instantiated: a decode that reuses its graphs launches more than it instantiates.
	GraphLaunches, GraphInstantiations uint64
	// Decode work comes from the same snapshots as graph reuse, outside the timed interval.
	KernelLaunches, GraphUpdates, ComputeStreamSynchronizations uint64
	// Selected is the token the card selected after the prompt and after each forced token.
	Selected []tokenizer.TokenID
}

// MeasurePass reads prompt uncached on the runner's projection path and decodes forced after it a token a step, the
// pass a paired serving measurement takes of each arm (cmd/benchmark -measure-paired), as a request reads and decodes on
// the card (readDevicePromptLocked, forwardDeviceCachedModeLocked): each forced token decodes as a served greedy step
// does, in the card's own pick's place (forcePick). It runs on the load's path (RunOnProjections) from the load's
// resting state, with no prompt caches, kept decode sessions, captured graphs, arenas or staging, so its peak is its
// own and neither path inherits the other's memory or graphs; a load that realized another layout than its path, or a
// pass whose graphs computed otherwise than its path's arithmetic, is a fallback (ErrProjectionFallback).
func (r *Runner) MeasurePass(ctx context.Context, prompt, forced []tokenizer.TokenID) (MeasuredPass, error) {
	return r.MeasurePassWithControl(ctx, prompt, forced, nil)
}

// MeasurePassWithControl measures the same forced history under a request
// control. The next arm inherits neither the map nor its captured graphs.
func (r *Runner) MeasurePassWithControl(ctx context.Context, prompt, forced []tokenizer.TokenID, control *controlvector.Program) (MeasuredPass, error) {
	if len(prompt) == 0 {
		return MeasuredPass{}, errors.New("inference: a measured pass reads a prompt")
	}
	path, err := r.Projections()
	if err != nil {
		return MeasuredPass{}, err
	}
	var pass MeasuredPass
	run, err := r.RunOnProjections(ctx, path, func() (resultErr error) {
		held, err := r.lockOpen()
		if err != nil {
			return err
		}
		defer r.mu.Unlock()
		if control != nil {
			restore, err := held.bindRequestState(ctx, modelapi.GenerateOptions{Control: control})
			if err != nil {
				return err
			}
			defer restore(&resultErr)
		}
		if !r.persistentDeviceCache() || held.cuda == nil || held.worker == nil {
			return errors.New("inference: a measured pass reads its prompt into the card's cache")
		}
		if err := held.cuda.ReleaseStageMemory(); err != nil {
			return err
		}
		if _, err := held.worker.ResetPeakBytes(); err != nil {
			return err
		}
		plan, err := held.decodeStepPlan(true, 0)
		if err != nil {
			return err
		}
		pass, err = held.measurePassLocked(ctx, plan, prompt, forced)
		return err
	})
	if err != nil {
		return MeasuredPass{}, err
	}
	pass.Executed = run.Executed
	return pass, nil
}

// measurePassLocked times the pass's prompt read and its forced decode, and reads its decode's graphs and its peak.
func (r heldRunner) measurePassLocked(ctx context.Context, plan deviceOutputPlan, prompt, forced []tokenizer.TokenID) (pass MeasuredPass, err error) {
	started, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	past, _, err := r.readDevicePromptLocked(ctx, plan, prompt, 0, len(forced), nil, nil, false)
	if err != nil {
		return pass, err
	}
	defer func() { err = errors.Join(err, past.Release()) }()
	read, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	pass.FirstOutput, pass.Selected = read-started, append(pass.Selected, past.Selected)
	// The read lends the card memory it borrowed to the experts, as a request's does before its decode.
	if err := r.cuda.ReleasePromptMemory(ctx); err != nil {
		return pass, err
	}
	before, err := r.worker.ExecutionStats()
	if err != nil {
		return pass, err
	}
	decodeStarted, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	stopDecode := r.cuda.RecordPrecision()
	err = func() error {
		for _, token := range forced {
			if err := r.forcePick(ctx, past, token); err != nil {
				return err
			}
			next, err := r.forwardDeviceCachedModeLocked(ctx, deviceOutputGreedy, []tokenizer.TokenID{token}, past, nil)
			if err != nil {
				return err
			}
			previous := past
			past = next
			// The pass has let go of the cache it replaced, so a cancelled measurement must still free it.
			if err := previous.Release(); err != nil {
				return err
			}
			pass.Selected = append(pass.Selected, past.Selected)
		}
		return nil
	}()
	pass.DecodeExecuted = stopDecode()
	if err != nil {
		return pass, err
	}
	decoded, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	pass.Decode = decoded - decodeStarted
	after, err := r.worker.ExecutionStats()
	if err != nil {
		return pass, err
	}
	pass.GraphLaunches = after.GraphLaunches - before.GraphLaunches
	pass.GraphInstantiations = after.GraphInstantiations - before.GraphInstantiations
	pass.KernelLaunches = after.KernelLaunches - before.KernelLaunches
	pass.GraphUpdates = after.GraphUpdates - before.GraphUpdates
	pass.ComputeStreamSynchronizations = after.ComputeStreamSynchronizations - before.ComputeStreamSynchronizations
	memory, err := r.worker.MemoryStats()
	if err != nil {
		return pass, err
	}
	pass.PeakDeviceBytes = memory.PeakBytes
	return pass, nil
}

// forcePick puts token in the place of past's greedy pick, on the card where the next step gathers its row (greedy
// feedback) and in the cache, so the step that decodes it is a served greedy step whatever the arm picked. A served
// greedy decode feeds each step the card's own pick, so every step replays the graph its feedback was captured with;
// a token other than the pick takes no feedback (newGreedyFeedback) and no replay (cacheAppendPlan), and its step runs
// once, uncaptured: a forced continuation the model did not pick had decoded 2 of 7 steps as served at 4096 tokens and
// 3 at 8504 (the paired record of 7cad2def9). Every step takes the same write, so neither arm's agreement with the
// forced tokens changes its cost.
func (r heldRunner) forcePick(ctx context.Context, past *deviceKVCache, token tokenizer.TokenID) error {
	if past == nil || past.Selection.Pointer == 0 {
		return errors.New("inference: a forced token has no greedy pick to take the place of")
	}
	var pick [f32Bytes]byte
	binary.LittleEndian.PutUint32(pick[:], math.Float32bits(float32(token)))
	if err := r.cuda.WriteDeviceBytes(ctx, []executor.DeviceBytes{{Pointer: past.Selection.Pointer, Data: pick[:]}}); err != nil {
		return err
	}
	past.Selected = token
	return nil
}
