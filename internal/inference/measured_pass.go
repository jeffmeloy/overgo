package inference

import (
	"context"
	"errors"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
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
	// GraphLaunches and GraphInstantiations are the captured graphs the decode steps launched and the captures they
	// instantiated: a decode that reuses its graphs launches more than it instantiates.
	GraphLaunches, GraphInstantiations uint64
	// Selected is the token the card selected after the prompt and after each forced token.
	Selected []tokenizer.TokenID
}

// MeasurePass reads prompt uncached on the runner's projection path and decodes forced after it a token a step, the
// pass a paired serving measurement takes of each arm (cmd/benchmark -measure-paired), as a request reads and decodes on
// the card (readDevicePromptLocked, forwardDeviceCachedModeLocked). It starts from the load's resting state, with no
// prompt caches, kept decode sessions, captured graphs, arenas or staging, so its peak is its own and neither path
// inherits the other's memory or graphs. A pass whose graphs computed otherwise than its path's arithmetic (fellBack)
// is refused with what it ran.
func (r *Runner) MeasurePass(ctx context.Context, prompt, forced []tokenizer.TokenID) (MeasuredPass, error) {
	if len(prompt) == 0 {
		return MeasuredPass{}, errors.New("inference: a measured pass reads a prompt")
	}
	held, err := r.lockOpen()
	if err != nil {
		return MeasuredPass{}, err
	}
	defer r.mu.Unlock()
	if !r.persistentDeviceCache() || held.cuda == nil || held.worker == nil {
		return MeasuredPass{}, errors.New("inference: a measured pass reads its prompt into the card's cache")
	}
	if _, err := releasePromptCaches(ctx, held.detachPromptCaches()); err != nil {
		return MeasuredPass{}, err
	}
	if err := held.cuda.ReleaseStageMemory(ctx); err != nil {
		return MeasuredPass{}, err
	}
	if err := held.worker.Do(ctx, func(state *device.State) error {
		state.Driver.ResetPeakBytes()
		return nil
	}); err != nil {
		return MeasuredPass{}, err
	}
	plan, err := held.decodeStepPlan(true, 0)
	if err != nil {
		return MeasuredPass{}, err
	}
	stop := held.cuda.RecordPrecision()
	pass, err := held.measurePassLocked(ctx, plan, prompt, forced)
	pass.Executed = stop()
	if err != nil {
		return MeasuredPass{}, err
	}
	if err := held.card.projections.fellBack(pass.Executed.Keys, held.cellLayers != nil); err != nil {
		return MeasuredPass{}, err
	}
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
	defer func() { err = errors.Join(err, past.Release(context.WithoutCancel(ctx))) }()
	read, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	pass.FirstOutput, pass.Selected = read-started, append(pass.Selected, past.Selected)
	// The read lends the card memory it borrowed to the experts, as a request's does before its decode.
	if err := r.cuda.ReleasePromptMemory(ctx); err != nil {
		return pass, err
	}
	before, err := r.worker.ExecutionStats(ctx)
	if err != nil {
		return pass, err
	}
	decodeStarted, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	for _, token := range forced {
		next, err := r.forwardDeviceCachedModeLocked(ctx, deviceOutputGreedy, []tokenizer.TokenID{token}, past, nil)
		if err != nil {
			return pass, err
		}
		previous := past
		past = next
		if err := previous.Release(ctx); err != nil {
			return pass, err
		}
		pass.Selected = append(pass.Selected, past.Selected)
	}
	decoded, err := processmeasure.Counter()
	if err != nil {
		return pass, err
	}
	pass.Decode = decoded - decodeStarted
	after, err := r.worker.ExecutionStats(ctx)
	if err != nil {
		return pass, err
	}
	pass.GraphLaunches = after.GraphLaunches - before.GraphLaunches
	pass.GraphInstantiations = after.GraphInstantiations - before.GraphInstantiations
	memory, err := r.worker.MemoryStats(ctx)
	if err != nil {
		return pass, err
	}
	pass.PeakDeviceBytes = memory.PeakBytes
	return pass, nil
}
