package server

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/devicestats"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// The plan row's fit rule, after Unsloth Studio's (required times 1.15 plus
// 4 GB), read as free device bytes and GiB and not checked against that source.
const (
	fitMarginPercent = 115
	fitPercent       = 100
	fitReserveBytes  = 4 << 30
)

// errResidentFit refuses a device run that does not fit beside the served model, nor without it where the served
// model can be parked, or that cannot be weighed against the card (admitDeviceRun).
var errResidentFit = errors.New("workflow workspace: the device run does not fit beside the served model")

// residentFit is the fit rule over a run's measured peak: what the run needs
// free, whether the device has it free beside the served model, and whether
// it would with the model's bytes released. A need past counting fits neither.
func residentFit(required uint64, memory devicestats.DeviceMemory) (need uint64, beside, alone bool) {
	scaled, counted := checked.Mul64(required, fitMarginPercent)
	// A hundredth of any count and the reserve sum without overflow.
	need = scaled/fitPercent + fitReserveBytes
	if !counted {
		return math.MaxUint64, false, false
	}
	beside, alone = memory.Fits(need)
	return need, beside, alone
}

// measuredTrainingPeak is the largest device peak a training session that
// succeeded recorded under the recipe, zero when none used the device. It reads
// the recipe's own dependents, so its cost follows them, not every served turn.
func measuredTrainingPeak(ctx context.Context, store *overgodb.Store, recipeID artifact.ID) (uint64, error) {
	// A failed read leaves no children, and its error is returned below.
	children, err := store.Children(ctx, recipeID)
	var peak uint64
	for _, edge := range children {
		child, _, err := store.Artifact(ctx, edge.Child)
		if err != nil {
			return 0, err
		}
		// A child the store does not hold has no schema, and is passed by too.
		if child.Schema != runrecord.ServingObservationSchema {
			continue
		}
		observation, err := runrecord.RequireServingObservation(ctx, store, edge.Child)
		if err != nil {
			return 0, err
		}
		if observation.Task == recipe.TaskTraining && observation.Outcome == runrecord.OutcomeSucceeded {
			peak = max(peak, observation.Resources.PeakDeviceBytes)
		}
	}
	return peak, err
}

// deviceTrainingRun says a workflow is a training run on the device, the one kind whose measured peak is weighed
// against the served model's device (admitDeviceRun).
func deviceTrainingRun(kind WorkflowKind, capability WorkflowCapability) bool {
	return kind == WorkflowTraining && !capability.Host && capability.Refusal == ""
}

// admitDeviceRun weighs a device training run's measured peak against the served model's device. A run that fits
// beside the served model runs beside it; one that fits only with the served model's memory released runs with the
// model parked, as the answer says, where the resident the session director serves can be parked (Parks); any other
// is refused with the numbers, and the model stays loaded. A run no session measured on the device is admitted: its
// first run measures it, and so is any run beside a served model that never held the card (its weights stay on the
// host, devicestats.ErrNoDeviceWorker): there is nothing on the card to weigh it beside. Where the card cannot be read through a served model that
// holds it (off the card, parked for another run or lost by a restore that failed, or its reading failed) no run,
// measured or not, can be weighed, and each is refused with why.
func (h *Handler) admitDeviceRun(ctx context.Context, recipeID artifact.ID) (park bool, err error) {
	return h.admitPeak(ctx, func() (uint64, error) {
		store, err := h.browseStore(ctx)
		if err != nil {
			return 0, err
		}
		return measuredTrainingPeak(ctx, store, recipeID)
	})
}

func (h *Handler) admitPeak(ctx context.Context, peak func() (uint64, error)) (park bool, err error) {
	if h.host.deviceMemory == nil {
		return false, nil
	}
	memory, err := h.host.deviceMemory(ctx)
	if errors.Is(err, devicestats.ErrNoDeviceWorker) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("%w: it cannot be weighed: %w", errResidentFit, err)
	}
	required, err := peak()
	if err != nil || required == 0 {
		return false, err
	}
	need, beside, alone := residentFit(required, memory)
	if beside {
		return false, nil
	}
	if alone && h.sessions.Parks() {
		return true, nil
	}
	verdict := "would not fit either"
	if alone {
		verdict = "would fit, but the served model cannot be parked"
	}
	return false, fmt.Errorf("%w: its measured peak of %d bytes needs %d free (the peak times %d/%d plus %d) and %d are free; with the served model released it %s",
		errResidentFit, required, need, fitMarginPercent, fitPercent, fitReserveBytes, memory.FreeBytes, verdict)
}

// TestAlternatingMediaResidency qualifies one direction on one environment.
// The image graph is compiled for this extent and batch. Its process peak
// was 623060480 bytes, and the driver's free count fell by 1114963968 bytes
// including context overhead. Apply the existing reserve to the larger one.
// A different card, workload, idle recipe or unavailable reading falls
// back to releasing all idle sessions.
func (h *Handler) mediaLoadFit(ctx context.Context, capability WorkflowCapability) (context.Context, error) {
	const (
		environment     = "evidence:sha256:173b804aea3b1c013bec5e94e50438ac3edf2a44022f25bfafa10d99f136891d"
		simpleDiffusion = "recipe:sha256:4f0b3b9dbad24278519b1a046195978ab0960c52c0b4b40a2d52e0bcec873e9d"
		drama           = "recipe:sha256:0fbfdd4e2d5443a7ed955c16afb708b8551e196bed89a115e07c96358acabdd7"
		cardBytes       = 50_917_867_520
		imageBytes      = 1_114_963_968
	)
	if h.host.deviceMemory == nil || capability.Task != recipe.TaskImageGen || capability.Recipe.String() != simpleDiffusion {
		return ctx, nil
	}
	env, err := h.environment.Ran()
	if err != nil {
		return nil, fmt.Errorf("media load environment: %w", err)
	}
	if env.ID.String() != environment {
		return ctx, nil
	}
	speech, err := artifact.ParseID(drama)
	if err != nil {
		return nil, fmt.Errorf("idle speech recipe: %w", err)
	}
	need, _, _ := residentFit(imageBytes, devicestats.DeviceMemory{TotalBytes: cardBytes})
	return capabilityruntime.WithLoadFit(ctx, capabilityruntime.LoadFit{
		Device: "cuda:0", Recipe: capability.Recipe, Policy: "f32:256x256", Beside: speech,
		Need: need, Total: cardBytes, Read: h.host.deviceMemory,
	}), nil
}

// runDeviceRun runs a workflow, and a device training run where it fits as admitDeviceRun weighs it again as it
// starts, since what its submission was weighed against may have moved as the runs before it ran: beside the served
// model, or with the served model parked for it (ParkResident) and restored after it, however it ends. One that fits
// neither way fails with the numbers. With the model parked nothing in this process holds the card to read it
// through, so the run's own allocations are what check that the release left it room.
func (h *Handler) runDeviceRun(
	ctx context.Context, kind WorkflowKind, capability WorkflowCapability,
	run func(context.Context) (operation.Completion, error),
) (operation.Completion, error) {
	if kind == workflowGeneration {
		qualified, err := h.mediaLoadFit(ctx, capability)
		if err != nil {
			return operation.Completion{}, err
		}
		return run(qualified)
	}
	if !deviceTrainingRun(kind, capability) {
		return run(ctx)
	}
	park, err := h.admitDeviceRun(ctx, capability.Recipe)
	if err != nil {
		return operation.Completion{}, err
	}
	if !park {
		return run(ctx)
	}
	var completion operation.Completion
	err = h.sessions.ParkResident(ctx, string(capability.Task)+" run",
		func(ctx context.Context) error {
			h.events.sessionsMoved()
			var runErr error
			completion, runErr = run(ctx)
			return runErr
		})
	h.events.sessionsMoved()
	return completion, err
}

// Both finishers take the same slot even when text serving has several.
// This bounds the wait and respects model parking and server shutdown.
// Host-only Lanczos never uses a device callback.
func (h *Handler) runStudioFinish(ctx context.Context, required uint64, reuse bool, render func() error) (err error) {
	lease, err := h.sessions.Lease(ctx, 0)
	if err != nil {
		return err
	}
	defer func() {
		if lease != nil {
			err = errors.Join(err, lease.Release())
		}
	}()
	peak := func() (uint64, error) { return required, nil }
	// A matching image can borrow the previous graph. When there is
	// pressure, reclaim idle allocations and weigh the cold load again.
	var park bool
	if reuse {
		park, err = h.admitPeak(ctx, peak)
	}
	if !reuse || err != nil || park {
		released, releaseErr := capabilityruntime.ReleaseIdleSessions(ctx)
		if releaseErr != nil {
			return errors.Join(err, releaseErr)
		}
		if !reuse || released > 0 {
			park, err = h.admitPeak(ctx, peak)
		}
	}
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !park {
		return render()
	}
	// Parking waits for every borrower, including our own slot.
	err = lease.Release()
	lease = nil
	if err != nil {
		return err
	}
	defer h.events.sessionsMoved()
	return h.sessions.ParkResident(ctx, "Studio finish", func(ctx context.Context) error {
		h.events.sessionsMoved()
		if err := ctx.Err(); err != nil {
			return err
		}
		renderErr := render()
		// Restore the served model only after returning the borrowed memory.
		_, releaseErr := capabilityruntime.ReleaseIdleSessions(ctx)
		return errors.Join(renderErr, releaseErr)
	})
}
