package server

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/inference"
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
// model can be parked, and fails one that does not fit beside the parked model as it starts.
var errResidentFit = errors.New("workflow workspace: the device run does not fit beside the served model")

// residentFit is the fit rule over a run's measured peak: what the run needs
// free, whether the device has it free beside the served model, and whether
// it would with the model's bytes released. A need past counting fits neither.
func residentFit(required uint64, memory inference.DeviceMemory) (need uint64, beside, alone bool) {
	scaled, counted := checked.Mul64(required, fitMarginPercent)
	// A hundredth of any count and the reserve sum without overflow.
	need = scaled/fitPercent + fitReserveBytes
	if !counted {
		need = math.MaxUint64
	}
	released := memory.FreeBytes
	for _, owner := range memory.Owners {
		released += owner.Bytes
	}
	return need, need <= memory.FreeBytes, need <= released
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

// residentParkAPI gives the served model's device memory back for a device run that fits only without it, and loads
// the model again after the run (runDeviceRun, through the session director's ParkResident).
type residentParkAPI interface {
	ReleaseDevice(context.Context) error
	RestoreDevice(context.Context) error
}

// residentPark is how a device run that fits only once the served model's memory is released runs: with the served
// model parked for it, and what is free read again before it starts.
type residentPark struct {
	parker         residentParkAPI
	owners         deviceMemoryOwnersAPI
	required, need uint64
}

// deviceTrainingRun says a workflow is a training run on the device, the one kind whose measured peak is weighed
// against the served model's device (admitDeviceRun).
func deviceTrainingRun(kind WorkflowKind, capability WorkflowCapability) bool {
	return kind == WorkflowTraining && !capability.Host && capability.Refusal == ""
}

// admitDeviceRun weighs a device training run's measured peak against the served model's device. A run that fits
// beside the served model runs beside it; one that fits only with the served model's memory released runs with the
// model parked, as the residentPark it answers says, where the model can be parked; any other is refused with the
// numbers, and the model stays loaded. A run no session measured on the device is admitted: its first run measures it.
func (h *Handler) admitDeviceRun(ctx context.Context, recipeID artifact.ID) (*residentPark, error) {
	owners, ok := h.generator.(deviceMemoryOwnersAPI)
	if !ok {
		return nil, nil
	}
	memory, err := owners.DeviceMemory(ctx)
	if err != nil {
		// As /health reads it: a model whose device memory cannot be read is
		// no device-resident model to weigh, and the device's own allocation
		// check still stands behind the run.
		return nil, nil
	}
	store, err := h.browseStore(ctx)
	if err != nil {
		return nil, err
	}
	required, err := measuredTrainingPeak(ctx, store, recipeID)
	if err != nil || required == 0 {
		return nil, err
	}
	need, beside, alone := residentFit(required, memory)
	if beside {
		return nil, nil
	}
	parker, parks := h.generator.(residentParkAPI)
	if alone && parks {
		return &residentPark{parker: parker, owners: owners, required: required, need: need}, nil
	}
	verdict := "would not fit either"
	if alone {
		verdict = "would fit, but the served model cannot be parked"
	}
	return nil, fmt.Errorf("%w: its measured peak of %d bytes needs %d free (the peak times %d/%d plus %d) and %d are free; with the served model released it %s",
		errResidentFit, required, need, fitMarginPercent, fitPercent, fitReserveBytes, memory.FreeBytes, verdict)
}

// runDeviceRun runs a workflow, and a device training run where it fits as admitDeviceRun weighs it again as it
// starts, since what its submission was weighed against may have moved as the runs before it ran: beside the served
// model, or with the served model parked for it (ParkResident), its memory read again before the run starts and the
// model restored after it, however it ends. One that fits neither way fails with the numbers.
func (h *Handler) runDeviceRun(
	ctx context.Context, kind WorkflowKind, capability WorkflowCapability,
	run func(context.Context) (operation.Completion, error),
) (operation.Completion, error) {
	if !deviceTrainingRun(kind, capability) {
		return run(ctx)
	}
	park, err := h.admitDeviceRun(ctx, capability.Recipe)
	if err != nil {
		return operation.Completion{}, err
	}
	if park == nil {
		return run(ctx)
	}
	var completion operation.Completion
	err = h.sessions.ParkResident(ctx, string(capability.Task)+" run", park.parker.ReleaseDevice, park.parker.RestoreDevice,
		func(ctx context.Context) error {
			h.events.sessionsMoved()
			if err := park.verify(ctx); err != nil {
				return err
			}
			var runErr error
			completion, runErr = run(ctx)
			return runErr
		})
	h.events.sessionsMoved()
	return completion, err
}

// verify reads what is free with the served model parked, before the run starts: a release that gave back less than its
// owners held, or memory another process took meanwhile, fails the run with the numbers rather than starting it.
func (park *residentPark) verify(ctx context.Context) error {
	memory, err := park.owners.DeviceMemory(ctx)
	if err != nil {
		return fmt.Errorf("workflow workspace: read the device's memory with the served model parked: %w", err)
	}
	if park.need > memory.FreeBytes {
		return fmt.Errorf("%w: its measured peak of %d bytes needs %d free (the peak times %d/%d plus %d) and with the served model parked %d are free",
			errResidentFit, park.required, park.need, fitMarginPercent, fitPercent, fitReserveBytes, memory.FreeBytes)
	}
	return nil
}
