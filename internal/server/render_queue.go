package server

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/bookstudio"
	"overgo/internal/checked"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// Show what admission sees without leasing a slot or waking a parked model.
// An unavailable reading must not make a host-only server look out of space.
func (h *Handler) renderResources(ctx context.Context, work bookstudio.RenderWork) bookstudio.RenderResources {
	room := bookstudio.RenderResources{Step: work.Name}
	var missing error
	if free, err := processcontrol.VolumeFree(h.config.OvergoDBPath); err != nil {
		missing = fmt.Errorf("storage: %w", err)
	} else {
		room.FreeStorage = &free
	}
	if h.host.deviceMemory != nil {
		if memory, err := h.host.deviceMemory(ctx); err != nil {
			missing = errors.Join(missing, fmt.Errorf("GPU memory: %w", err))
		} else if memory.TotalBytes != 0 {
			room.FreeDevice = &memory.FreeBytes
		}
	}
	room.Busy = h.renderBusy(room.FreeDevice != nil)
	if work.Recipe != "" {
		if err := h.priceRender(ctx, work, &room); err != nil {
			missing = errors.Join(missing, fmt.Errorf("render estimate: %w", err))
		}
	}
	if missing != nil {
		room.Unavailable = "Unavailable readings · " + missing.Error()
	}
	if room.FreeStorage != nil && (*room.FreeStorage == 0 || room.Output > *room.FreeStorage) {
		room.Warning = "Free storage before rendering."
	}
	if room.FreeDevice != nil && room.Peak > *room.FreeDevice {
		if room.Warning != "" {
			room.Warning += " "
		}
		room.Warning += "Free GPU memory before rendering."
	}
	return room
}

// Price one step from the latest comparable successful attempt in Activity.
// A measured load gives an estimate without loading too. A saved response
// without load or reuse evidence is neither a cold nor a warm timing.
func (h *Handler) priceRender(ctx context.Context, work bookstudio.RenderWork, room *bookstudio.RenderResources) error {
	environment, err := h.environment.Ran()
	if err != nil {
		return err
	}
	task := recipe.TaskImageGen
	if work.Frames > 0 {
		task = recipe.TaskVideoGen
	}
	read := h.repository.ReadAtHead()
	recent, _, err := boundPage(ctx, read, runrecord.ServingObservationMediaType, runrecord.ServingObservationSchema, h.config.MaxStoredResponses,
		runrecord.ParseServingObservation, runrecord.ServingObservation.AttemptAlias,
		func(_ overgodb.DocumentView, o runrecord.ServingObservation) runrecord.ServingObservation { return o })
	if err != nil {
		return err
	}
	var latest *runrecord.ServingObservation
	var withoutLoad uint64
	for i := range recent {
		o := &recent[i]
		p := o.Preset
		if o.Environment != environment.ID || o.Recipe.String() != work.Recipe || o.Task != task ||
			o.Outcome != runrecord.OutcomeSucceeded || len(o.Lost) != 0 || !p.Ran() ||
			p.Width != work.Width || p.Height != work.Height || p.Frames != work.Frames {
			continue
		}
		if latest == nil {
			latest = o
			room.Peak, room.Output = o.Resources.PeakDeviceBytes, o.Usage.OutputBytes
		} else if latest.Preset != p {
			continue
		}
		if o.SessionReused && room.WarmNS == 0 {
			room.WarmNS = o.MeasuredNS
		} else if !o.SessionReused && room.ColdNS == 0 {
			for _, phase := range o.Phases {
				if phase.Phase == runrecord.PhaseLoad && phase.DurationNS > 0 && phase.DurationNS < o.MeasuredNS {
					room.ColdNS = o.MeasuredNS
					withoutLoad = o.MeasuredNS - phase.DurationNS
				}
			}
		}
		if room.ColdNS > 0 && room.WarmNS > 0 {
			break
		}
	}
	if room.WarmNS == 0 && withoutLoad != 0 {
		room.WarmNS, room.WithoutLoad = withoutLoad, true
	}
	if latest == nil || room.Output != 0 || !latest.Run.Valid() {
		return nil
	}
	run, err := runrecord.RequireRun(ctx, read, latest.Run)
	if err != nil {
		return err
	}
	if run.Recipe != latest.Recipe || run.Outcome != runrecord.OutcomeSucceeded {
		return nil
	}
	var total uint64
	for _, id := range run.Outputs {
		output, found, err := read.Artifact(ctx, id)
		if err != nil {
			return err
		}
		if !found {
			return nil
		}
		var ok bool
		if total, ok = checked.Add64(total, output.Size); !ok {
			return errors.New("output size overflow")
		}
	}
	room.Output = total
	return nil
}
