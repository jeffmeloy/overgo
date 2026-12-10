package main

import (
	"errors"

	"overgo/internal/cuda/nvvfx"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/plan"
	"overgo/internal/recipe"
)

// upscaleReading is the cell that reads RTX Video Super Resolution's levels and repairs into the data root
// (latentvideo.ReadUpscaleLevelsCommand), the reading the level an upscale naming none runs at is read from
// (latentvideo.UpscaleReading). It is the machine's, of no model: measured when a change reaches the code it runs
// (upscaleReadingPackages, reachedCells) or when the data root's reading was not read on the runtime and machine there
// are now (upscaleReadingDue), and credited by its code, the machine and the runtime (cellCode, consumedFiles).
const upscaleReading = "upscale-reading"

// upscaleReadingPackages are the packages the reading runs: the finish whose levels it reads, the loader of the effect's
// runtime, the card's worker it runs on, and the decoding and FFmpeg's VMAF it scores by.
var upscaleReadingPackages = []string{
	"overgo/internal/latentvideo", "overgo/internal/cuda/nvvfx", "overgo/internal/cuda/device", "overgo/internal/media",
}

// upscaleReadingName names the cell where a model's name would: the effect it reads.
const upscaleReadingName = "RTX Video Super Resolution"

// upscaleReadingCells is the upscale reading's cell for the data root roots on this machine: none where the machine
// holds no NVIDIA Video Effects runtime (media.ErrNoEffectsRuntime), where no clip is finished and no default is read;
// else one, on the task whose clips it finishes, saying why it is due though no change reaches it (upscaleReadingDue).
// A runtime that is recorded and cannot be named is a cell due, whose command refuses it by name, as one model's broken
// measurement withholds no other's.
func upscaleReadingCells(roots dataroot.Roots) []ModelValidation {
	runtime, err := nvvfx.Identity(roots)
	if errors.Is(err, media.ErrNoEffectsRuntime) {
		return nil
	}
	cell := ModelValidation{ModelName: upscaleReadingName, Kind: recipe.TaskVideoGen, Validation: upscaleReading}
	if err != nil {
		cell.Due = "NVIDIA's Video Effects runtime cannot be named: " + err.Error()
		return []ModelValidation{cell}
	}
	cell.Due = upscaleReadingDue(roots, runtime, plan.MachineIdentity())
	return []ModelValidation{cell}
}

// upscaleReadingDue says why the data root roots' upscale reading is read again though no change reaches its code: it
// keeps none, keeps one it cannot read, or keeps one read on another runtime or machine than runtime and machine (one
// that names neither, as the 2026-11-09 means it was seeded with, among them); none where it stands.
func upscaleReadingDue(roots dataroot.Roots, runtime, machine string) string {
	reading, kept, err := latentvideo.ReadUpscaleReading(roots)
	switch {
	case err != nil:
		return err.Error()
	case !kept:
		return "the data root keeps no upscale reading"
	case reading.Runtime != runtime:
		return "the upscale reading was read on another Video Effects runtime"
	case reading.Machine != machine:
		return "the upscale reading was read on another machine"
	}
	return ""
}
