// Package record holds workflow clock evidence shared by the benchmark
// writers and the commands that validate their timings.
package record

import (
	"errors"
	"os"

	"overgo/internal/envsetting"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
)

// LaunchProfileEnv enables kernel timing in measured sections only.
const LaunchProfileEnv = "OVERGO_LAUNCH_PROFILE"

// RecordEnv names the environment variable holding the repository-relative JSONL path a workflow timing appends to.
const RecordEnv = quietmachine.WorkflowRecord

// AllocationEnv names the setting that has a workflow's sections read the host memory their sampling allocated
// (SectionTime.AllocatedBytes), set to 1: a sitting of its own, apart from the one timed, so no timed figure is read
// beside the allocation profile's own reads.
const AllocationEnv = "OVERGO_ALLOCATION_PROFILE"

// ProfileLaunches attaches a separate diagnostic to the current request.
// Ordinary timings and allocation profiles never pay for the probe launches.
func ProfileLaunches(stages *processmeasure.Stages) (*processmeasure.LaunchSums, error) {
	if envsetting.Neutral(LaunchProfileEnv, "collect kernel timing only for a separate workflow profile") != "1" {
		return nil, nil
	}
	if os.Getenv(AllocationEnv) == "1" {
		return nil, errors.New("workflowclock: profile launches and allocations in separate runs")
	}
	sums := new(processmeasure.LaunchSums)
	stages.Launches = sums.Take
	return sums, nil
}

// Part is one named stage of a section's wall, processor time, and bytes read, read from processmeasure.Stages.
type Part struct {
	Part         string `json:"part"`
	Milliseconds int64  `json:"ms"`
	CPUMs        int64  `json:"cpu_ms"`
	ReadBytes    uint64 `json:"read_bytes"`
}

// SectionTime is one section's figures in a workflow run beside its ComfyUI recording.
type SectionTime struct {
	Section      string `json:"section"`
	Milliseconds int64  `json:"ms"`
	SamplingMs   int64  `json:"sampling_ms"`
	Passes       int    `json:"passes"`
	PlacedBytes  uint64 `json:"placed_bytes"`
	ComfyMs      int64  `json:"comfy_ms"`
	CPUMs        int64  `json:"cpu_ms,omitzero"`
	ReadBytes    uint64 `json:"read_bytes,omitzero"`
	Parts        []Part `json:"parts,omitempty"`
	// Seed and Preset are the clip's seed and the speed preset it ran ("" for the workflow's own precision), where its
	// section names them (SectionResult).
	Seed      int64  `json:"seed,omitzero"`
	Preset    string `json:"preset,omitzero"`
	OpsSHA256 string `json:"ops_sha256,omitzero"`
	// PeakDeviceBytes is the most device memory the process held while the section ran, where its section reads it.
	PeakDeviceBytes uint64 `json:"peak_device_bytes,omitzero"`
	// Steps, KernelLaunches, GraphLaunches, AllocatedBytes and AllocatedObjects are the section's sampling steps, the
	// kernels and graphs its sampling launched and the host memory it allocated, where its section reads them
	// (SectionResult).
	Steps            int    `json:"steps,omitzero"`
	KernelLaunches   uint64 `json:"kernel_launches,omitzero"`
	GraphLaunches    uint64 `json:"graph_launches,omitzero"`
	AllocatedBytes   uint64 `json:"allocated_bytes,omitzero"`
	AllocatedObjects uint64 `json:"allocated_objects,omitzero"`
	// Launches are the device time of each kernel the section launched, by the operation and phase it served, where
	// the section profiled its launches (LaunchProfileEnv).
	Launches []processmeasure.Launch `json:"launches,omitempty"`
}

// RunTime is one full pass over a workflow's sections beside one ComfyUI recording pass (e.g. pass-1 or pass-2).
type RunTime struct {
	Recorded     string        `json:"recorded"`
	Milliseconds int64         `json:"ms"`
	ComfyMs      int64         `json:"comfy_ms"`
	Sections     []SectionTime `json:"sections"`
}

// Timing is one JSONL record appended for a workflow timing.
type Timing struct {
	// Machine is the machine the timing ran on, which workflowclock.Append stamps.
	Machine   Machine   `json:"machine,omitzero"`
	Commit    string    `json:"commit"`
	Changed   []string  `json:"changed"`
	Committed bool      `json:"committed"`
	At        string    `json:"at"`
	Runs      []RunTime `json:"runs"`
}

// Machine is the machine a timing ran on, its host, operating system and architecture, named as a run's environment
// names it (runrecord.Machine), so a timing is compared with the references of its own machine.
type Machine struct {
	Host string `json:"host"`
	OS   string `json:"os"`
	Arch string `json:"arch"`
}
