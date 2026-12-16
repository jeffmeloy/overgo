// Package workflowclock times any picture or clip workflow against its ComfyUI recordings on a quiet machine, reads
// each section's parts from internal/processmeasure's ledger, and appends one JSONL record bound to the commit that ran.
package workflowclock

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/envsetting"
	"overgo/internal/gitauthority"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
)

// LaunchProfileEnv enables kernel timing in measured sections only.
const LaunchProfileEnv = "OVERGO_LAUNCH_PROFILE"

// RecordEnv names the environment variable holding the repository-relative JSONL path a workflow timing appends to.
const RecordEnv = quietmachine.WorkflowRecord

// AllocationEnv names the setting that has a workflow's sections read the host memory their sampling allocated
// (SectionResult.AllocatedBytes), set to 1: a sitting of its own, apart from the one timed, so no timed figure is read
// beside the allocation profile's own reads.
const AllocationEnv = "OVERGO_ALLOCATION_PROFILE"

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
	Seed   int64  `json:"seed,omitzero"`
	Preset string `json:"preset,omitzero"`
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
	// Machine is the machine the timing ran on, which Append stamps.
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

// Source captures the git commit and dirty paths of the checkout when a timing started.
type Source struct {
	Commit  string
	Changed []string
}

// Committed reports whether every dirty path lies under docs/, meaning the timing ran its commit's code alone.
func (s Source) Committed() bool {
	return !slices.ContainsFunc(s.Changed, func(path string) bool { return !strings.HasPrefix(path, "docs/") })
}

// ReadSource reads the commit and dirty paths of repository, excluding record (which must be a local path inside
// repository). Refusing invalid record paths here prevents running a full workflow before failing to append.
func ReadSource(ctx context.Context, repository, record string) (Source, error) {
	if !filepath.IsLocal(filepath.FromSlash(record)) {
		return Source{}, fmt.Errorf("the workflow record %s is not a path relative to the repository and inside it (as docs/verification/moss-workflow-time.jsonl is)", record)
	}
	commit, err := gitauthority.Query(ctx, repository, "rev-parse", "HEAD")
	if err != nil {
		return Source{}, err
	}
	status, err := gitauthority.Query(ctx, repository, "status", "--porcelain", "--untracked-files=all")
	if err != nil {
		return Source{}, err
	}
	source := Source{Commit: strings.TrimSpace(string(commit)), Changed: []string{}}
	for line := range strings.Lines(string(status)) {
		if changed := strings.TrimSpace(line[min(3, len(line)):]); changed != "" && changed != filepath.ToSlash(record) {
			source.Changed = append(source.Changed, changed)
		}
	}
	return source, nil
}

// Append appends timing as one JSON line under source unless HEAD moved or a committed run ended with uncommitted inputs.
func Append(ctx context.Context, repository, path string, source Source, timing Timing) error {
	now, err := ReadSource(ctx, repository, path)
	if err != nil {
		return err
	}
	if now.Commit != source.Commit {
		return fmt.Errorf("the checkout moved from %s to %s while the workflow ran; its timing is of %s's code, and none is appended",
			source.Commit, now.Commit, source.Commit)
	}
	if source.Committed() && !now.Committed() {
		return fmt.Errorf("workflowclock: uncommitted inputs at the end of a committed run at %s: %v", source.Commit, now.Changed)
	}
	timing.Commit, timing.Changed, timing.Committed = source.Commit, source.Changed, source.Committed()
	host, err := os.Hostname()
	if err != nil {
		return fmt.Errorf("workflowclock: naming this machine: %w", err)
	}
	timing.Machine = Machine{Host: host, OS: runtime.GOOS, Arch: runtime.GOARCH}
	line, err := json.Marshal(timing)
	if err != nil {
		return err
	}
	target := filepath.Join(repository, filepath.FromSlash(path))
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return err
	}
	record, err := os.OpenFile(target, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = record.Write(append(line, '\n'))
	return errors.Join(err, record.Close())
}

// TimedQuietly runs timing under an exclusive machine hold and takes the card inside it.
func TimedQuietly(ctx context.Context, machine string, output io.Writer, hold func(work func() error) error, timing func() error) (waited time.Duration, err error) {
	release, waited, err := quietmachine.Exclusive(ctx, machine, func() {
		fmt.Fprintln(output, "the workflow's timing waits for the commit or the workload running on this machine to finish")
	})
	if err != nil {
		return 0, fmt.Errorf("the quiet machine: %w", err)
	}
	defer func() { err = errors.Join(err, release()) }()
	if hold == nil {
		return waited, timing()
	}
	return waited, hold(timing)
}

// SectionResult holds the model-specific metrics reported by one timed section.
type SectionResult struct {
	Sampling    time.Duration
	Passes      int
	PlacedBytes uint64
	ComfyWall   time.Duration
	// Seed and Preset are the clip's seed and speed preset, PeakDeviceBytes the most device memory held while it ran,
	// where the section reads them (SectionTime).
	Seed            int64
	Preset          string
	PeakDeviceBytes uint64
	// Steps are the sampling's steps; KernelLaunches and GraphLaunches the kernels and graphs it launched, as its
	// device's execution counters read them; AllocatedBytes and AllocatedObjects the host memory it allocated, read
	// only in a sitting of its own (AllocationEnv).
	Steps                            int
	KernelLaunches, GraphLaunches    uint64
	AllocatedBytes, AllocatedObjects uint64
}

// SectionSpec defines one named section of a picture or clip workflow to time under a processmeasure.Stages ledger.
type SectionSpec struct {
	Name string
	Run  func(ctx context.Context) (SectionResult, error)
}

// runSections executes sections in order under processmeasure.WithStages, reading each section's wall, CPU, read bytes,
// and inner ledger parts beside ComfyUI's recorded wall.
func runSections(ctx context.Context, beside func() []string, recorded string, sections []SectionSpec) (RunTime, error) {
	run := RunTime{Recorded: recorded}
	var overgo, comfy time.Duration
	profile := envsetting.Neutral(LaunchProfileEnv, "collect kernel timing only for a separate workflow profile") == "1"
	if profile && os.Getenv(AllocationEnv) == "1" {
		return RunTime{}, errors.New("workflowclock: profile launches and allocations in separate runs")
	}
	for _, spec := range sections {
		if err := quietmachine.CheckTiming(ctx, beside); err != nil {
			return RunTime{}, fmt.Errorf("workflowclock: before %s: %w", spec.Name, err)
		}
		beforeUse, measured, err := processmeasure.ReadUse()
		if err != nil {
			return RunTime{}, fmt.Errorf("workflowclock: read process use for %s: %w", spec.Name, err)
		}
		if !measured {
			return RunTime{}, fmt.Errorf("workflowclock: missing initial process use for %s", spec.Name)
		}
		staged, stages := processmeasure.WithStages(ctx)
		var launches launchSums
		if profile {
			stages.Launches = launches.take
		}
		clock := processmeasure.NewStopwatch()
		res, runErr := spec.Run(staged)
		wallNS, elapsedErr := clock.Elapsed()
		afterUse, measured, useErr := processmeasure.ReadUse()
		if err := errors.Join(runErr, elapsedErr, useErr, quietmachine.CheckTiming(ctx, beside)); err != nil {
			return RunTime{}, fmt.Errorf("workflowclock: section %s: %w", spec.Name, err)
		}
		if !measured {
			return RunTime{}, fmt.Errorf("workflowclock: missing end process use for %s", spec.Name)
		}
		wall := time.Duration(wallNS)
		ledgerParts, err := stages.Parts()
		if err != nil {
			return RunTime{}, err
		}
		parts := make([]Part, 0, len(ledgerParts))
		for _, part := range ledgerParts {
			if part.Use == nil {
				return RunTime{}, fmt.Errorf("workflowclock: part %s of %s read no processor time or bytes", part.Name, spec.Name)
			}
			parts = append(parts, Part{
				Part:         part.Name,
				Milliseconds: part.Wall.Milliseconds(),
				CPUMs:        part.Use.CPU.Milliseconds(),
				ReadBytes:    part.Use.ReadBytes,
			})
		}
		overgo += wall
		comfy += res.ComfyWall
		run.Sections = append(run.Sections, SectionTime{
			Section:      spec.Name,
			Milliseconds: wall.Milliseconds(),
			SamplingMs:   res.Sampling.Milliseconds(),
			Passes:       res.Passes,
			PlacedBytes:  res.PlacedBytes,
			ComfyMs:      res.ComfyWall.Milliseconds(),
			CPUMs:        (afterUse.CPU - beforeUse.CPU).Milliseconds(),
			ReadBytes:    afterUse.ReadBytes - beforeUse.ReadBytes,
			Parts:        parts,
			Seed:         res.Seed, Preset: res.Preset, PeakDeviceBytes: res.PeakDeviceBytes,
			Steps: res.Steps, KernelLaunches: res.KernelLaunches, GraphLaunches: res.GraphLaunches,
			AllocatedBytes: res.AllocatedBytes, AllocatedObjects: res.AllocatedObjects,
			Launches: launches.sorted(),
		})
	}
	run.Milliseconds, run.ComfyMs = overgo.Milliseconds(), comfy.Milliseconds()
	return run, nil
}

// MeasureAndAppend validates recordPath before running, times recordedRuns under the machine and card turns, and appends
// the resulting Timing record when recordPath is non-empty.
func MeasureAndAppend(ctx context.Context, repository, recordPath, machine string, output io.Writer, hold func(work func() error) error, recordedRuns []string, sectionsFor func(recorded string) ([]SectionSpec, error)) (Timing, time.Duration, error) {
	var beside func() []string
	if recordPath != "" && machine == quietmachine.Name {
		beside = quietmachine.WorkBeside
	}
	return measureAndAppend(ctx, repository, recordPath, machine, output, hold, recordedRuns, sectionsFor, beside)
}

func measureAndAppend(ctx context.Context, repository, recordPath, machine string, output io.Writer, hold func(work func() error) error, recordedRuns []string, sectionsFor func(recorded string) ([]SectionSpec, error), beside func() []string) (Timing, time.Duration, error) {
	var source Source
	if recordPath != "" {
		var err error
		if source, err = ReadSource(ctx, repository, recordPath); err != nil {
			return Timing{}, 0, err
		}
	}
	timing := Timing{At: time.Now().UTC().Format(time.RFC3339)}
	work := func() error {
		for _, recorded := range recordedRuns {
			specs, err := sectionsFor(recorded)
			if err != nil {
				return err
			}
			run, err := runSections(ctx, beside, recorded, specs)
			if err != nil {
				return err
			}
			timing.Runs = append(timing.Runs, run)
		}
		return nil
	}
	var waited time.Duration
	if recordPath != "" {
		var err error
		waited, err = TimedQuietly(ctx, machine, output, hold, work)
		if err != nil {
			return Timing{}, waited, err
		}
		if err := Append(ctx, repository, recordPath, source, timing); err != nil {
			return Timing{}, waited, err
		}
		timing.Commit, timing.Changed, timing.Committed = source.Commit, source.Changed, source.Committed()
	} else if err := work(); err != nil {
		return Timing{}, 0, err
	}
	return timing, waited, nil
}

// launchSums sums the launches a profiled device hands over (processmeasure.LaunchRecorder) by their identity: the
// launches of one kernel in one phase of one operation, of one attention shape, are one Launch.
type launchSums struct {
	sync.Mutex
	byKey map[launchKey]processmeasure.Launch
}

// launchKey is a Launch's identity.
type launchKey struct {
	part, phase, kernel string
	attention           processmeasure.AttentionShape
	attends             bool
}

// take adds one timed launch to its sum.
func (sums *launchSums) take(launch processmeasure.Launch) {
	key := launchKey{part: launch.Part, phase: launch.Phase, kernel: launch.Kernel, attends: launch.Attention != nil}
	if launch.Attention != nil {
		key.attention = *launch.Attention
	}
	sums.Lock()
	defer sums.Unlock()
	if sums.byKey == nil {
		sums.byKey = map[launchKey]processmeasure.Launch{}
	}
	sum, held := sums.byKey[key]
	if !held {
		sum = processmeasure.Launch{Part: launch.Part, Phase: launch.Phase, Kernel: launch.Kernel}
		if launch.Attention != nil {
			shape := *launch.Attention
			sum.Attention = &shape
		}
	}
	sum.Launches += launch.Launches
	sum.Milliseconds += launch.Milliseconds
	sums.byKey[key] = sum
}

// sorted are the sums, most device time first, ties in the order of their identities.
func (sums *launchSums) sorted() []processmeasure.Launch {
	sums.Lock()
	defer sums.Unlock()
	keys := slices.SortedFunc(maps.Keys(sums.byKey), func(left, right launchKey) int {
		return cmp.Or(cmp.Compare(sums.byKey[right].Milliseconds, sums.byKey[left].Milliseconds),
			cmp.Compare(left.part, right.part), cmp.Compare(left.phase, right.phase), cmp.Compare(left.kernel, right.kernel),
			cmp.Compare(boolOrder(left.attends), boolOrder(right.attends)),
			cmp.Compare(left.attention.QueryTokens, right.attention.QueryTokens), cmp.Compare(left.attention.KeyTokens, right.attention.KeyTokens),
			cmp.Compare(left.attention.QueryHeads, right.attention.QueryHeads), cmp.Compare(left.attention.KeyValueHeads, right.attention.KeyValueHeads),
			cmp.Compare(left.attention.Width, right.attention.Width), cmp.Compare(left.attention.Sequences, right.attention.Sequences),
			cmp.Compare(boolOrder(left.attention.KeyBias), boolOrder(right.attention.KeyBias)),
			cmp.Compare(boolOrder(left.attention.Causal), boolOrder(right.attention.Causal)),
			cmp.Compare(boolOrder(left.attention.BlockMask), boolOrder(right.attention.BlockMask)))
	})
	sorted := make([]processmeasure.Launch, 0, len(keys))
	for _, key := range keys {
		sorted = append(sorted, sums.byKey[key])
	}
	return sorted
}

// boolOrder orders false before true.
func boolOrder(value bool) int {
	if value {
		return 1
	}
	return 0
}
