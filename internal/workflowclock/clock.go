// Package workflowclock times any picture or clip workflow against its ComfyUI recordings on a quiet machine, reads
// each section's parts from internal/processmeasure's ledger, and appends one JSONL record bound to the commit that ran.
package workflowclock

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
)

// RecordEnv names the environment variable holding the repository-relative JSONL path a workflow timing appends to.
const RecordEnv = "OVERGO_WORKFLOW_RECORD"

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
	Commit    string    `json:"commit"`
	Changed   []string  `json:"changed"`
	Committed bool      `json:"committed"`
	At        string    `json:"at"`
	Runs      []RunTime `json:"runs"`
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

// Append appends timing as one JSON line to repository/path under source, refusing if HEAD moved while the workflow ran.
func Append(ctx context.Context, repository, path string, source Source, timing Timing) error {
	now, err := ReadSource(ctx, repository, path)
	if err != nil {
		return err
	}
	if now.Commit != source.Commit {
		return fmt.Errorf("the checkout moved from %s to %s while the workflow ran; its timing is of %s's code, and none is appended",
			source.Commit, now.Commit, source.Commit)
	}
	timing.Commit, timing.Changed, timing.Committed = source.Commit, source.Changed, source.Committed()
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

// TimedQuietly runs timing exclusively on the quiet machine named (unless a parent already holds quietmachine.HeldEnvironment),
// acquiring hold (card and test turns) inside the quiet hold so no wait is timed.
func TimedQuietly(ctx context.Context, machine string, output io.Writer, hold func(work func() error) error, timing func() error) (waited time.Duration, err error) {
	if os.Getenv(quietmachine.HeldEnvironment) != "" {
		return 0, timing()
	}
	release, waited, err := quietmachine.Await(ctx, machine, true, func() {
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
}

// SectionSpec defines one named section of a picture or clip workflow to time under a processmeasure.Stages ledger.
type SectionSpec struct {
	Name string
	Run  func(ctx context.Context) (SectionResult, error)
}

// RunSections executes sections in order under processmeasure.WithStages, reading each section's wall, CPU, read bytes,
// and inner ledger parts beside ComfyUI's recorded wall.
func RunSections(ctx context.Context, recorded string, sections []SectionSpec) (RunTime, error) {
	run := RunTime{Recorded: recorded}
	var overgo, comfy time.Duration
	for _, spec := range sections {
		beforeUse, measured, err := processmeasure.ReadUse()
		if err != nil || !measured {
			return RunTime{}, fmt.Errorf("workflowclock: read process use for %s: measured=%t err=%w", spec.Name, measured, err)
		}
		staged, stages := processmeasure.WithStages(ctx)
		clock := processmeasure.NewStopwatch()
		res, err := spec.Run(staged)
		if err != nil {
			return RunTime{}, fmt.Errorf("workflowclock: section %s: %w", spec.Name, err)
		}
		wallNS, err := clock.Elapsed()
		if err != nil {
			return RunTime{}, err
		}
		wall := time.Duration(wallNS)
		afterUse, measured, err := processmeasure.ReadUse()
		if err != nil || !measured {
			return RunTime{}, fmt.Errorf("workflowclock: read end process use for %s: measured=%t err=%w", spec.Name, measured, err)
		}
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
		})
	}
	run.Milliseconds, run.ComfyMs = overgo.Milliseconds(), comfy.Milliseconds()
	return run, nil
}

// MeasureAndAppend validates recordPath before running, times recordedRuns via TimedQuietly + RunSections, and appends
// the resulting Timing record when recordPath is non-empty.
func MeasureAndAppend(ctx context.Context, repository, recordPath, machine string, output io.Writer, hold func(work func() error) error, recordedRuns []string, sectionsFor func(recorded string) ([]SectionSpec, error)) (Timing, time.Duration, error) {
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
			run, err := RunSections(ctx, recorded, specs)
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
