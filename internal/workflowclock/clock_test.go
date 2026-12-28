package workflowclock

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"

	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestWanClockRejectsAStaleService exercises the command across revisions.
// A service queued on a previous checkout must stop before taking any turn.
func TestWanClockRejectsAStaleService(t *testing.T) {
	root, _ := clockRepository(t)
	binary := filepath.Join(t.TempDir(), "loop.exe")
	build := processcontrol.Command{Path: "go", Args: []string{"build", "-o", binary, "./cmd/loop"}, Dir: testcheck.RepoRoot(t)}
	if out, err := processcontrol.CombinedOutput(t.Context(), build); err != nil {
		t.Fatalf("building loop: %v: %s", err, out)
	}
	out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: binary, Dir: root, Args: []string{"-run-tests", "-card", "-wan-clock", "wall", "-wan-commit", strings.Repeat("0", 40)}})
	if err == nil || !bytes.Contains(out, []byte("require a clean pinned checkout")) {
		t.Fatalf("expected source refusal before card admission, got %v: %s", err, out)
	}
}

func recordLaunch(ctx context.Context, part string, attention *processmeasure.AttentionShape, phase, kernel string, ms float64) {
	processmeasure.Recorder(ctx).Add(processmeasure.Launch{Part: part, Attention: attention, Phase: phase, Kernel: kernel, Launches: 1, Milliseconds: ms}, nil)
}

// TestTheWorkflowClockTimesAnyWorkflowsSections verifies that internal/workflowclock times a stand-in two-section
// workflow across two passes, reads each section's ledger parts (wall, CPU, read bytes), the seed, preset and peak
// device memory its section reads and the launches a profiled device timed while it ran, summed by kernel, phase and
// attention, most time first (none timed before it), and
// appends one valid committed JSONL record, naming the machine it ran on, to a repository-relative path.
func TestTheWorkflowClockTimesAnyWorkflowsSections(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	t.Setenv(LaunchProfileEnv, "1")
	t.Setenv(AllocationEnv, "")
	root, head := clockRepository(t)
	const record = "docs/verification/standin-workflow-time.jsonl"
	samplePath := filepath.Join(root, "sample.bin")
	attention := processmeasure.AttentionShape{QueryTokens: 64, KeyTokens: 64, QueryHeads: 2, KeyValueHeads: 2, Width: 8, Sequences: 1}
	cross := processmeasure.AttentionShape{QueryTokens: 64, KeyTokens: 16, QueryHeads: 2, KeyValueHeads: 2, Width: 8, Sequences: 1}
	add := processmeasure.Launch{Device: "gpu", Part: "add", Phase: processmeasure.LaunchPhaseKernel, Kernel: "add_kernel",
		Work: processmeasure.LaunchWork{Rows: 32, Bytes: 384, DType: "f32", Output: "f32"}, Launches: 1, Milliseconds: 1}
	// A launch timed before a section begins is none of its own.
	recordLaunch(t.Context(), "before", nil, processmeasure.LaunchPhaseKernel, "earlier_kernel", 1)
	var out bytes.Buffer
	timing, _, err := MeasureAndAppend(t.Context(), root, record, testcheck.MachineName("workflowclock"), &out, nil, []string{"pass-1", "pass-2"}, func(recorded string) ([]SectionSpec, error) {
		return []SectionSpec{
			{
				Name: "text-to-clip",
				Run: func(ctx context.Context) (SectionResult, error) {
					recordLaunch(ctx, "attention", &attention, processmeasure.LaunchPhaseKernel, "attention_kernel", 0.5)
					recordLaunch(ctx, "attention", &attention, processmeasure.LaunchPhaseKernel, "attention_kernel", 1.5)
					recordLaunch(ctx, "attention", &attention, processmeasure.LaunchPhasePreparation, "pack", 1)
					recordLaunch(ctx, "attention", &cross, processmeasure.LaunchPhaseKernel, "attention_kernel", 1)
					endLoad := processmeasure.Stage(ctx, "load")
					_ = testcheck.Must(os.ReadFile(samplePath))(t)
					endLoad()
					endSample := processmeasure.Stage(ctx, "sampling")
					endSample()
					return SectionResult{Sampling: 12 * time.Millisecond, Passes: 4, PlacedBytes: 4096, ComfyWall: 500 * time.Millisecond,
						Seed: 7, Preset: "stand-in", PeakDeviceBytes: 1 << 20}, nil
				},
			},
			{
				Name: "picture-to-clip",
				Run: func(ctx context.Context) (SectionResult, error) {
					inner, ledger := processmeasure.WithStages(ctx)
					ledger.Launches = processmeasure.Recorder(ctx)
					processmeasure.Recorder(inner).Add(add, func(_ processmeasure.LaunchWork, ms []float64) error {
						for i := range ms {
							ms[i] = 0.25
						}
						return nil
					})
					endDecode := processmeasure.Stage(ctx, "decode")
					_ = testcheck.Must(os.ReadFile(samplePath))(t)
					endDecode()
					return SectionResult{Sampling: 8 * time.Millisecond, Passes: 2, PlacedBytes: 2048, ComfyWall: 300 * time.Millisecond}, nil
				},
			},
		}, nil
	})
	testcheck.NoError(t, err)
	if timing.Commit != head || !timing.Committed || len(timing.Runs) != 2 {
		t.Fatalf("timing = %+v; want commit %s, committed=true, 2 runs", timing, head)
	}
	raw := strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(record))))(t)))
	var decoded Timing
	testcheck.NoError(t, json.Unmarshal([]byte(raw), &decoded))
	if decoded.Commit != head || !decoded.Committed || len(decoded.Runs) != 2 {
		t.Fatalf("appended record = %+v; want commit %s, committed=true, 2 runs", decoded, head)
	}
	if here := (Machine{Host: testcheck.Must(os.Hostname())(t), OS: runtime.GOOS, Arch: runtime.GOARCH}); decoded.Machine != here {
		t.Errorf("appended record names the machine %s; want %s, where it ran", decoded.Machine, here)
	}
	add.Floor = &processmeasure.LaunchFloor{Kind: "copy", ReadsMS: [5]float64{0.25, 0.25, 0.25, 0.25, 0.25}, Milliseconds: 0.25, ExcessMS: 0.75}
	const unsupported = "no matching copy or tensor-core product"
	wantLaunches := [][]processmeasure.Launch{
		{
			{FloorUnavailable: unsupported, Part: "attention", Attention: &attention, Phase: processmeasure.LaunchPhaseKernel, Kernel: "attention_kernel", Launches: 2, Milliseconds: 2},
			{FloorUnavailable: unsupported, Part: "attention", Attention: &cross, Phase: processmeasure.LaunchPhaseKernel, Kernel: "attention_kernel", Launches: 1, Milliseconds: 1},
			{FloorUnavailable: unsupported, Part: "attention", Attention: &attention, Phase: processmeasure.LaunchPhasePreparation, Kernel: "pack", Launches: 1, Milliseconds: 1},
		},
		{add},
	}
	for _, run := range decoded.Runs {
		if run.ComfyMs != 800 || len(run.Sections) != 2 || len(run.Sections[0].Parts) != 2 || len(run.Sections[1].Parts) != 1 {
			t.Errorf("run %s = %+v; want comfy_ms=800 and 2 sections with 2 and 1 parts", run.Recorded, run)
		}
		if run.Sections[0].Parts[0].ReadBytes == 0 {
			t.Errorf("run %s section 0 load part read 0 bytes; want > 0", run.Recorded)
		}
		if first := run.Sections[0]; first.Seed != 7 || first.Preset != "stand-in" || first.PeakDeviceBytes != 1<<20 || run.Sections[1].Seed != 0 {
			t.Errorf("run %s sections = %+v; want the first's seed 7, preset stand-in and peak 1 MiB, the second's none", run.Recorded, run.Sections)
		}
		for index, section := range run.Sections {
			if !reflect.DeepEqual(section.Launches, wantLaunches[index]) {
				t.Errorf("run %s section %s launched %+v; want %+v", run.Recorded, section.Section, section.Launches, wantLaunches[index])
			}
		}
	}
	source := testcheck.Must(ReadSource(t.Context(), root, record))(t)
	testcheck.WriteTextFile(t, root, "sample.bin", "changed during the run", 0o600)
	if err := Append(t.Context(), root, record, source, timing); err == nil {
		t.Fatal("accepted committed timing after a workflow input changed")
	}
	if after := strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(root, record)))(t))); after != raw {
		t.Error("appended a timing for changed inputs")
	}
}

// TestLaunchMeasurementsStayWithTheirSection interleaves two sections and
// checks that finishing the inner one leaves the outer recorder intact.
func TestLaunchMeasurementsStayWithTheirSection(t *testing.T) {
	t.Setenv(LaunchProfileEnv, "1")
	t.Setenv(AllocationEnv, "")
	emit := func(ctx context.Context, kernel string) {
		recordLaunch(ctx, "attention", nil, processmeasure.LaunchPhaseKernel, kernel, 1)
	}
	outer := testcheck.Must(runSections(t.Context(), nil, "outer", []SectionSpec{{
		Name: "outer", Run: func(ctx context.Context) (SectionResult, error) {
			emit(ctx, "outer")
			inner := testcheck.Must(runSections(t.Context(), nil, "inner", []SectionSpec{{
				Name: "inner", Run: func(nested context.Context) (SectionResult, error) {
					emit(ctx, "outer")
					emit(nested, "inner")
					return SectionResult{}, nil
				},
			}}))(t)
			if got := inner.Sections[0].Launches; len(got) != 1 || got[0].Kernel != "inner" || got[0].Launches != 1 {
				t.Errorf("inner section claimed unrelated launches: %+v", got)
			}
			emit(ctx, "outer")
			return SectionResult{}, nil
		},
	}}))(t)
	if got := outer.Sections[0].Launches; len(got) != 1 || got[0].Kernel != "outer" || got[0].Launches != 3 {
		t.Errorf("lost outer launches: %+v", got)
	}
}

// TestTheWorkflowClockSeparatesDiagnosticRuns rejects a mixed profile before
// loading a model and keeps an ordinary timing free of kernel instrumentation.
func TestTheWorkflowClockSeparatesDiagnosticRuns(t *testing.T) {
	t.Setenv(LaunchProfileEnv, "1")
	t.Setenv(AllocationEnv, "1")
	ran := false
	sections := []SectionSpec{{Name: "ordinary", Run: func(ctx context.Context) (SectionResult, error) {
		ran = true
		if processmeasure.Recorder(ctx) != nil {
			t.Error("ordinary timing installed launch profiling")
		}
		return SectionResult{}, nil
	}}}
	if _, err := runSections(t.Context(), nil, "mixed", sections); err == nil || ran {
		t.Fatalf("mixed profile: ran=%v, err=%v", ran, err)
	}
	t.Setenv(LaunchProfileEnv, "")
	t.Setenv(AllocationEnv, "")
	testcheck.Must(runSections(t.Context(), nil, "ordinary", sections))(t)
	if !ran {
		t.Fatal("ordinary timing did not run")
	}
}

func clockRepository(t *testing.T) (string, string) {
	t.Helper()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "sample.bin", strings.Repeat("x", 1<<18), 0o600)
	git := func(args ...string) string {
		t.Helper()
		cmd := exec.CommandContext(t.Context(), "git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath="}, args...)...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v %s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "initial")
	return root, git("rev-parse", "HEAD")
}

// TestATimedSectionBesideOtherWorkIsNotRecorded checks both edges inside a batch
// and requires a clean retry to be the only record.
func TestATimedSectionBesideOtherWorkIsNotRecorded(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, quietmachine.HeldExclusive)
	t.Setenv(LaunchProfileEnv, "")
	root, _ := clockRepository(t)
	const record = "clock.jsonl"
	for _, test := range []struct {
		name           string
		busy, wantRuns int
	}{{"before first", 1, 0}, {"after first", 2, 1}, {"before second", 3, 1}, {"after second", 4, 2}, {"canceled", -1, 1}, {"quiet", 0, 2}} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var reads, runs int
			beside := func() []string {
				reads++
				if reads == test.busy {
					return []string{"compile"}
				}
				return nil
			}
			run := func(context.Context) (SectionResult, error) {
				runs++
				if test.busy < 0 {
					cancel()
				}
				return SectionResult{}, nil
			}
			sections := func(string) ([]SectionSpec, error) {
				return []SectionSpec{{Name: "one", Run: run}, {Name: "two", Run: run}}, nil
			}
			var out bytes.Buffer
			got, _, err := measureAndAppend(ctx, root, record, testcheck.MachineName("clock"), &out, nil, []string{"pass"}, sections, beside)
			if runs != test.wantRuns {
				t.Fatalf("ran %d sections, want %d: %v", runs, test.wantRuns, err)
			}
			data, readErr := os.ReadFile(filepath.Join(root, record))
			if test.busy == 0 {
				testcheck.NoError(t, err)
				testcheck.NoError(t, readErr)
				if reads != 4 || bytes.Count(data, []byte("\n")) != 1 || len(got.Runs) != 1 {
					t.Fatalf("got %d readings and %d runs: %s", reads, len(got.Runs), data)
				}
				return
			}
			if err == nil || !os.IsNotExist(readErr) || len(got.Runs) != 0 {
				t.Fatalf("recorded rejected timing: %v, %v, %s", err, readErr, data)
			}
			if test.busy > 0 && !strings.Contains(err.Error(), "compile") {
				t.Fatal(err)
			}
			if test.busy < 0 && !errors.Is(err, context.Canceled) {
				t.Fatal(err)
			}
		})
	}
}
