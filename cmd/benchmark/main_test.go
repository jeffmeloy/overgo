package main

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestTimedBenchmarksWaitBeforeLoading checks every ordinary timing entry
// with admission cancelled before the first resource claim.
func TestTimedBenchmarksWaitBeforeLoading(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("benchmark"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for _, args := range [][]string{
		{"model.gguf", "hello"},
		{"-draft", "pack.gguf", "model.gguf", "hello"},
		{"-compare", "cache_prompt", "model.gguf", "hello"},
		{"strata"},
		{"family-mix", "model.gguf"},
	} {
		if err := runBenchmark(ctx, args); !errors.Is(err, context.Canceled) {
			t.Errorf("benchmark %v skipped machine admission: %v", args, err)
		}
	}
}

// TestRunRefusesHostedModel: a hosted model has no local decode to
// measure; the refusal names the evaluate path before any device opens.
func TestRunRefusesHostedModel(t *testing.T) {
	if err := run([]string{"remote://fake/vendor/model", "hello"}); err == nil || !strings.Contains(err.Error(), "hosted model") {
		t.Fatalf("hosted benchmark: %v", err)
	}
}

func TestParseOptionsBounds(t *testing.T) {
	want := struct {
		tokens, runs  int
		model, prompt string
	}{4, 3, "model.gguf", "hello"}
	options := testcheck.Must(parseOptions([]string{"-tokens", "4", "-runs", "3", "-warmup", "0", "model.gguf", "hello"}))(t)
	got := struct {
		tokens, runs  int
		model, prompt string
	}{options.Tokens, options.Runs, options.Model, options.Prompt}
	if got != want {
		t.Fatalf("options = %+v, want %+v", got, want)
	}
	for _, args := range [][]string{
		{"model.gguf"},
		{"-repo", "store", "model.gguf", "hello"},
		{"-tokens", "0", "model.gguf", "hello"},
		{"-runs", "0", "model.gguf", "hello"},
		{"-warmup", "-1", "model.gguf", "hello"},
		{"-preload", "-native-quant", "model.gguf", "hello"},
		{"-host-cache", "-preload", "model.gguf", "hello"},
		{"-host-cache", "-native-quant", "model.gguf", "hello"},
		{"-batch-sequences", "-1", "model.gguf", "hello"},
		{"-batch-sequences", "1", "-cache-prompt", "model.gguf", "hello"},
		{"-batch-sequences", "1", "-speculative", "model.gguf", "hello"},
		{"-temperature", "NaN", "model.gguf", "hello"},
		{"-temperature", "+Inf", "model.gguf", "hello"},
		{"-temperature", "1e100", "model.gguf", "hello"},
	} {
		if _, err := parseOptions(args); err == nil {
			t.Fatalf("arguments %v were accepted", args)
		}
	}
}

func TestSubtractExecutionStats(t *testing.T) {
	want := devicestats.ExecutionStats{
		KernelLaunches: 7, StreamSynchronizations: 2,
		HostToDeviceBytes: 256, DeviceToDeviceBytes: 32,
	}
	before := devicestats.ExecutionStats{
		KernelLaunches:         10,
		StreamSynchronizations: 4,
		HostToDeviceBytes:      100,
		DeviceToDeviceBytes:    12,
	}
	after := before
	after.KernelLaunches += want.KernelLaunches
	after.StreamSynchronizations += want.StreamSynchronizations
	after.HostToDeviceBytes += want.HostToDeviceBytes
	after.DeviceToDeviceBytes += want.DeviceToDeviceBytes
	for _, tc := range []struct {
		digests                []string
		prompt                 modelapi.PromptEvaluation
		promptRate, decodeRate float64
	}{
		{[]string{"one"}, modelapi.PromptEvaluation{Tokens: 8, Cached: 5, Duration: 125 * time.Millisecond}, 24, 4},
		{[]string{"one", "two"}, modelapi.PromptEvaluation{Tokens: 8, Duration: 250 * time.Millisecond}, 32, 2 / 0.75},
	} {
		run := runMetrics{PromptTokens: 8, OutputTokens: 4, HostLogitTokens: 4, OutputDigests: tc.digests}
		run = run.measured(tc.prompt, time.Second, 250*time.Millisecond, 750*time.Millisecond, before, after)
		got := benchmarkObservation(run)
		if got.KernelLaunches != want.KernelLaunches || got.StreamSynchronizations != want.StreamSynchronizations ||
			got.HostToDeviceBytes != want.HostToDeviceBytes || got.DeviceToDeviceBytes != want.DeviceToDeviceBytes ||
			run.KernelLaunchesPerToken != 1.75 || run.SynchronizationsPerToken != 0.5 ||
			got.PromptTokens != 8 || got.CachedPromptTokens != tc.prompt.Cached || got.PromptMilliseconds != float64(tc.prompt.Duration.Milliseconds()) ||
			got.TotalMilliseconds != 1000 || got.TTFTMilliseconds != 250 || got.DecodeMilliseconds != 750 ||
			got.PromptTokensPerSecond != tc.promptRate || got.DecodeTokensPerSecond != tc.decodeRate || got.EndToEndTokensPerSecond != 4 ||
			!slices.Equal(got.TokenDigests, tc.digests) {
			t.Fatalf("run %+v yielded observation %+v", run, got)
		}
	}
}

func TestSummarizeRuns(t *testing.T) {
	want := summaryMetrics{
		TTFTMillisecondsP50: 20, TTFTMillisecondsMinimum: 10,
		TotalMillisecondsP50: 80, DecodeTokensPerSecondP50: 2,
		EndToEndTokensPerSecondP50: 5,
	}
	summary := summarizeRuns([]runMetrics{
		{TTFTMilliseconds: 30, TotalMilliseconds: 90, DecodeTokensPerSecond: 3, EndToEndTokensPerSecond: 6},
		{TTFTMilliseconds: 10, TotalMilliseconds: 70, DecodeTokensPerSecond: 1, EndToEndTokensPerSecond: 4},
		{TTFTMilliseconds: 20, TotalMilliseconds: 80, DecodeTokensPerSecond: 2, EndToEndTokensPerSecond: 5},
	})
	if summary != want {
		t.Fatalf("summary = %+v, want %+v", summary, want)
	}
}

// TestBenchmarkInputsAreReads holds a benchmark's prompt suite, draft pack and
// each adapter it applies to the read notes a covered test's credit is carried on: each is noted whether it is there
// or not, and what a pass holds it by moves once it is added or changed, so a pass is not carried over another suite or
// another adapter under the same name (SQA-928).
func TestBenchmarkInputsAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	suite := filepath.Join(base, "datasets", "prompts", "suite.json")
	adapter := filepath.Join(base, "models", "lora", "adapter.safetensors")
	draft := filepath.Join(base, "models", "pack.gguf")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(suite), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(adapter), 0o755))
	if prompts, err := benchmarkPrompts(options{PromptSuite: suite}); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("an absent prompt suite read as %q: %v", prompts, err)
	}
	if ids, err := benchmarkAdapterIDs([]string{adapter}); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("an absent adapter was identified as %v: %v", ids, err)
	}
	if _, _, err := openBenchmarkRunner(t.Context(), dataroot.Roots{}, options{Draft: draft}); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("an absent explicit draft did not stop the open: %v", err)
	}
	noted := testcheck.Must(dataroot.ReadNotes(notes, base))(t)
	for _, name := range []string{"datasets/prompts/suite.json", "models/lora/adapter.safetensors", "models/pack.gguf"} {
		if !slices.Contains(noted, name) {
			t.Errorf("the absent %s a run asked for is not noted; the notes are %q", name, noted)
		}
	}
	absent := plan.DataReadDigest(suite)
	testcheck.NoError(t, os.WriteFile(suite, []byte(`["one"]`), 0o644))
	if prompts := testcheck.Must(benchmarkPrompts(options{PromptSuite: suite}))(t); !slices.Equal(prompts, []string{"one"}) {
		t.Fatalf("the suite reads as %q", prompts)
	}
	added := plan.DataReadDigest(suite)
	testcheck.NoError(t, os.WriteFile(suite, []byte(`["one", "two"]`), 0o644))
	if changed := plan.DataReadDigest(suite); absent == added || added == changed {
		t.Errorf("a pass over the suite is held as %q absent, %q added and %q changed, want three", absent, added, changed)
	}
	held := plan.DataReadDigest(adapter)
	testcheck.NoError(t, os.WriteFile(adapter, []byte("weights"), 0o644))
	if plan.DataReadDigest(adapter) == held {
		t.Errorf("a pass that found no adapter is still held as %q once it is there", held)
	}
}
