//overgo:runtime-inputs caller

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"runtime"
	"runtime/pprof"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/benchmarkrecord/sequencebatch"
	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/fsatomic"
	"overgo/internal/inference"
	"overgo/internal/landing"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/strataspec"
	"overgo/internal/tensorstats"
	"overgo/internal/tokenizer"
)

// Benchmark admission bounds are owned here so every CLI path rejects the
// same unsafe workload envelope before allocating runtime resources.
const (
	defaultBenchmarkTokens = 32
	minBenchmarkTokens     = 1
	maxBenchmarkTokens     = 1 << 20
	defaultBenchmarkRuns   = 5
	minBenchmarkRuns       = 1
	maxBenchmarkRuns       = 1000
	defaultBenchmarkWarmup = 1
	minBenchmarkWarmup     = 0
	maxBenchmarkWarmup     = 100
	maxBenchmarkSequences  = 1024
)

type options struct {
	Model             string
	Prompt            string
	PromptSuite       string
	CompareFactor     string
	Device            int
	Tokens            int
	Runs              int
	Warmup            int
	CachePrompt       bool
	BatchSequences    int
	ContextShift      bool
	Speculative       bool
	Draft             string
	LookupCalibration string
	Temperature       float64
	TopK              int
	DeviceTopK        bool
	LoRA              []string
	Publish           bool
	CPUProfile        string
	CheckPaired       string
	RecordPaired      string
	PairedRecord      string
	ReplayPaired      string
	MeasurePaired     string
	Fixture           string
	Case              string
}

type benchmarkOptions = options

type runMetrics struct {
	RequestState            string   `json:"request_state,omitempty"`
	Run                     int      `json:"run"`
	PromptDigest            string   `json:"prompt_digest"`
	OutputDigests           []string `json:"output_digests"`
	PromptTokens            int      `json:"prompt_tokens"`
	CachedPromptTokens      int      `json:"cached_prompt_tokens"`
	OutputTokens            int      `json:"output_tokens"`
	HostLogitTokens         int      `json:"host_logit_tokens"`
	DeviceSelectedTokens    int      `json:"device_selected_tokens"`
	DeviceTopKTokens        int      `json:"device_top_k_tokens"`
	PromptMilliseconds      float64  `json:"prompt_ms"`
	PromptTokensPerSecond   float64  `json:"prompt_tokens_per_second"`
	TTFTMilliseconds        float64  `json:"ttft_ms"`
	TotalMilliseconds       float64  `json:"total_ms"`
	DecodeMilliseconds      float64  `json:"decode_ms"`
	EndToEndTokensPerSecond float64  `json:"end_to_end_tokens_per_second"`
	DecodeTokensPerSecond   float64  `json:"decode_tokens_per_second"`
	KernelLaunches          uint64   `json:"custom_kernel_launches"`
	StreamSynchronizations  uint64   `json:"stream_synchronizations"`
	HostToDeviceCopies      uint64   `json:"host_to_device_copies"`
	HostToDeviceBytes       uint64   `json:"host_to_device_bytes"`
	DeviceToHostCopies      uint64   `json:"device_to_host_copies"`
	DeviceToHostBytes       uint64   `json:"device_to_host_bytes"`
	benchmarkrecord.DeviceOperations
	KernelLaunchesPerToken   float64 `json:"custom_kernel_launches_per_output_token"`
	SynchronizationsPerToken float64 `json:"stream_synchronizations_per_output_token"`

	Drafts *draftCounts `json:"drafts,omitempty"`
}

type summaryMetrics struct {
	TTFTMillisecondsP50        float64 `json:"ttft_ms_p50"`
	TTFTMillisecondsMinimum    float64 `json:"ttft_ms_min"`
	TotalMillisecondsP50       float64 `json:"total_ms_p50"`
	PromptTokensPerSecondP50   float64 `json:"prompt_tokens_per_second_p50"`
	DecodeTokensPerSecondP50   float64 `json:"decode_tokens_per_second_p50"`
	EndToEndTokensPerSecondP50 float64 `json:"end_to_end_tokens_per_second_p50"`
}

type benchmarkResult struct {
	ModelID            artifact.ID              `json:"model_id"`
	RecipeID           artifact.ID              `json:"recipe_id"`
	TokenizerContainer artifact.ID              `json:"tokenizer_container"`
	Environment        runrecord.Environment    `json:"environment"`
	EnvironmentID      artifact.ID              `json:"environment_id"`
	CodeCommit         string                   `json:"code_commit"`
	ModuleDigest       string                   `json:"module_digest"`
	OptionsDigest      string                   `json:"options_digest"`
	AdapterIDs         []artifact.ID            `json:"adapter_ids,omitempty"`
	ModelPath          string                   `json:"model_path"`
	ModelName          string                   `json:"model_name"`
	Architecture       string                   `json:"architecture"`
	FileType           string                   `json:"file_type"`
	ParameterCount     uint64                   `json:"parameter_count"`
	ModelBytes         uint64                   `json:"model_bytes"`
	Residency          recipe.ResidencyPolicy   `json:"residency"`
	RealizedResidency  recipe.RealizedResidency `json:"realized_residency"`
	// EndOfSequenceIgnored records continuation past EOG. SamplingProtocol
	// distinguishes this from historical results that banned EOG winners.
	EndOfSequenceIgnored   bool                    `json:"end_of_sequence_ignored"`
	SamplingProtocol       string                  `json:"sampling_protocol"`
	SamplerOrder           []sampling.SamplerStage `json:"sampler_order"`
	Prompt                 string                  `json:"prompt"`
	PromptSuite            []string                `json:"prompt_suite"`
	WorkloadDigest         string                  `json:"workload_digest"`
	RequestedWarmup        int                     `json:"requested_warmup"`
	WarmupRuns             []runMetrics            `json:"warmup_runs,omitempty"`
	TokensPerSequence      int                     `json:"tokens_per_sequence"`
	RequestedRuns          int                     `json:"requested_runs"`
	CachePrompt            bool                    `json:"cache_prompt"`
	BatchSequences         int                     `json:"batch_sequences"`
	RepairPanelWidth       int                     `json:"qualified_repair_panel_width,omitempty"`
	Speculative            bool                    `json:"speculative"`
	StrataRound            *strataControl          `json:"strata_round,omitempty"`
	ContextShift           bool                    `json:"context_shift"`
	Temperature            float64                 `json:"temperature"`
	TopK                   int                     `json:"top_k"`
	DeviceTopK             bool                    `json:"device_top_k"`
	Device                 driver.DeviceInfo       `json:"device"`
	LoadMilliseconds       float64                 `json:"load_ms"`
	HostHeapBeforeBytes    uint64                  `json:"host_heap_before_bytes"`
	HostHeapAfterLoadBytes uint64                  `json:"host_heap_after_load_bytes"`
	HostHeapAfterRunsBytes uint64                  `json:"host_heap_after_runs_bytes"`
	DeviceAfterLoadBytes   uint64                  `json:"device_after_load_bytes"`
	DeviceAfterRunsBytes   uint64                  `json:"device_after_runs_bytes"`
	DevicePeakBytes        uint64                  `json:"device_peak_bytes"`
	Runs                   []runMetrics            `json:"runs"`
	Summary                summaryMetrics          `json:"summary"`
}

func main() {
	clioptions.Main(func() error { return run(os.Args[1:]) })
}

func parseOptions(args []string) (options, error) {
	flags := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	var result options
	modelFlags := modelcli.AddModelFlags(flags, "load GGUF LoRA adapter at scale 1; repeatable")
	flags.StringVar(&result.PromptSuite, "prompt-suite", "", "JSON array of prompts, rotated in order across measured sequences")
	flags.StringVar(&result.CompareFactor, "compare", "", "interleaved lossless comparison factor: cache_prompt or speculative")
	flags.IntVar(&result.Tokens, "tokens", defaultBenchmarkTokens, "maximum generated tokens per run")
	flags.IntVar(&result.Runs, "runs", defaultBenchmarkRuns, "measured runs")
	flags.IntVar(&result.Warmup, "warmup", defaultBenchmarkWarmup, "unmeasured warmup runs")
	flags.BoolVar(&result.ContextShift, "context-shift", false, "enable rolling context shift")
	flags.BoolVar(&result.Speculative, "speculative", false, "enable NextN MTP speculative decode")
	flags.StringVar(&result.LookupCalibration, "lookup-calibration", "", "with -draft, separate JSON prompt suite to price longer lookup windows before timing")
	flags.StringVar(&result.Draft, "draft", "", "matching draft GGUF for the served Strata suffix/MTP round (single-sequence greedy runs)")
	flags.Float64Var(&result.Temperature, "temperature", 0, "sampling temperature")
	flags.IntVar(&result.TopK, "top-k", 40, "sampling top-K limit")
	flags.BoolVar(&result.DeviceTopK, "device-top-k", false, "transfer bounded top-K candidates")
	flags.BoolVar(&result.CachePrompt, "cache-prompt", false, "reuse retained prompt state between runs")
	flags.IntVar(&result.BatchSequences, "batch-sequences", 0, "continuous-batch sequence count; zero uses Generate")
	flags.BoolVar(&result.Publish, "publish", false, "commit the result as benchmark evidence with a verification claim (requires OVERGO_DATA_ROOT and a clean worktree)")
	flags.StringVar(&result.CPUProfile, "cpuprofile", "", "write a Go CPU profile of the whole run to this file (host-side time between kernels)")
	flags.StringVar(&result.CheckPaired, "check-paired", "", "judge the newest store record of this frozen paired serving protocol (JSON) without a device; exits 0 only on a pass")
	flags.StringVar(&result.RecordPaired, "record-paired", "", "commit the paired serving record (JSON, the argument) this checkout measured under this frozen protocol (JSON) to the store; a loss-limit protocol's control-only calibration is also written into the protocol file, with the rounds it sizes")
	flags.StringVar(&result.MeasurePaired, "measure-paired", "", "measure this frozen paired serving protocol (JSON) on one load of the model, the argument, and print its record for -record-paired; its prompts and forced continuation are -case's in -fixture's fixtures, and a loss-limit protocol whose calibration is not recorded measures that calibration, the control in both arms")
	flags.StringVar(&result.Fixture, "fixture", "", "the fixtures under fixtures/prompt_ids and fixtures/answer_log_probabilities a -measure-paired protocol's tokens come from")
	flags.StringVar(&result.Case, "case", "", "the fixture case whose prompt, repeated end to end, and generated tokens a -measure-paired protocol's prompts and forced continuation are")
	flags.StringVar(&result.ReplayPaired, "replay-paired", "", "judge the store record (its ID, the argument) of this frozen paired serving protocol (JSON) again, read-only and without a device: as its protocol's rule judged it when it was measured, and as the rule the protocol freezes judges it now")
	if err := flags.Parse(args); err != nil {
		return options{}, err
	}
	explicit := clioptions.ExplicitOverrides(flags)
	if explicit.Has("lookup-calibration") && (result.Draft == "" || strings.TrimSpace(result.LookupCalibration) == "" || result.CachePrompt) {
		return options{}, errors.New("benchmark: -lookup-calibration requires a prompt suite, -draft and no prompt cache")
	}
	if explicit.Has("draft") {
		if strings.TrimSpace(result.Draft) == "" || remoteprovider.IsRemoteLocation(result.Draft) {
			return options{}, errors.New("benchmark: -draft requires a local Strata draft GGUF")
		}
		if result.BatchSequences != 0 || result.ContextShift || result.Temperature != 0 || result.DeviceTopK ||
			explicit.Has("speculative") || explicit.Has("lora") || result.Publish || result.CompareFactor != "" || result.MeasurePaired != "" {
			return options{}, errors.New("benchmark: -draft requires single-sequence greedy generation without -context-shift, -device-top-k, -speculative, -lora, publication or paired comparison")
		}
		result.Speculative = true
	}
	if result.MeasurePaired != "" || result.Fixture != "" || result.Case != "" {
		if result.MeasurePaired == "" || result.Fixture == "" || result.Case == "" || flags.NArg() != 1 ||
			result.CheckPaired != "" || result.RecordPaired != "" || result.ReplayPaired != "" {
			return options{}, errors.New("usage: benchmark -measure-paired <protocol.json> -fixture <name> -case <name> [-device n] <model>")
		}
		result.Model, result.Device = flags.Arg(0), *modelFlags.DeviceOrdinal
		return result, nil
	}
	if result.CheckPaired != "" || result.RecordPaired != "" || result.ReplayPaired != "" {
		if flags.NFlag() != 1 || result.CheckPaired != "" && flags.NArg() != 0 || result.CheckPaired == "" && flags.NArg() != 1 {
			return options{}, errors.New("usage: benchmark -check-paired <protocol.json> | benchmark -record-paired <protocol.json> <record.json> | benchmark -replay-paired <protocol.json> <record id>")
		}
		result.PairedRecord = flags.Arg(0)
		return result, nil
	}
	result.Device = *modelFlags.DeviceOrdinal
	result.LoRA = modelFlags.LoRAPaths()
	if result.PromptSuite == "" {
		if flags.NArg() != 2 || flags.Arg(1) == "" {
			return options{}, errors.New("usage: benchmark [options] <model.gguf> <prompt>")
		}
		result.Model, result.Prompt = flags.Arg(0), flags.Arg(1)
	} else {
		if flags.NArg() != 1 {
			return options{}, errors.New("usage: benchmark -prompt-suite prompts.json [options] <model.gguf>")
		}
		result.Model = flags.Arg(0)
	}
	if result.Tokens < minBenchmarkTokens || result.Tokens > maxBenchmarkTokens {
		return options{}, fmt.Errorf("benchmark: -tokens must be in [%d,%d]", minBenchmarkTokens, maxBenchmarkTokens)
	}
	if result.Runs < minBenchmarkRuns || result.Runs > maxBenchmarkRuns {
		return options{}, fmt.Errorf("benchmark: -runs must be in [%d,%d]", minBenchmarkRuns, maxBenchmarkRuns)
	}
	if result.Warmup < minBenchmarkWarmup || result.Warmup > maxBenchmarkWarmup {
		return options{}, fmt.Errorf("benchmark: -warmup must be in [%d,%d]", minBenchmarkWarmup, maxBenchmarkWarmup)
	}
	if result.BatchSequences < 0 || result.BatchSequences > maxBenchmarkSequences {
		return options{}, fmt.Errorf("benchmark: -batch-sequences must be in [0,%d]", maxBenchmarkSequences)
	}
	if result.BatchSequences > 0 && result.CachePrompt {
		return options{}, errors.New("benchmark: -cache-prompt is unavailable in continuous-batch mode")
	}
	if result.BatchSequences > 0 && result.Speculative {
		return options{}, errors.New("benchmark: speculative decoding is unavailable in continuous-batch mode")
	}
	if result.Temperature < 0 || result.TopK < 0 {
		return options{}, errors.New("benchmark: temperature and top-K must be non-negative")
	}
	if result.DeviceTopK && (result.BatchSequences == 0 || result.Temperature == 0 || result.TopK == 0) {
		return options{}, errors.New("benchmark: -device-top-k requires continuous sampling with positive temperature and top-K")
	}
	if result.CompareFactor != "" {
		if result.Publish || result.BatchSequences != 0 || result.Temperature != 0 ||
			result.CompareFactor != "cache_prompt" && result.CompareFactor != "speculative" ||
			result.CompareFactor == "cache_prompt" && result.CachePrompt ||
			result.CompareFactor == "speculative" && result.Speculative {
			return options{}, errors.New("benchmark: paired comparison requires one disabled lossless factor, single-sequence greedy mode, and no direct publication")
		}
	}
	if _, err := benchmarkSampler(result); err != nil {
		return options{}, fmt.Errorf("benchmark sampling: %w", err)
	}
	return result, nil
}

func run(args []string) error {
	return runBenchmark(context.Background(), args)
}

// runBenchmark admits timed work before loading a model or contacting a server.
func runBenchmark(ctx context.Context, args []string) error {
	if len(args) != 0 && args[0] == "family-mix" {
		return runFamilyMix(ctx, args[1:], os.Stdout, os.Stderr)
	}
	if len(args) != 0 && args[0] == "strata" {
		_, err := landing.Measuring(ctx, os.Stderr, func() error {
			return runStrata(args[1:], os.Stdout, os.Stderr)
		})
		return err
	}
	options, err := parseOptions(args)
	if err != nil {
		return err
	}
	if options.CheckPaired != "" {
		return runCheckPaired(ctx, options.CheckPaired, os.Stdout)
	}
	if options.RecordPaired != "" {
		return runRecordPaired(ctx, options.RecordPaired, options.PairedRecord, os.Stdout)
	}
	if options.ReplayPaired != "" {
		return runReplayPaired(ctx, options.ReplayPaired, options.PairedRecord, os.Stdout)
	}
	if options.MeasurePaired != "" {
		return runMeasurePaired(ctx, options, os.Stdout, os.Stderr)
	}
	if remoteprovider.IsRemoteLocation(options.Model) {
		return errors.New("benchmark: a hosted model has no local decode to measure; evaluate scores it through the relay")
	}
	prompts, err := benchmarkPrompts(options)
	if err != nil {
		return err
	}
	var result benchmarkResult
	var candidateResult *benchmarkResult
	var pairFirst []string
	reading, err := landing.Measuring(ctx, os.Stderr, func() error {
		result, candidateResult, pairFirst, err = profileArms(ctx, options, prompts)
		return err
	})
	if err != nil {
		return err
	}
	if options.Publish && len(reading.Competing) != 0 {
		return fmt.Errorf("benchmark: cannot publish a measurement alongside %v", reading.Competing)
	}
	if candidateResult != nil {
		comparison, compareErr := compareBenchmarkResults(result, *candidateResult, options.CompareFactor, pairFirst)
		if compareErr != nil {
			return compareErr
		}
		return clioptions.WritePrettyJSON(os.Stdout, pairedBenchmarkResult{
			Baseline: result, Candidate: *candidateResult, Comparison: comparison, ComparisonID: comparison.ID,
		})
	}
	if err := clioptions.WritePrettyJSON(os.Stdout, result); err != nil {
		return err
	}
	if !options.Publish {
		return nil
	}
	return publishBenchmarkEvidence(ctx, result)
}

// profileArms starts profiling after admission so queue time stays outside the sample.
func profileArms(ctx context.Context, options options, prompts []string) (benchmarkResult, *benchmarkResult, []string, error) {
	if options.CPUProfile != "" {
		profile, profileErr := os.Create(options.CPUProfile)
		if profileErr != nil {
			return benchmarkResult{}, nil, nil, profileErr
		}
		defer profile.Close()
		if profileErr := pprof.StartCPUProfile(profile); profileErr != nil {
			return benchmarkResult{}, nil, nil, profileErr
		}
		defer pprof.StopCPUProfile()
	}
	return measureArms(ctx, options, prompts)
}

// openBenchmarkRunner keeps ordinary runs independent of the store's active draft.
// A served open can attach an incompatible pack as a different kind of draft,
// so check what the runner actually loaded before timing the first request.
func openBenchmarkRunner(ctx context.Context, roots dataroot.Roots, options options) (*inference.Runner, *strataControl, error) {
	path := roots.ResolveModelPath(options.Model)
	open := modelcli.BuildOpenOptions(options.Device, options.LoRA, 1)
	if options.Draft == "" {
		runner, err := modelcli.OpenRunner(ctx, roots.Store, path, open)
		return runner, nil, err
	}
	open.Draft = roots.ResolveModelPath(options.Draft)
	open.LookupBursts = options.LookupCalibration != ""
	open.HoldExperts = open.LookupBursts
	before, err := os.Stat(dataroot.ReadPath(open.Draft))
	if err != nil {
		return nil, nil, err
	}
	runner, err := modelcli.OpenServedRunner(ctx, roots.Store, path, open)
	if err != nil {
		return nil, nil, err
	}
	round := &strataControl{MaxDraftTokens: runner.SpeculativeDraftTokens()}
	if open.LookupBursts {
		round.Lookup = &lookupCalibration{}
	}
	if !runner.SpeculatesByDefault() || !round.matches(runner.RealizedResidency()) {
		return nil, nil, errors.Join(fmt.Errorf("benchmark: -draft requires the served Strata suffix/MTP round, got %s with %d draft tokens", runner.RealizedResidency(), round.MaxDraftTokens), runner.Close())
	}
	round.DraftID, err = artifact.IdentifyFile(artifact.KindDraft, open.Draft)
	if err != nil {
		return nil, nil, errors.Join(err, runner.Close())
	}
	after, err := os.Stat(open.Draft)
	if err != nil || !fsatomic.SameFileVersion(before, after) {
		return nil, nil, errors.Join(errors.New("benchmark: draft changed during load"), err, runner.Close())
	}
	return runner, round, nil
}

// measureArms loads the model, measures the baseline arm and, when a
// comparison factor is set, the candidate arm interleaved with it, and
// returns the validated results and which arm ran first in each pair.
func measureArms(ctx context.Context, options options, prompts []string) (benchmarkResult, *benchmarkResult, []string, error) {
	cuda, err := driver.Open()
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	defer cuda.Close()
	if err := cuda.Init(); err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	device, err := cuda.DeviceInfo(options.Device)
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	loadStarted := processmeasure.NewStopwatch()
	roots, err := dataroot.Resolve()
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	runner, round, err := openBenchmarkRunner(ctx, roots, options)
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	defer runner.Close()
	codeCommit, err := runrecord.ExecutableCodeCommit(".")
	if err != nil && !options.Publish && options.CompareFactor == "" {
		// A printed run measures an uncommitted change against the HEAD it
		// sits on; the module digest marks the build modified. Evidence
		// and paired comparisons still require the exact revision.
		codeCommit, err = runrecord.HeadCommit(".")
	}
	if err != nil {
		return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark source identity: %w", err)
	}
	moduleDigest, err := benchmarkModuleDigest()
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	adapters, err := benchmarkAdapterIDs(options.LoRA)
	if err != nil {
		return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark adapter identity: %w", err)
	}
	description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	// The runner has loaded the model on the card, so the environment names the driver, CUDA and cuBLASLt it runs on.
	environment, err := runrecord.CurrentEnvironment(device.UUID, "cuda")
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	loadDuration, err := loadStarted.Elapsed()
	if err != nil {
		return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark load measurement: %w", err)
	}
	var afterLoad runtime.MemStats
	runtime.ReadMemStats(&afterLoad)
	deviceAfterLoad, err := runner.DeviceMemoryStats()
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	var lookup *strataspec.LookupTrial
	if round != nil && round.Lookup != nil {
		if err := round.Lookup.calibrate(ctx, runner, options, prompts); err != nil {
			return benchmarkResult{}, nil, nil, err
		}
		lookup = &strataspec.LookupTrial{Profile: round.Lookup.Profile}
	}
	optionsDigest, err := benchmarkOptionsDigest(benchmarkConfiguration(options, adapters), round)
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	promptIDs := make([][]tokenizer.TokenID, len(prompts))
	for index, prompt := range prompts {
		promptIDs[index], err = runner.TokenizeText(prompt, true, false)
		if err != nil {
			return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark prompt %d: %w", index, err)
		}
	}
	execute := func(index int, arm benchmarkOptions) (runMetrics, error) {
		promptIndex := benchmarkPromptIndex(index, len(prompts))
		prompt := prompts[promptIndex]
		ids := promptIDs[promptIndex]
		if arm.BatchSequences > 0 {
			return executeContinuousBatch(ctx, runner, arm, batchPrompts(promptIDs, index, arm.BatchSequences), runPromptDigest(prompts, index, arm.BatchSequences), index)
		}
		metrics := runMetrics{Run: index, PromptTokens: len(ids)}
		generation, samplerErr := metrics.generationOptions(arm)
		generation.Lookup = lookup
		if samplerErr != nil {
			return runMetrics{}, samplerErr
		}
		beforeExecution, statsErr := runner.DeviceExecutionStats()
		if statsErr != nil {
			return runMetrics{}, statsErr
		}
		timing := benchmarkrecord.StartGenerationTiming()
		promptEvaluation := modelapi.PromptEvaluation{}
		outputDigest := newTokenDigest()
		generation.OnPromptEvaluated = func(evaluation modelapi.PromptEvaluation) { promptEvaluation = evaluation }
		generation.OnToken = func(event modelapi.TokenEvent) error {
			metrics.OutputTokens++
			outputDigest.add(event.ID)
			if len(event.Logits) == 0 {
				metrics.DeviceSelectedTokens++
			} else {
				metrics.HostLogitTokens++
			}
			return timing.Token()
		}
		_, _, generationErr := runner.Generate(ctx, prompt, generation)
		total, ttft, decode, timingErr := timing.Finish()
		if generationErr != nil {
			return runMetrics{}, generationErr
		}
		if lookup != nil {
			count, err := lookupExperts(ctx, runner)
			if err != nil {
				return runMetrics{}, err
			}
			if count != round.Lookup.CardExperts {
				return runMetrics{}, fmt.Errorf("benchmark: device expert count changed from %d to %d after calibration", round.Lookup.CardExperts, count)
			}
		}
		if timingErr != nil {
			return runMetrics{}, timingErr
		}
		afterExecution, statsErr := runner.DeviceExecutionStats()
		if statsErr != nil {
			return runMetrics{}, statsErr
		}
		metrics.PromptDigest = benchmarkPromptDigest(prompt)
		metrics.OutputDigests = []string{outputDigest.sum()}
		return metrics.measured(promptEvaluation, total, ttft, decode, beforeExecution, afterExecution), nil
	}
	var candidate benchmarkOptions
	var candidateWarmups, candidateRuns []runMetrics
	var pairFirst []string
	if options.CompareFactor != "" {
		candidate = options
		switch options.CompareFactor {
		case "cache_prompt":
			candidate.CachePrompt = true
		case "speculative":
			candidate.Speculative = true
		}
		candidateWarmups = make([]runMetrics, options.Warmup)
		candidateRuns = make([]runMetrics, options.Runs)
		pairFirst = make([]string, options.Runs)
	}
	warmups := make([]runMetrics, options.Warmup)
	for index := range warmups {
		warmups[index], err = execute(-(index + 1), options)
		if err != nil {
			return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark baseline warmup %d: %w", index, err)
		}
		if candidateWarmups != nil {
			candidateWarmups[index], err = execute(-(index + 1), candidate)
			if err != nil {
				return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark candidate warmup %d: %w", index, err)
			}
		}
	}
	runs := make([]runMetrics, options.Runs)
	for index := range runs {
		if candidateRuns != nil && index%2 == 1 {
			pairFirst[index] = "candidate"
			candidateRuns[index], err = execute(index, candidate)
			if err != nil {
				return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark candidate run %d: %w", index, err)
			}
		}
		runs[index], err = execute(index, options)
		if err != nil {
			return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark baseline run %d: %w", index, err)
		}
		if candidateRuns != nil && index%2 == 0 {
			pairFirst[index] = "baseline"
			candidateRuns[index], err = execute(index, candidate)
			if err != nil {
				return benchmarkResult{}, nil, nil, fmt.Errorf("benchmark candidate run %d: %w", index, err)
			}
		}
	}
	var afterRuns runtime.MemStats
	runtime.ReadMemStats(&afterRuns)
	deviceAfterRuns, err := runner.DeviceMemoryStats()
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	// Report the recipe's repair panel qualification separately from the
	// batch size just measured. It does not qualify an adapted model.
	var panelWidth int
	if len(adapters) == 0 {
		width, err := runner.RuntimePolicy().RepairPanelWidth(description.Identity, environment.ID)
		if err != nil {
			return benchmarkResult{}, nil, nil, err
		}
		if width > 1 {
			panelWidth = width
		}
	}
	properties := runner.ModelProperties()
	result := benchmarkResult{
		RepairPanelWidth:       panelWidth,
		ModelID:                runner.ModelID(),
		RecipeID:               description.Identity.Recipe,
		TokenizerContainer:     runner.ModelID(),
		Environment:            environment,
		EnvironmentID:          environment.ID,
		CodeCommit:             codeCommit,
		ModuleDigest:           moduleDigest,
		OptionsDigest:          optionsDigest,
		AdapterIDs:             adapters,
		ModelPath:              properties.Path,
		ModelName:              properties.Name,
		Architecture:           properties.Architecture,
		FileType:               properties.FileType,
		ParameterCount:         properties.ParameterCount,
		ModelBytes:             properties.ModelSize,
		Residency:              runner.Residency(),
		RealizedResidency:      runner.RealizedResidency(),
		EndOfSequenceIgnored:   true,
		SamplingProtocol:       benchmarkProtocol(options.Temperature),
		SamplerOrder:           benchmarkSamplingConfig(options).Samplers,
		Prompt:                 prompts[0],
		PromptSuite:            prompts,
		WorkloadDigest:         benchmarkWorkloadDigest(prompts),
		RequestedWarmup:        options.Warmup,
		WarmupRuns:             warmups,
		TokensPerSequence:      options.Tokens,
		RequestedRuns:          options.Runs,
		Speculative:            options.Speculative,
		StrataRound:            round,
		ContextShift:           options.ContextShift,
		CachePrompt:            options.CachePrompt,
		BatchSequences:         options.BatchSequences,
		Temperature:            options.Temperature,
		TopK:                   options.TopK,
		DeviceTopK:             options.DeviceTopK,
		Device:                 device,
		LoadMilliseconds:       float64(loadDuration) / float64(time.Millisecond),
		HostHeapBeforeBytes:    before.HeapAlloc,
		HostHeapAfterLoadBytes: afterLoad.HeapAlloc,
		HostHeapAfterRunsBytes: afterRuns.HeapAlloc,
		DeviceAfterLoadBytes:   deviceAfterLoad.CurrentBytes,
		DeviceAfterRunsBytes:   deviceAfterRuns.CurrentBytes,
		DevicePeakBytes:        deviceAfterRuns.PeakBytes,
		Runs:                   runs,
		Summary:                summarizeRuns(runs),
	}
	if err := validateBenchmarkResult(result); err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	if candidateRuns == nil {
		return result, nil, nil, nil
	}
	candidateResult := result
	candidateResult.Runs = candidateRuns
	candidateResult.WarmupRuns = candidateWarmups
	candidateResult.Summary = summarizeRuns(candidateRuns)
	candidateResult.CachePrompt = candidate.CachePrompt
	candidateResult.Speculative = candidate.Speculative
	candidateResult.OptionsDigest, err = benchmarkOptionsDigest(benchmarkConfiguration(candidate, adapters), round)
	if err != nil {
		return benchmarkResult{}, nil, nil, err
	}
	return result, &candidateResult, pairFirst, nil
}

// Each output digest represents one sequence. The first token of every
// sequence belongs to TTFT, and only uncached input contributes to prompt
// throughput. PromptTokens retains the full tokenized request.
func (m runMetrics) measured(prompt modelapi.PromptEvaluation, total, ttft, decode time.Duration, before, after devicestats.ExecutionStats) runMetrics {
	m.RequestState = prompt.RequestState
	m.CachedPromptTokens = prompt.Cached
	m.PromptMilliseconds = float64(prompt.Duration) / float64(time.Millisecond)
	m.TTFTMilliseconds = float64(ttft) / float64(time.Millisecond)
	m.TotalMilliseconds = float64(total) / float64(time.Millisecond)
	m.DecodeMilliseconds = float64(decode) / float64(time.Millisecond)
	m.KernelLaunches = after.KernelLaunches - before.KernelLaunches
	m.StreamSynchronizations = after.StreamSynchronizations - before.StreamSynchronizations
	m.HostToDeviceCopies = after.HostToDeviceCopies - before.HostToDeviceCopies
	m.HostToDeviceBytes = after.HostToDeviceBytes - before.HostToDeviceBytes
	m.DeviceToHostCopies = after.DeviceToHostCopies - before.DeviceToHostCopies
	m.DeviceToHostBytes = after.DeviceToHostBytes - before.DeviceToHostBytes
	m.DeviceToDeviceCopies = after.DeviceToDeviceCopies - before.DeviceToDeviceCopies
	m.DeviceToDeviceBytes = after.DeviceToDeviceBytes - before.DeviceToDeviceBytes
	m.DeviceMemsets = after.DeviceMemsets - before.DeviceMemsets
	m.DeviceMemsetBytes = after.DeviceMemsetBytes - before.DeviceMemsetBytes
	m.GraphInstantiations = after.GraphInstantiations - before.GraphInstantiations
	m.GraphUpdates = after.GraphUpdates - before.GraphUpdates
	m.GraphLaunches = after.GraphLaunches - before.GraphLaunches
	if uncached := prompt.Tokens - prompt.Cached; uncached > 0 && prompt.Duration > 0 {
		m.PromptTokensPerSecond = float64(uncached) / prompt.Duration.Seconds()
	}
	if m.OutputTokens > 0 {
		m.KernelLaunchesPerToken = float64(m.KernelLaunches) / float64(m.OutputTokens)
		m.SynchronizationsPerToken = float64(m.StreamSynchronizations) / float64(m.OutputTokens)
	}
	if total > 0 {
		m.EndToEndTokensPerSecond = float64(m.OutputTokens) / total.Seconds()
	}
	if tokens := m.OutputTokens - len(m.OutputDigests); tokens > 0 && decode > 0 {
		m.DecodeTokensPerSecond = float64(tokens) / decode.Seconds()
	}
	return m
}

func executeContinuousBatch(
	ctx context.Context,
	runner *inference.Runner,
	options options,
	prompts [][]tokenizer.TokenID,
	promptDigest string,
	index int,
) (metrics runMetrics, err error) {
	var deviceTopK int
	if options.DeviceTopK {
		deviceTopK = options.TopK
	}
	batch, err := sequencebatch.Open(runner, inference.ContinuousBatchOptions{MaxSequences: options.BatchSequences, ContextShift: options.ContextShift}, options.Temperature == 0, deviceTopK)
	if err != nil {
		return runMetrics{}, err
	}
	defer func() { err = errors.Join(err, batch.Close()) }()
	beforeExecution, err := runner.DeviceExecutionStats()
	if err != nil {
		return runMetrics{}, err
	}
	timing := benchmarkrecord.StartGenerationTiming()
	sampler, err := benchmarkSampler(options)
	if err != nil {
		return runMetrics{}, err
	}
	selected := func(output inference.SequenceBatchOutput) (tokenizer.TokenID, error) {
		if batch.DeviceGreedy {
			return output.Token, nil
		}
		if options.DeviceTopK {
			ids := make([]int, len(output.Candidates))
			logits := make([]float32, len(output.Candidates))
			for index, candidate := range output.Candidates {
				ids[index], logits[index] = int(candidate.ID), candidate.Logit
			}
			id, sampleErr := sampler.SampleTopK(ids, logits, runner.SamplingVocabularySize(), nil)
			return tokenizer.TokenID(id), sampleErr
		}
		id, sampleErr := sampler.Sample(output.Logits)
		return tokenizer.TokenID(id), sampleErr
	}
	outputTokens := 0
	outputDigests := make([]*tokenDigest, options.BatchSequences)
	for index := range outputDigests {
		outputDigests[index] = newTokenDigest()
	}
	err = sequencebatch.Run(ctx, prompts, options.Tokens, batch.Step, func(_ int, output inference.SequenceBatchOutput) (tokenizer.TokenID, error) {
		token, selectErr := selected(output)
		if selectErr == nil {
			outputDigests[output.ID-1].add(token)
			outputTokens++
		}
		return token, selectErr
	}, timing.Token)
	if err != nil {
		return runMetrics{}, err
	}
	total, ttft, decode, err := timing.Finish()
	if err != nil {
		return runMetrics{}, err
	}
	afterExecution, err := runner.DeviceExecutionStats()
	if err != nil {
		return runMetrics{}, err
	}
	promptTokens := 0
	for _, prompt := range prompts {
		promptTokens += len(prompt)
	}
	digests := make([]string, len(outputDigests))
	for index, digest := range outputDigests {
		digests[index] = digest.sum()
	}
	metrics = runMetrics{
		Run: index, PromptDigest: promptDigest, OutputDigests: digests,
		PromptTokens: promptTokens, OutputTokens: outputTokens,
	}
	switch {
	case batch.DeviceGreedy:
		metrics.DeviceSelectedTokens = outputTokens
	case options.DeviceTopK:
		metrics.DeviceTopKTokens = outputTokens
	default:
		metrics.HostLogitTokens = outputTokens
	}
	// A continuous batch evaluates the whole prompt in its first step.
	evaluation := modelapi.PromptEvaluation{Tokens: promptTokens, Duration: ttft}
	return metrics.measured(evaluation, total, ttft, decode, beforeExecution, afterExecution), nil
}

func summarizeRuns(runs []runMetrics) summaryMetrics {
	ttft := make([]float64, len(runs))
	total := make([]float64, len(runs))
	prompt := make([]float64, len(runs))
	decode := make([]float64, len(runs))
	endToEnd := make([]float64, len(runs))
	for index, run := range runs {
		ttft[index] = run.TTFTMilliseconds
		total[index] = run.TotalMilliseconds
		prompt[index] = run.PromptTokensPerSecond
		decode[index] = run.DecodeTokensPerSecond
		endToEnd[index] = run.EndToEndTokensPerSecond
	}
	return summaryMetrics{
		TTFTMillisecondsP50:        tensorstats.Median(ttft),
		TTFTMillisecondsMinimum:    slices.Min(ttft),
		TotalMillisecondsP50:       tensorstats.Median(total),
		PromptTokensPerSecondP50:   tensorstats.Median(prompt),
		DecodeTokensPerSecondP50:   tensorstats.Median(decode),
		EndToEndTokensPerSecondP50: tensorstats.Median(endToEnd),
	}
}
