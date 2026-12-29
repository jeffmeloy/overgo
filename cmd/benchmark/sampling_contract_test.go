package main

import (
	"context"
	"encoding/json"
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/strataspec"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type lookupReplay struct {
	counts []uint64
	picks  []tokenizer.TokenID
	calls  int
}

func (r *lookupReplay) DeviceMemory(context.Context) (devicestats.DeviceMemory, error) {
	return devicestats.DeviceMemory{Experts: &devicestats.ExpertPlacement{CardExperts: r.counts[r.calls]}}, nil
}

func (r *lookupReplay) Generate(_ context.Context, _ string, opts modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	id := r.picks[r.calls]
	r.calls++
	for width := 1; width <= strataspec.LookupWindow; width++ {
		opts.Lookup.Profile.RecordTime(width, time.Duration(r.calls)*time.Millisecond)
	}
	opts.Lookup.Profile.RecordRun(9, 7)
	return []tokenizer.TokenID{id}, "", nil
}

func TestBenchmarkSamplingContract(t *testing.T) {
	t.Run("lookup setup and stable measurements", func(t *testing.T) {
		root := t.TempDir()
		testcheck.WriteTextFile(t, root, "dev.json", `["development"]`)
		opts := testcheck.Must(parseOptions([]string{"-draft", "draft.gguf", "-lookup-calibration", filepath.Join(root, "dev.json"), "model.gguf", "held"}))(t)
		var c lookupCalibration
		for _, tc := range []struct {
			counts []uint64
			picks  []tokenizer.TokenID
			ok     bool
		}{
			{[]uint64{9, 9, 9}, []tokenizer.TokenID{1, 1}, true},
			{[]uint64{9, 8, 8, 8}, []tokenizer.TokenID{2, 1, 1}, true},
			{[]uint64{9, 8, 8, 8}, []tokenizer.TokenID{2, 1, 2}, false},
			{[]uint64{9, 8, 7}, []tokenizer.TokenID{1, 1}, false},
			{[]uint64{9, 9, 8}, []tokenizer.TokenID{1, 1}, false},
			{[]uint64{9, 9, 9}, []tokenizer.TokenID{1, 2}, false},
		} {
			replay := &lookupReplay{counts: tc.counts, picks: tc.picks}
			err := c.calibrate(t.Context(), replay, opts, []string{"held"})
			if (err == nil) != tc.ok || c.valid() != tc.ok || replay.calls != len(tc.picks) {
				t.Fatalf("counts %v picks %v calls %d: %v", tc.counts, tc.picks, replay.calls, err)
			}
			if tc.ok && (c.CardExperts != tc.counts[1] || c.Profile.Elapsed[1] != time.Duration(replay.calls)*time.Millisecond || c.Profile.Rounds[1] != 1) {
				t.Fatalf("setup or reference entered the profile: %+v", c)
			}
		}
		if err := c.calibrate(t.Context(), &lookupReplay{}, opts, []string{"development"}); err == nil {
			t.Fatal("measured a calibration prompt")
		}
	})
	t.Run("explicit served Strata draft", func(t *testing.T) {
		args := []string{"-draft", "pack.gguf", "-cache-prompt", "model.gguf", "hello"}
		opts := testcheck.Must(parseOptions(args))(t)
		var run runMetrics
		generation := testcheck.Must(run.generationOptions(opts))(t)
		if opts.Draft != "pack.gguf" || !generation.StrataRound || !generation.SpeculativeDecode || generation.PlainDecode || generation.OnDraftSpan == nil ||
			!generation.DeviceGreedy || !generation.ContinueAfterEOG || !generation.CachePrompt {
			t.Fatalf("served generation = %+v", generation)
		}
		generation.OnDraftSpan(5, 3)
		generation.OnDraftSpan(2, 0)
		if *run.Drafts != (draftCounts{Spans: 2, Drafted: 7, Accepted: 3}) {
			t.Fatalf("draft counts = %+v", run.Drafts)
		}
		for _, conflict := range []string{"-context-shift", "-batch-sequences=1", "-temperature=1", "-device-top-k",
			"-speculative", "-lora=adapter", "-publish", "-compare=speculative", "-draft=", "-draft=remote://fake/pack"} {
			if _, err := parseOptions(slices.Insert(args, 2, conflict)); err == nil {
				t.Errorf("accepted %s with a served Strata draft", conflict)
			}
		}
		if _, err := parseOptions([]string{"-measure-paired", "protocol", "-fixture", "suite", "-case", "one", "-draft", "pack.gguf", "model.gguf"}); err == nil {
			t.Error("paired capture silently ignored -draft")
		}
	})
	t.Run("calibration is separate and records longer offers", func(t *testing.T) {
		args := []string{"-lookup-calibration", "dev.json", "model.gguf", "held"}
		if _, err := parseOptions(args); err == nil {
			t.Fatal("accepted lookup without a draft")
		}
		opts := testcheck.Must(parseOptions(slices.Insert(args, 0, "-draft", "pack.gguf")))(t)
		if opts.LookupCalibration != "dev.json" {
			t.Fatal("lost calibration")
		}
		if _, err := parseOptions(slices.Insert(args, 0, "-draft", "pack.gguf", "-cache-prompt")); err == nil {
			t.Fatal("allowed calibration prompt reuse")
		}
		var run runMetrics
		generation := testcheck.Must(run.generationOptions(opts))(t)
		generation.OnDraftSpan(7, 6)
		generation.OnDraftSpan(5, 5)
		if run.Drafts.Wide != 1 {
			t.Fatalf("wide offers %+v", run.Drafts)
		}
	})
	t.Run("reported round binds the pack and refuses fallback", func(t *testing.T) {
		result, _ := pairedFixture(t)
		result.Residency, result.RealizedResidency = recipe.ResidencyHybridNative, recipe.RealizedExpertOffloaded
		result.Speculative = true
		result.StrataRound = &strataControl{MaxDraftTokens: 5, DraftID: testcheck.Must(artifact.IdentifyBytes(artifact.KindDraft, []byte("pack")))(t)}
		for _, runs := range [][]runMetrics{result.WarmupRuns, result.Runs} {
			for i := range runs {
				runs[i].HostLogitTokens, runs[i].DeviceSelectedTokens = 0, result.TokensPerSequence
				runs[i].Drafts = &draftCounts{}
			}
		}
		result.Runs[0].Drafts.observe(2, 1)
		opts := options{Tokens: 4, Runs: 3, Warmup: 1, Speculative: true}
		config := benchmarkConfiguration(opts, nil)
		result.OptionsDigest = testcheck.Must(benchmarkOptionsDigest(config, result.StrataRound))(t)
		if result.OptionsDigest == testcheck.Must(config.Digest())(t) {
			t.Fatal("Strata and NextN share an options digest")
		}
		data := testcheck.Must(json.Marshal(result))(t)
		var printed benchmarkResult
		testcheck.NoError(t, json.Unmarshal(data, &printed))
		testcheck.NoError(t, validateBenchmarkResult(printed))
		if *printed.StrataRound != *result.StrataRound || *printed.Runs[0].Drafts != *result.Runs[0].Drafts {
			t.Fatal("printed run lost its served round or draft counts")
		}
		printed.StrataRound.DraftID = testcheck.Must(artifact.IdentifyBytes(artifact.KindDraft, []byte("other")))(t)
		if validateBenchmarkResult(printed) == nil {
			t.Fatal("accepted a different draft pack under the same digest")
		}
		calibration := &lookupCalibration{Prompts: benchmarkWorkloadDigest([]string{"development"}), Duration: 1}
		result.StrataRound.Lookup = calibration
		result.StrataRound.MaxDraftTokens = strataspec.LookupWindow - 1
		calibration.Profile.RecordRun(9, 7)
		for w := 1; w <= strataspec.LookupWindow; w++ {
			calibration.Profile.RecordTime(w, 1)
		}
		result.OptionsDigest = testcheck.Must(benchmarkOptionsDigest(config, result.StrataRound))(t)
		testcheck.NoError(t, validateBenchmarkResult(result))
		calibration.Profile.RecordTime(7, 2)
		if validateBenchmarkResult(result) == nil {
			t.Fatal("window cost changed without rebinding")
		}
		calibration.Profile.Rounds[7] = 0
		result.OptionsDigest = testcheck.Must(benchmarkOptionsDigest(config, result.StrataRound))(t)
		if validateBenchmarkResult(result) == nil {
			t.Fatal("accepted incomplete calibration")
		}
		result.StrataRound.Lookup = nil
		for _, depth := range []int{0, 1, 3, 7} {
			result.StrataRound.MaxDraftTokens = depth
			result.OptionsDigest = testcheck.Must(benchmarkOptionsDigest(config, result.StrataRound))(t)
			if validateBenchmarkResult(result) == nil {
				t.Errorf("accepted %d-token fallback as the served round", depth)
			}
		}
	})
	t.Run("greedy budget preserves the EOG winner", func(t *testing.T) {
		var run runMetrics
		generation := testcheck.Must(run.generationOptions(options{Tokens: 4, Temperature: 0, TopK: 40}))(t)
		sampler := generation.Sampler
		if generation.StrataRound || generation.SpeculativeDecode || generation.OnDraftSpan != nil || !generation.ContinueAfterEOG ||
			generation.MaxNewTokens != 4 || !generation.DeviceGreedy || !sampler.IsRawGreedy() {
			t.Error("greedy benchmark cannot use device argmax")
		}
		id, err := sampler.Sample([]float32{10, 1, 0})
		if err != nil || id != 0 {
			t.Fatalf("greedy winner changed: id=%d error=%v", id, err)
		}
	})
	t.Run("explicit top-k is applied", func(t *testing.T) {
		sampler := testcheck.Must(benchmarkSampler(options{Temperature: 0.5, TopK: 1}))(t)
		logits := []float32{1, 0.9, 0.8}
		for range len(logits) {
			id, err := sampler.Sample(logits)
			if err != nil || id != 0 {
				t.Fatalf("top-k=1 selected a lower logit: id=%d error=%v", id, err)
			}
		}
	})
	t.Run("historical banned winner is a different protocol", func(t *testing.T) {
		legacy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0, TopK: 40,
			LogitBiases: []sampling.LogitBias{{Token: 0, Bias: sampling.BannedLogit()}}}))(t)
		id, err := legacy.Sample([]float32{10, 1, 0})
		if err != nil || id == 0 || legacy.IsRawGreedy() {
			t.Fatalf("legacy negative control changed: %d %v", id, err)
		}
	})
	t.Run("temperature scales probabilities and bounded top-k agrees", func(t *testing.T) {
		sampler := testcheck.Must(benchmarkSampler(options{Temperature: 0.5, TopK: 2}))(t)
		probabilities := testcheck.Must(sampler.SampleWithHistoryProbabilities([]float32{1, 0, -1}, nil, 3))(t)
		want := 1 / (1 + math.Exp(-2))
		if len(probabilities.Top) != 2 || probabilities.Top[0].ID != 0 || probabilities.Top[0].Probability != want {
			t.Fatalf("top-k/temperature probabilities = %+v, want highest=%g", probabilities.Top, want)
		}
		full, _ := benchmarkSampler(options{Temperature: 0.5, TopK: 2})
		bounded, _ := benchmarkSampler(options{Temperature: 0.5, TopK: 2})
		logits := []float32{1, 0, -1}
		for range len(logits) {
			a := testcheck.Must(full.Sample(logits))(t)
			b, err := bounded.SampleTopK([]int{0, 1}, logits[:2], len(logits), nil)
			if err != nil || a != b {
				t.Fatalf("bounded selection %d != full %d: %v", b, a, err)
			}
		}
		var run runMetrics
		generation, err := run.generationOptions(options{Temperature: 0.5, TopK: 2, Tokens: 4})
		if err != nil || generation.DeviceGreedy || !generation.ContinueAfterEOG {
			t.Fatalf("stochastic generation options = %+v %v", generation, err)
		}
	})
	t.Run("publication refuses unbound or incomplete protocols", func(t *testing.T) {
		valid := benchmarkResult{EndOfSequenceIgnored: true, SamplingProtocol: greedyBudgetProtocol, TokensPerSequence: 4, RequestedRuns: 1,
			Residency: recipe.ResidencyDeviceNative, RealizedResidency: recipe.RealizedDeviceNative,
			Prompt: "fixture", PromptSuite: []string{"fixture"}, WorkloadDigest: benchmarkWorkloadDigest([]string{"fixture"}),
			Runs: []runMetrics{{OutputTokens: 4, OutputDigests: []string{fixtureOutputDigest(4)}, PromptDigest: benchmarkPromptDigest("fixture"), HostLogitTokens: 1, DeviceSelectedTokens: 3, PromptTokens: 2, TotalMilliseconds: 10}}}
		bindFixtureBenchmarkIdentity(t, &valid, "0123456789abcdef0123456789abcdef01234567")
		testcheck.NoError(t, validateBenchmarkResult(valid))
		for name, mutate := range map[string]func(*benchmarkResult){
			"legacy unknown protocol":   func(r *benchmarkResult) { r.SamplingProtocol = "" },
			"legacy unknown residency":  func(r *benchmarkResult) { r.RealizedResidency = "" },
			"foreign residency":         func(r *benchmarkResult) { r.RealizedResidency = "foreign" },
			"different protocol":        func(r *benchmarkResult) { r.SamplingProtocol = topKBudgetProtocol },
			"undeclared stages":         func(r *benchmarkResult) { r.SamplerOrder = []sampling.SamplerStage{sampling.SamplerTopK} },
			"incomplete output":         func(r *benchmarkResult) { r.Runs[0].OutputTokens-- },
			"unobserved selection path": func(r *benchmarkResult) { r.Runs[0].DeviceSelectedTokens = 0 },
			"unrequested top-k path":    func(r *benchmarkResult) { r.Runs[0].DeviceSelectedTokens--; r.Runs[0].DeviceTopKTokens++ },
			"incomplete repeats":        func(r *benchmarkResult) { r.RequestedRuns++ },
			"EOG stopping":              func(r *benchmarkResult) { r.EndOfSequenceIgnored = false },
			"invalid temperature":       func(r *benchmarkResult) { r.Temperature = math.NaN() },
			"false batch budget":        func(r *benchmarkResult) { r.BatchSequences = 2 },
		} {
			t.Run(name, func(t *testing.T) {
				changed := valid
				changed.Runs = slices.Clone(valid.Runs)
				mutate(&changed)
				if _, _, _, err := benchmarkClaim(changed, "0123456789abcdef0123456789abcdef01234567", valid.ModelID); err == nil {
					t.Fatal("invalid claim accepted")
				}
			})
		}
	})
}
