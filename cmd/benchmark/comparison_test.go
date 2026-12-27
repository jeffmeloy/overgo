package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/benchmarkrecord/sequencebatch"
	"overgo/internal/inference"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestBenchmarkResultTokenDigest(t *testing.T) {
	digest := newTokenDigest()
	for _, id := range []int32{1, -2, 7} {
		digest.add(tokenizer.TokenID(id))
	}
	expected := append([]byte(tokenDigestDomain),
		1, 0, 0, 0, 254, 255, 255, 255, 7, 0, 0, 0)
	sum := sha256.Sum256(expected)
	if got, want := digest.sum(), hex.EncodeToString(sum[:]); got != want || digest.count != 3 {
		t.Fatalf("token digest = %s count=%d, want %s count=3", got, digest.count, want)
	}
	reversed := newTokenDigest()
	for _, id := range []int32{7, -2, 1} {
		reversed.add(tokenizer.TokenID(id))
	}
	if reversed.sum() == digest.sum() {
		t.Fatal("token order did not change digest")
	}
	first := newTokenDigest()
	first.add(1)
	second := newTokenDigest()
	second.add(2)
	if first.sum() == second.sum() {
		t.Fatal("sequence digests collapsed")
	}
}

func TestPromptSuiteRotation(t *testing.T) {
	path := filepath.Join(t.TempDir(), "suite.json")
	testcheck.NoError(t, os.WriteFile(path, []byte(`["cold","repeat","rotate"]`), 0o644))
	opts := testcheck.Must(parseOptions([]string{"-prompt-suite", path, "-runs", "5", "model.gguf"}))(t)
	prompts := testcheck.Must(benchmarkPrompts(opts))(t)
	want := []string{"cold", "repeat", "rotate", "cold", "repeat"}
	for index, expected := range want {
		if got := prompts[benchmarkPromptIndex(index, len(prompts))]; got != expected {
			t.Fatalf("run %d prompt = %q, want %q", index, got, expected)
		}
	}
	if benchmarkPromptIndex(-1, len(prompts)) != 0 {
		t.Fatal("warmup did not use the first prompt")
	}
	if benchmarkWorkloadDigest(prompts) == benchmarkWorkloadDigest([]string{"rotate", "repeat", "cold"}) {
		t.Fatal("workload identity ignores prompt order")
	}
	for _, invalid := range []string{`[]`, `["ok",""]`, `{"prompt":"wrong type"}`} {
		testcheck.NoError(t, os.WriteFile(path, []byte(invalid), 0o644))
		if _, err := benchmarkPrompts(opts); err == nil {
			t.Fatalf("accepted invalid suite %s", invalid)
		}
	}
}

func TestPairedComparison(t *testing.T) {
	baseline, candidate := pairedFixture(t)
	first := []string{"baseline", "candidate", "baseline"}
	comparison := testcheck.Must(compareBenchmarkResults(baseline, candidate, "cache_prompt", first))(t)
	if !comparison.ID.Valid() || comparison.Outcome != "all-pairs-faster" || comparison.MedianDeltaMilliseconds != -10 || comparison.CacheUpperBound {
		t.Fatalf("paired comparison = %+v", comparison)
	}
	if len(comparison.Pairs) != 3 || len(comparison.Warmups) != 2 || comparison.Pairs[1].First != "candidate" {
		t.Fatalf("raw paired observations absent: %+v", comparison)
	}
	for name, change := range map[string]func(*benchmarkResult){
		"model":     func(r *benchmarkResult) { r.ModelID = baseline.RecipeID },
		"residency": func(r *benchmarkResult) { r.RealizedResidency = recipe.RealizedHostCache },
		"output":    func(r *benchmarkResult) { r.Runs[1].OutputDigests[0] = benchmarkPromptDigest("wrong token") },
		"workload":  func(r *benchmarkResult) { r.PromptSuite[1] = "different" },
	} {
		t.Run(name, func(t *testing.T) {
			changed := candidate
			changed.Runs = slices.Clone(candidate.Runs)
			for index := range changed.Runs {
				changed.Runs[index].OutputDigests = slices.Clone(changed.Runs[index].OutputDigests)
			}
			changed.PromptSuite = slices.Clone(candidate.PromptSuite)
			change(&changed)
			if _, err := compareBenchmarkResults(baseline, changed, "cache_prompt", first); err == nil {
				t.Fatal("incomparable result accepted")
			}
		})
	}
	if _, err := compareBenchmarkResults(baseline, candidate, "cache_prompt", []string{"candidate", "baseline", "candidate"}); err == nil || !strings.Contains(err.Error(), "pair") {
		t.Fatalf("non-interleaved order accepted: %v", err)
	}
}

func pairedFixture(t *testing.T) (benchmarkResult, benchmarkResult) {
	t.Helper()
	prompts := []string{"first", "second"}
	baseline := benchmarkResult{
		Residency: recipe.ResidencyDeviceNative, RealizedResidency: recipe.RealizedDeviceNative,
		EndOfSequenceIgnored: true, SamplingProtocol: greedyBudgetProtocol,
		Prompt: prompts[0], PromptSuite: prompts, WorkloadDigest: benchmarkWorkloadDigest(prompts),
		TokensPerSequence: 4, RequestedRuns: 3, RequestedWarmup: 1,
		WarmupRuns: []runMetrics{{Run: -1, PromptDigest: benchmarkPromptDigest(prompts[0]), OutputDigests: []string{fixtureOutputDigest(4)},
			PromptTokens: 2, OutputTokens: 4, HostLogitTokens: 4, TotalMilliseconds: 40}},
	}
	baseline.Runs = make([]runMetrics, 3)
	for index := range baseline.Runs {
		baseline.Runs[index] = runMetrics{Run: index, PromptDigest: benchmarkPromptDigest(prompts[index%len(prompts)]),
			OutputDigests: []string{fixtureOutputDigest(4)}, PromptTokens: 2, OutputTokens: 4,
			HostLogitTokens: 4, TotalMilliseconds: float64(100 + 10*index), TTFTMilliseconds: 10}
	}
	bindFixtureBenchmarkIdentity(t, &baseline, "0123456789abcdef0123456789abcdef01234567")
	candidate := baseline
	candidate.PromptSuite = slices.Clone(baseline.PromptSuite)
	candidate.WarmupRuns = slices.Clone(baseline.WarmupRuns)
	candidate.Runs = slices.Clone(baseline.Runs)
	candidate.CachePrompt = true
	for index := range candidate.Runs {
		candidate.Runs[index].TotalMilliseconds -= 10
	}
	candidate.OptionsDigest = testcheck.Must(benchmarkOptionsDigest(options{Tokens: 4, Runs: 3, Warmup: 1, CachePrompt: true}, nil))(t)
	return baseline, candidate
}

func TestBatchPromptSequences(t *testing.T) {
	result, _ := pairedFixture(t)
	result.BatchSequences = 2
	result.PromptSuite = append(result.PromptSuite, "third")
	result.WorkloadDigest = benchmarkWorkloadDigest(result.PromptSuite)
	bindFixtureBenchmarkIdentity(t, &result, result.CodeCommit)
	for i, pair := range [][]string{{"first", "second"}, {"first", "second"}, {"third", "first"}, {"second", "third"}} {
		run := &result.WarmupRuns[0]
		if i > 0 {
			run = &result.Runs[i-1]
		}
		run.PromptDigest = benchmarkWorkloadDigest(pair)
		run.OutputDigests = append(run.OutputDigests, fixtureOutputDigest(4))
		run.OutputTokens *= 2
		run.HostLogitTokens *= 2
		if got := batchPrompts(result.PromptSuite, run.Run, 2); !slices.Equal(got, pair) {
			t.Fatalf("run %d: %v, want %v", run.Run, got, pair)
		}
	}
	testcheck.NoError(t, validateBenchmarkResult(result))
	result.Runs[1].PromptDigest = benchmarkPromptDigest("second")
	if validateBenchmarkResult(result) == nil {
		t.Fatal("a single prompt stood for a distinct pair")
	}

	// Fail the middle append on the second turn, after every row has
	// committed once. The surviving sequence keeps its original ID.
	bad := errors.New("append refused")
	step := func(_ context.Context, inputs []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error) {
		var out []inference.SequenceBatchOutput
		for _, in := range inputs {
			if in.ID == 2 && in.Tokens[0] == 21 {
				return nil, bad
			}
			out = append(out, inference.SequenceBatchOutput{ID: in.ID, Token: in.Tokens[len(in.Tokens)-1] + 1})
		}
		return out, nil
	}
	var got [3][]tokenizer.TokenID
	record := func(_ int, out inference.SequenceBatchOutput) (tokenizer.TokenID, error) {
		got[out.ID-1] = append(got[out.ID-1], out.Token)
		return out.Token, nil
	}
	err := sequencebatch.Run(t.Context(), [][]tokenizer.TokenID{{10}, {20}, {1, 30}}, 3, step, record, func() error { return nil })
	if !errors.Is(err, bad) || !slices.Equal(got[0], []tokenizer.TokenID{11, 12, 13}) || !slices.Equal(got[1], []tokenizer.TokenID{21}) || !slices.Equal(got[2], []tokenizer.TokenID{31, 32, 33}) {
		t.Fatalf("sequences %v, error %v", got, err)
	}
}
