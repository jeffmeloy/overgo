package main

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/strataspec"
	"overgo/internal/tokenizer"
)

const (
	greedyBudgetProtocol = "greedy/continue-after-eog/v1"
	topKBudgetProtocol   = "top-k-temperature/continue-after-eog/v1"
)

// The served suffix/MTP control has six rows, one for the pending token.
// An attached hyper draft or a model's own NextN head declares a shorter span.
type strataControl struct {
	DraftID        artifact.ID        `json:"draft_id"`
	MaxDraftTokens int                `json:"max_draft_tokens"`
	Lookup         *lookupCalibration `json:"lookup,omitempty"`
}

func (s strataControl) matches(residency recipe.RealizedResidency) bool {
	want := 5
	if s.Lookup != nil {
		want = strataspec.LookupWindow - 1
	}
	return residency == recipe.RealizedExpertOffloaded && s.MaxDraftTokens == want
}

// Calibration includes graph setup. Only the final pass supplies window costs.
// The benchmark carries the profile with the model, pack and device identity.
type lookupCalibration struct {
	CardExperts uint64                   `json:"card_experts,omitzero"`
	Prompts     string                   `json:"workload_digest"`
	Profile     strataspec.LookupProfile `json:"profile"`
	Duration    time.Duration            `json:"duration_ns"`
}

func (c lookupCalibration) valid() bool {
	if !artifact.ValidHexDigest(c.Prompts) || c.Duration <= 0 {
		return false
	}
	for w := 1; w <= strataspec.LookupWindow; w++ {
		if c.Profile.Rounds[w] <= 0 || c.Profile.Elapsed[w] <= 0 {
			return false
		}
	}
	for _, bucket := range c.Profile.Runs {
		for _, count := range bucket {
			if count > 0 {
				return true
			}
		}
	}
	return false
}

type lookupRunner interface {
	DeviceMemory(context.Context) (devicestats.DeviceMemory, error)
	Generate(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error)
}

func lookupExperts(ctx context.Context, r lookupRunner) (uint64, error) {
	memory, err := r.DeviceMemory(ctx)
	if err != nil {
		return 0, err
	}
	if memory.Experts == nil || memory.Experts.CardExperts == 0 {
		return 0, errors.New("benchmark: missing device experts for lookup calibration")
	}
	return memory.Experts.CardExperts, nil
}

func (c *lookupCalibration) calibrate(ctx context.Context, r lookupRunner, opts options, measured []string) error {
	*c = lookupCalibration{}
	prompts, err := benchmarkPrompts(options{PromptSuite: opts.LookupCalibration})
	if err != nil {
		return err
	}
	for _, p := range prompts {
		if slices.Contains(measured, p) {
			return errors.New("benchmark: calibration and measurement share a prompt")
		}
	}
	begin := time.Now()
	var warm []string
	profile, fixed, err := strataspec.Calibrate(func() (uint64, error) {
		return lookupExperts(ctx, r)
	}, func(probe *strataspec.LookupTrial, measure bool) error {
		picks := make([]string, len(prompts))
		for i, p := range prompts {
			var metrics runMetrics
			gen, err := metrics.generationOptions(opts)
			if err != nil {
				return err
			}
			gen.Lookup = probe
			ids, _, err := r.Generate(ctx, p, gen)
			if err != nil {
				return err
			}
			digest := newTokenDigest()
			for _, id := range ids {
				digest.add(id)
			}
			picks[i] = digest.sum()
		}
		if !measure {
			warm = picks
		} else if !slices.Equal(warm, picks) {
			return errors.New("benchmark: calibration changed token choices")
		}
		return nil
	})
	if err != nil {
		return err
	}
	candidate := lookupCalibration{CardExperts: fixed, Prompts: benchmarkWorkloadDigest(prompts), Profile: profile, Duration: time.Since(begin)}
	if !candidate.valid() {
		return errors.New("benchmark: calibration needs successful measurements at all widths and at least one complete lookup offer")
	}
	*c = candidate
	return nil
}

// OnDraftSpan reports nonempty proposals from either source, even when
// none of their tokens are accepted. It does not identify the source.
type draftCounts struct {
	Spans    int `json:"spans"`
	Wide     int `json:"wide_spans,omitempty"`
	Drafted  int `json:"drafted_tokens"`
	Accepted int `json:"accepted_tokens"`
}

func (d *draftCounts) observe(drafted, accepted int) {
	d.Spans++
	if drafted > 5 {
		d.Wide++
	}
	d.Drafted += drafted
	d.Accepted += accepted
}

func benchmarkProtocol(temperature float64) string {
	if temperature == 0 {
		return greedyBudgetProtocol
	}
	return topKBudgetProtocol
}

func benchmarkSamplingConfig(options options) sampling.Config {
	config := sampling.Config{Temperature: float32(options.Temperature), TopK: options.TopK}
	if options.Temperature > 0 {
		config.Samplers = []sampling.SamplerStage{sampling.SamplerTopK, sampling.SamplerTemperature}
	}
	return config
}

func benchmarkSampler(options options) (*sampling.Sampler, error) {
	return sampling.New(benchmarkSamplingConfig(options))
}

func (m *runMetrics) generationOptions(options options) (modelapi.GenerateOptions, error) {
	sampler, err := benchmarkSampler(options)
	if err != nil {
		return modelapi.GenerateOptions{}, err
	}
	generation := modelapi.GenerateOptions{MaxNewTokens: options.Tokens, Sampler: sampler,
		ContinueAfterEOG: true, DeviceGreedy: sampler.IsRawGreedy(),
		SpeculativeDecode: options.Speculative, ContextShift: options.ContextShift, CachePrompt: options.CachePrompt,
	}
	if options.Draft != "" {
		m.Drafts = &draftCounts{}
		generation.StrataRound = true
		generation.OnDraftSpan = m.Drafts.observe
	}
	return generation, nil
}

// validateBenchmarkResult refuses to publish a legacy or incomplete measurement
// as the new protocol. Stored historical documents keep their original bytes.
func validateBenchmarkResult(result benchmarkResult) error {
	if !result.ModelID.Valid() || result.ModelID.Kind() != artifact.KindModel ||
		!result.RecipeID.Valid() || result.RecipeID.Kind() != artifact.KindRecipe ||
		result.TokenizerContainer != result.ModelID || !result.EnvironmentID.Valid() ||
		result.EnvironmentID.Kind() != artifact.KindEvidence {
		return errors.New("benchmark: model, recipe, tokenizer or environment identity is unbound")
	}
	environment := result.Environment
	environment.ID = result.EnvironmentID
	if err := environment.ValidateIdentity(); err != nil {
		return err
	}
	if result.Environment.Device != result.Device.UUID || !artifact.ValidHexDigest(result.ModuleDigest) ||
		!artifact.ValidHexDigest(result.OptionsDigest) ||
		(len(result.CodeCommit) != 40 && len(result.CodeCommit) != 64) || !validHex(result.CodeCommit) {
		return errors.New("benchmark: exact device, code or module identity is unbound")
	}
	for _, adapter := range result.AdapterIDs {
		if !adapter.Valid() || adapter.Kind() != artifact.KindAdapter {
			return errors.New("benchmark: adapter identity is unbound")
		}
	}
	round := result.StrataRound
	if round != nil && (round.Lookup != nil && (result.CachePrompt || !round.Lookup.valid()) || !round.matches(result.RealizedResidency) || round.DraftID.Kind() != artifact.KindDraft ||
		!result.Speculative || result.ContextShift || result.BatchSequences != 0 || result.Temperature != 0 || len(result.AdapterIDs) != 0) {
		return errors.New("benchmark: incompatible served Strata round")
	}
	optionsDigest, err := benchmarkOptionsDigest(benchmarkResultConfiguration(result), round)
	if err != nil || result.OptionsDigest != optionsDigest {
		return errors.Join(err, errors.New("benchmark: options digest differs from measured configuration"))
	}
	if result.Residency == "" || !result.Residency.Valid() || !result.RealizedResidency.Valid() {
		return errors.New("benchmark: requested or realized residency is unbound")
	}
	opts := options{Temperature: result.Temperature, TopK: result.TopK}
	if _, err := benchmarkSampler(opts); err != nil {
		return err
	}
	if !result.EndOfSequenceIgnored || result.SamplingProtocol != benchmarkProtocol(result.Temperature) ||
		!slices.Equal(result.SamplerOrder, benchmarkSamplingConfig(opts).Samplers) {
		return errors.New("benchmark: sampling protocol is absent or differs from the measured configuration")
	}
	if len(result.PromptSuite) == 0 || result.Prompt != result.PromptSuite[0] ||
		result.WorkloadDigest != benchmarkWorkloadDigest(result.PromptSuite) {
		return errors.New("benchmark: prompt suite or workload digest is unbound")
	}
	if slices.Contains(result.PromptSuite, "") {
		return errors.New("benchmark: empty prompt in suite")
	}
	if result.TokensPerSequence < minBenchmarkTokens || result.TokensPerSequence > maxBenchmarkTokens ||
		result.RequestedRuns < minBenchmarkRuns || result.RequestedRuns > maxBenchmarkRuns || len(result.Runs) != result.RequestedRuns ||
		result.RequestedWarmup < minBenchmarkWarmup || result.RequestedWarmup > maxBenchmarkWarmup || len(result.WarmupRuns) != result.RequestedWarmup ||
		result.BatchSequences < 0 || result.BatchSequences > maxBenchmarkSequences {
		return errors.New("benchmark: incomplete declared run or token denominator")
	}
	if result.DeviceTopK && (result.BatchSequences == 0 || result.Temperature == 0 || result.TopK == 0) ||
		result.BatchSequences > 0 && (result.CachePrompt || result.Speculative) {
		return errors.New("benchmark: unsupported execution configuration")
	}
	expected := result.TokensPerSequence
	if result.BatchSequences > 0 {
		expected *= result.BatchSequences
	}
	validateRun := func(run runMetrics, index int) error {
		sequences := 1
		if result.BatchSequences > 0 {
			sequences = result.BatchSequences
		}
		if run.Run != index || run.PromptDigest != runPromptDigest(result.PromptSuite, index, sequences) ||
			len(run.OutputDigests) != sequences {
			return fmt.Errorf("benchmark: run %d lacks exact prompt or sequence identity", index)
		}
		for _, digest := range run.OutputDigests {
			if len(digest) != 64 {
				return fmt.Errorf("benchmark: run %d has invalid token digest", index)
			}
			if _, err := hex.DecodeString(digest); err != nil {
				return fmt.Errorf("benchmark: run %d has invalid token digest: %w", index, err)
			}
		}
		if run.PromptTokens <= 0 || run.OutputTokens != expected || run.HostLogitTokens < 0 ||
			run.DeviceSelectedTokens < 0 || run.DeviceTopKTokens < 0 ||
			run.HostLogitTokens+run.DeviceSelectedTokens+run.DeviceTopKTokens != run.OutputTokens {
			return fmt.Errorf("benchmark: run %d has incomplete output or selection-path evidence", index)
		}
		if d := run.Drafts; (d != nil) != (round != nil) || d != nil && (run.DeviceSelectedTokens != expected ||
			d.Spans < 0 || d.Wide < 0 || d.Wide > d.Spans || round.Lookup == nil && d.Wide != 0 || d.Drafted < d.Spans+5*d.Wide || d.Drafted > (d.Spans-d.Wide)*5+d.Wide*round.MaxDraftTokens ||
			d.Accepted < 0 || d.Accepted > d.Drafted || d.Spans+d.Accepted > expected) {
			return fmt.Errorf("benchmark: run %d has inconsistent Strata draft counts or selection path", index)
		}
		if run.TotalMilliseconds <= 0 || math.IsNaN(run.TotalMilliseconds) || math.IsInf(run.TotalMilliseconds, 0) ||
			run.TTFTMilliseconds < 0 || run.TTFTMilliseconds > run.TotalMilliseconds {
			return fmt.Errorf("benchmark: run %d has invalid timing", index)
		}
		if result.Temperature > 0 && run.DeviceSelectedTokens != 0 ||
			!result.DeviceTopK && run.DeviceTopKTokens != 0 ||
			result.DeviceTopK && run.DeviceTopKTokens != expected {
			return fmt.Errorf("benchmark: run %d selection path differs from its sampling configuration", index)
		}
		return nil
	}
	for index, run := range result.WarmupRuns {
		if err := validateRun(run, -(index + 1)); err != nil {
			return err
		}
	}
	for index, run := range result.Runs {
		if err := validateRun(run, index); err != nil {
			return err
		}
	}
	return nil
}
