package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// The served fixture's prompt, its output and the device memory it reports.
const (
	servedContext      = 32
	servedPromptTokens = 3
	servedOutput       = "ok"
	servedCurrentBytes = 1 << 20
	servedPeakBytes    = 3 << 20
	servedAllocations  = 7
)

// servedFixture is a loaded model off the device: it evaluates every prompt as
// servedPromptTokens tokens and answers servedOutput, taking time the clock can
// measure, and reports fixed device memory. Given a stall, it first waits that
// long before its prefill, and keeps the wait it took in stalled. Its context
// holds servedContext tokens, or context where given; its tokenizer reads a
// word as a token, and where context is given, so does its prefill.
type servedFixture struct {
	t       *testing.T
	prompts []string
	// through says, for each prompt, whether its generation continued past the end of generation.
	through []bool
	stall   time.Duration
	stalled time.Duration
	context uint32
	// fail, given, says for each request whether it fails, and with what, before it generates.
	fail func(ctx context.Context, prompt string) error
}

// ModelProperties reports the fixture's context.
func (fixture *servedFixture) ModelProperties() modelapi.ModelProperties {
	return modelapi.ModelProperties{ContextLength: cmp.Or(fixture.context, servedContext)}
}

// TokenizeSamplingText reads each word of text as a token.
func (*servedFixture) TokenizeSamplingText(text string) ([]tokenizer.TokenID, error) {
	return make([]tokenizer.TokenID, len(strings.Fields(text))), nil
}

// tick waits on the clock's own progress until its counter passes since, so
// a span the fixture takes is one the stopwatch can time, and returns it.
func tick(t *testing.T, since time.Duration) time.Duration {
	for {
		now := testcheck.Must(processmeasure.Counter())(t)
		if now > since {
			return now
		}
	}
}

// Generate answers servedOutput a piece per token after evaluating the prompt,
// each step taking a tick of the clock.
func (fixture *servedFixture) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	fixture.prompts = append(fixture.prompts, prompt)
	fixture.through = append(fixture.through, options.ContinueAfterEOG)
	if fixture.fail != nil {
		if err := fixture.fail(ctx, prompt); err != nil {
			return nil, "", err
		}
	}
	if fixture.stall > 0 {
		waited := tick(fixture.t, 0)
		fixture.stalled = tick(fixture.t, waited+fixture.stall) - waited
	}
	started := tick(fixture.t, 0)
	evaluated := tick(fixture.t, started)
	tokens := servedPromptTokens
	if fixture.context != 0 {
		tokens = len(strings.Fields(prompt))
	}
	options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: tokens, Duration: evaluated - started})
	tick(fixture.t, evaluated)
	ids := make([]tokenizer.TokenID, servedPromptTokens, servedPromptTokens+len(servedOutput))
	for index, piece := range strings.Split(servedOutput, "") {
		if err := options.OnToken(modelapi.TokenEvent{ID: tokenizer.TokenID(index), Piece: piece}); err != nil {
			return nil, "", err
		}
		ids = append(ids, tokenizer.TokenID(index))
	}
	return ids, servedOutput, nil
}

// DeviceMemoryStats reports the fixture's fixed device memory.
func (*servedFixture) DeviceMemoryStats() (devicestats.MemoryStats, error) {
	return devicestats.MemoryStats{CurrentBytes: servedCurrentBytes, PeakBytes: servedPeakBytes, Allocations: servedAllocations,
		ExpertBytes: servedCurrentBytes / 2, PeakWithoutFillingExperts: servedCurrentBytes}, nil
}

// Close releases nothing.
func (*servedFixture) Close() error { return nil }

func (*servedFixture) RuntimePolicy() modelrecipe.RuntimePolicy {
	policy, _, _ := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	return policy
}

// servingAttempts reads every serving attempt the store at directory holds,
// newest first.
func servingAttempts(t *testing.T, directory string) []runrecord.ServingObservation {
	t.Helper()
	reader := testcheck.Must(overgodb.OpenReadOnly(directory))(t)
	defer reader.Close()
	var observed []runrecord.ServingObservation
	if _, err := overgodb.VisitDecodedDocuments(t.Context(), reader, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema}},
		Order:     overgodb.DocumentNewestFirst,
	}, runrecord.ParseServingObservation, func(_ overgodb.DocumentView, observation runrecord.ServingObservation) error {
		observed = append(observed, observation)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return observed
}

// measuredFixture gives a store at directory in which the model file at path
// has an active inference recipe, and the loaded model that answers for it.
// The recipe is activated the way the library activates one, by an exact suite
// recorded and replayed, whose first case speaks the model's own alphabet. It
// returns the recipe and that first case, the request a measurement runs.
func measuredFixture(t *testing.T) (directory, path string, model *servedFixture, active artifact.ID, first evaluation.ExactCase) {
	t.Helper()
	return measuredFixtureHolding(t, 0)
}

// measuredFixtureHolding is measuredFixture whose model file ends in hole bytes no write filled: weights a reader of
// them pays for in its own reads wherever they are out of memory (fsatomictest.Evict).
func measuredFixtureHolding(t *testing.T, hole int64) (directory, path string, model *servedFixture, active artifact.ID, first evaluation.ExactCase) {
	t.Helper()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	directory = roots.Store
	path = filepath.Join(roots.Models, "hermetic.gguf")
	written := testcheck.Must(os.ReadFile(testutil.HermeticLlamaGGUF(t, servedContext)))(t)
	testcheck.NoError(t, os.WriteFile(path, written, 0o600))
	testcheck.NoError(t, os.Truncate(path, int64(len(written))+hole))
	candidate := testcheck.Must(prepareExactCandidate(ctx, store, path, modelintake.SessionOverride{}, recipe.ResidencyHybridNative))(t)
	cases := []evaluation.ExactCase{
		{Name: "dna", Prompt: "<dna>ATGGCG", Text: servedOutput, MaxTokens: len(servedOutput), PromptTokens: servedPromptTokens, GeneratedTokens: len(servedOutput)},
		{Name: "text", Prompt: "The capital of France is", Text: servedOutput, MaxTokens: len(servedOutput), PromptTokens: servedPromptTokens, GeneratedTokens: len(servedOutput)},
	}
	exact := testcheck.Must(evaluation.CompileExact(evaluation.ExactSuite{Schema: "test/v1", Source: "measured request", Cases: cases}))(t)
	environment := testcheck.Must(runrecord.CurrentEnvironment("cuda:0", "cuda"))(t)
	batch := testcheck.Must(environment.Batch("fixture/environment"))(t)
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		t.Fatal(err)
	}
	revision := strings.Repeat("a", 40)
	plan := testcheck.Must(evaluation.BindExact(exact, evaluation.ExactAuthorities{
		ModelDefinition: candidate.Resolved.Document.ID, RuntimeRecipe: candidate.Definition.ID, CodeCommit: revision,
		Environment: environment, Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident},
	}))(t)
	model = &servedFixture{t: t}
	report := testcheck.Must(evaluation.EvaluateExactSharded(ctx, store, model, exact, plan, nil))(t)
	verification := testcheck.Must(modelintake.PublishVerification(ctx, store, candidate.Definition, revision, time.Millisecond, testcheck.Must(runrecord.CurrentEnvironment("cuda:0", "cuda"))(t),
		fmt.Sprintf("contract=exact;plan=%s;report=%s;cases=%d", plan.Identity(), report, len(cases))))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(ctx, store, candidate.Definition, verification, recipe.EvidenceVerified, "recorded and replayed"))
	testcheck.NoError(t, store.Close())
	return directory, path, model, candidate.Definition.ID, cases[0]
}

// TestInferenceMeasurement holds a measurement to handing its parent every attempt it published, as the parent reads
// them (servingattempt.OutputEnvironment): the verified request's first, which loaded the model, then the longer
// prompt's and the warm request's, timed again on the model it loaded, in the order the store introduced them. A run
// measured beside other work sets aside what was handed off, and a measurement that handed off its first alone had left
// its longer prompts and warm requests live in the scorecard (SQA-739).
func TestInferenceMeasurement(t *testing.T) {
	t.Parallel()
	directory, path, model, _, first := measuredFixture(t)
	model.context = uint32(evaluation.PromptLengths[1] - 1)
	handoff := filepath.Join(t.TempDir(), "attempts.json")
	ctx := handingOffTo(t.Context(), handoff)
	_, attempts, err := measureInference(ctx, directory, path, func(context.Context) (servedModel, error) { return model, nil })
	testcheck.NoError(t, errors.Join(err, handoffAttempt(ctx, attempts)))
	observed := servingAttempts(t, directory)
	slices.Reverse(observed)
	published := make([]artifact.ID, len(observed))
	for index, observation := range observed {
		published[index] = observation.ID
		loaded := slices.ContainsFunc(observation.Phases, func(phase runrecord.PhaseMetric) bool { return phase.Phase == runrecord.PhaseLoad })
		if (observation.Resources.PeakHostBytes > 0) != loaded {
			t.Fatalf("attempt %d loaded %t and recorded host peak %d, want only the first request's process peak", index, loaded, observation.Resources.PeakHostBytes)
		}
		if loaded {
			want := testcheck.Must(artifact.JSONID(artifact.KindProfile, map[string]any{"Input": first.Prompt, "MaxTokens": first.MaxTokens}))(t)
			if observation.Resources.HostPeakRequest != want || !strings.Contains(observation.Resources.HostPeakMethod, processmeasure.SelfPeakMethod) {
				t.Fatalf("process peak lost the verified request or accounting: %+v", observation.Resources)
			}
		}
		if loaded != (index == 0) || observation.SessionReused == (index == 0) {
			t.Fatalf("attempt %d of %d loaded %t and reused its session %t; want the first alone loaded and every other timed again on it", index+1, len(observed), loaded, observation.SessionReused)
		}
	}
	var handed []artifact.ID
	if err := jsonfile.DecodeStrict(handoff, &handed); err != nil || len(published) != 3 || !slices.Equal(handed, published) {
		written, _ := os.ReadFile(handoff)
		t.Fatalf("the measurement handed off %s (%v); want every attempt it published, the verified request's first: %v", written, err, published)
	}
}

// TestInferenceMeasurementFillsTheServingCells holds one measurement of an
// active inference recipe to the observation the scorecard's serving cells
// read: the measurement runs the first case of the recipe's verification on
// the loaded model, and the attempt it records gives the row its first output,
// throughput, failure rate, load and peak device memory.
func TestInferenceMeasurementFillsTheServingCells(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	directory, path, model, active, first := measuredFixture(t)
	model.stall = time.Millisecond
	result, _, err := measureInference(ctx, directory, path, func(context.Context) (servedModel, error) {
		tick(t, tick(t, 0))
		return model, nil
	})
	if err != nil || result.Text != servedOutput || model.prompts[len(model.prompts)-1] != first.Prompt {
		t.Fatalf("measurement = %+v, %v after prompts %q; want the first verified case answered", result, err, model.prompts)
	}
	observed := servingAttempts(t, directory)
	if len(observed) == 1 && observed[0].Policy != model.RuntimePolicy().ID {
		t.Fatalf("the attempt ran under %v, and records %v", model.RuntimePolicy().ID, observed[0].Policy)
	}
	if len(observed) != 1 || observed[0].Recipe != active || observed[0].Outcome != runrecord.OutcomeSucceeded || observed[0].Usage.OutputTokens == 0 {
		t.Fatalf("serving attempts = %+v; want one succeeded attempt of the recipe with output tokens", observed)
	}
	// The scorecard's serving cells read these facts: the load and decode
	// phases, the prefill sample's elapsed time, and the peak device memory.
	phases := map[runrecord.Phase]uint64{}
	for _, phase := range observed[0].Phases {
		phases[phase.Phase] = phase.DurationNS
	}
	prefilled, peak := false, uint64(0)
	for _, sample := range observed[0].Hardware {
		if sample.DeviceExpertBytes != servedCurrentBytes/2 || sample.DevicePeakWithoutFillingExperts != servedCurrentBytes {
			t.Fatalf("attempt lost the expert allocation ledger: %+v", sample)
		}
		prefilled = prefilled || sample.Stage == runrecord.ServingHardwarePrefill && sample.ElapsedNS != 0
		peak = max(peak, sample.DevicePeakBytes)
	}
	if phases[runrecord.PhaseLoad] == 0 || phases[runrecord.PhaseDecode] == 0 || !prefilled || peak != servedPeakBytes {
		t.Fatalf("attempt phases %+v, prefill sampled %t, peak %d bytes; want timed load and decode, a prefill sample and %d bytes", observed[0].Phases, prefilled, peak, servedPeakBytes)
	}

	request := observed[0].MeasuredNS - phases[runrecord.PhaseLoad]
	if request < uint64(model.stalled) || phases[runrecord.PhaseDecode] > request-uint64(model.stalled) {
		t.Fatalf("decode %d ns of a %d ns request that waited %d ns before prefill", phases[runrecord.PhaseDecode], request, model.stalled)
	}
	// The attempt records its parts as a picture's does (served-parts): the turn generated and each device memory
	// sample, each with its processor time and bytes read where the platform reads them, and what none names, their
	// walls within the attempt's.
	_, measured, err := processmeasure.ReadUse()
	testcheck.NoError(t, err)
	named, walls := map[string]bool{}, time.Duration(0)
	for _, part := range observed[0].Stages {
		named[part.Name] = true
		walls += part.Wall
		if part.Name != unnamedPart && (part.Use != nil) != measured {
			t.Errorf("the part %s carries use %+v; want it where the platform measures it (%t)", part.Name, part.Use, measured)
		}
	}
	if !named["chat turn generated"] || !named["device memory sampled"] || !named[unnamedPart] || walls > time.Duration(observed[0].MeasuredNS) {
		t.Errorf("the attempt records the parts %+v; want the turn generated, the device memory sampled and what none names, within its %d ns", observed[0].Stages, observed[0].MeasuredNS)
	}
}

// TestInferenceMeasurementReadsLongerPrompts holds a measurement to the
// attempts the scorecard's longer-prompt first outputs read: after the
// verified request, the loaded model reads a fresh prompt of each length its
// context holds, sized by its own tokenizer, each read once unmeasured and
// then recorded under the recipe on another fresh prompt of its size, with the
// tokens it read and no load of its own; a length the context cannot hold is
// not asked for. Then it reads a warm request twice and records the
// second, an attempt that reused the session it had served, timed no load,
// sampled its prefill and decoded.
func TestInferenceMeasurementReadsLongerPrompts(t *testing.T) {
	t.Parallel()
	directory, path, model, active, _ := measuredFixture(t)
	read := evaluation.PromptLengths[0]
	verified := len(model.prompts)
	model.context = uint32(evaluation.PromptLengths[1] - 1)
	_, _, err := measureInference(t.Context(), directory, path, func(context.Context) (servedModel, error) { return model, nil })
	testcheck.NoError(t, err)
	observed := servingAttempts(t, directory)
	if len(observed) != 3 || len(model.prompts) != verified+5 {
		t.Fatalf("serving attempts = %+v after %d prompts; want the verified request's, one longer prompt's and the warm request's second reading", observed, len(model.prompts)-verified)
	}
	// The longer prompt's size is read once unmeasured before the measured prompt, each opened by its own line.
	warming, measuring := model.prompts[verified+1], model.prompts[verified+2]
	if !strings.HasPrefix(warming, fmt.Sprintf("[%s of %d tokens]", warmingOpening, read)) || !strings.HasPrefix(measuring, fmt.Sprintf("[%s of %d tokens]", measuredOpening, read)) {
		t.Fatalf("the longer prompt was read as %.40q then %.40q; want an unmeasured %d-token prompt, then a measured one", warming, measuring, read)
	}
	warm := observed[0]
	warmPrefilled := slices.ContainsFunc(warm.Hardware, func(sample runrecord.ServingHardwareSample) bool {
		return sample.Stage == runrecord.ServingHardwarePrefill && sample.ElapsedNS != 0
	})
	warmLoaded := slices.ContainsFunc(warm.Phases, func(phase runrecord.PhaseMetric) bool { return phase.Phase == runrecord.PhaseLoad })
	warmDecoded := slices.ContainsFunc(warm.Phases, func(phase runrecord.PhaseMetric) bool {
		return phase.Phase == runrecord.PhaseDecode && phase.DurationNS != 0
	})
	if !warm.SessionReused || warm.Recipe != active || warm.Outcome != runrecord.OutcomeSucceeded || !warmPrefilled || warmLoaded || !warmDecoded {
		t.Fatalf("warm attempt = %+v; want a succeeded attempt of the recipe that reused its session, sampled its prefill, decoded and timed no load", warm)
	}
	longer := observed[1]
	prefilled := slices.ContainsFunc(longer.Hardware, func(sample runrecord.ServingHardwareSample) bool {
		return sample.Stage == runrecord.ServingHardwarePrefill && sample.ElapsedNS != 0
	})
	loaded := slices.ContainsFunc(longer.Phases, func(phase runrecord.PhaseMetric) bool { return phase.Phase == runrecord.PhaseLoad })
	if longer.Recipe != active || longer.Outcome != runrecord.OutcomeSucceeded || longer.Usage.InputTokens != uint64(read) || !prefilled || loaded {
		t.Fatalf("longer attempt = %+v; want a succeeded attempt of the recipe that read %d tokens, sampled its prefill and timed no load", longer, read)
	}
}

// TestTheSpeedReadingsDecodeTheirWholeCount holds the measurement's speed readings to a whole decode: the verified
// request stops where the model ends its answer, as its verification did, while each longer prompt's two readings and
// the warm request's two continue past the end of generation to their token count, so a model that ends its answer at
// its first token is still timed decoding.
func TestTheSpeedReadingsDecodeTheirWholeCount(t *testing.T) {
	t.Parallel()
	directory, path, model, _, _ := measuredFixture(t)
	verified := len(model.prompts)
	model.context = uint32(evaluation.PromptLengths[1] - 1)
	_, _, err := measureInference(t.Context(), directory, path, func(context.Context) (servedModel, error) { return model, nil })
	testcheck.NoError(t, err)
	through := model.through[verified:]
	if want := []bool{false, true, true, true, true}; !slices.Equal(through, want) {
		t.Fatalf("the measurement's requests continued past the end as %v; want the verified request's to stop and the speed readings' to continue, %v", through, want)
	}
}
