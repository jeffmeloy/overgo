package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sort"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/clioptions"
	"overgo/internal/devicestats"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modelcli"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
	"overgo/internal/tokenizer"
)

// The failure codes a measured inference attempt records: its model did not
// load, or its request did not generate.
const (
	loadFailed       = "load_failed"
	generationFailed = "generation_failed"
)

// servedModel is what one measured request needs of a loaded model.
type servedModel interface {
	modelapi.Generator
	DeviceMemoryStats() (devicestats.MemoryStats, error)
	ModelProperties() modelapi.ModelProperties
	TokenizeSamplingText(string) ([]tokenizer.TokenID, error)
	RuntimePolicy() modelrecipe.RuntimePolicy
	Close() error
}

// measureRunner measures the model at path on the runner its active recipe
// resolves, as every serving command opens it, with the draft its active
// speculation recipe binds, as the server opens it, and prints the request's
// result. Asked for the journey, it prints where a first request's time goes
// and records nothing (journeyInference). It hands its parent what it published (handoffAttempt).
func measureRunner(ctx context.Context, repository, path string, journey bool) error {
	open := func(ctx context.Context) (servedModel, error) {
		runner, err := modelcli.OpenServedRunner(ctx, repository, path, inference.OpenOptions{})
		if err != nil {
			return nil, err
		}
		return runner, nil
	}
	if journey {
		return journeyInference(ctx, repository, path, open, os.Stdout)
	}
	result, attempts, err := measureInference(ctx, repository, path, open)
	if err = errors.Join(err, handoffAttempt(ctx, attempts)); err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(result)
}

// measuredRequest finds, for the model at path, its identity, its active
// inference recipe and the requests that recipe's verification ran, in its
// order and at least one. A measurement runs the first.
func measuredRequest(ctx context.Context, repository, path string) (model, active artifact.ID, requests []evaluation.ExactCase, err error) {
	inventory, active, requests, err := measuredInventory(ctx, repository, path)
	return inventory.Manifest.ID, active, requests, err
}

// measuredInventory is measuredRequest with the model's inventory in place of its identity: the files its load reads.
func measuredInventory(ctx context.Context, repository, path string) (inventory modelartifact.Inventory, active artifact.ID, requests []evaluation.ExactCase, err error) {
	reader, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return inventory, active, requests, err
	}
	defer func() { err = errors.Join(err, reader.Close()) }()
	inventory, err = taskModelInventory(ctx, reader, path, recipe.TaskInference)
	if err != nil {
		return inventory, active, requests, err
	}
	active, requests, err = verifiedCase(ctx, reader, inventory.Manifest.ID)
	return inventory, active, requests, err
}

// journeyInference prints where the time of a first request goes on the model
// at path, several ways, and records nothing: a first load in this process
// and the measured request on it, a second load in this process, the same
// request again on a model that has served it, and, where the recipe's
// verification ran a second request, that other request on a model that has
// served the first. Each way prints the parts of its load that name
// themselves, and how long after the request began its prompt was evaluated
// and its first token came. The load of a way that serves a request first
// holds that request, so only the request line of such a way is a reading.
func journeyInference(ctx context.Context, repository, path string, open func(context.Context) (servedModel, error), said io.Writer) error {
	_, _, requests, err := measuredRequest(ctx, repository, path)
	if err != nil {
		return err
	}
	request := requests[0]
	served := func(ctx context.Context) (servedModel, error) {
		model, err := open(ctx)
		if err != nil {
			return nil, err
		}
		if _, err := evaluation.Record(ctx, model, request.Name, request.Prompt, request.MaxTokens); err != nil {
			return nil, errors.Join(err, model.Close())
		}
		return model, nil
	}
	type way struct {
		name    string
		open    func(context.Context) (servedModel, error)
		request evaluation.ExactCase
	}
	ways := []way{
		{"a first load in this process", open, request}, {"a second load in this process", open, request},
		{"the same request again on a loaded model", served, request},
	}
	if len(requests) > 1 {
		ways = append(ways, way{"another request on a loaded model", served, requests[1]})
	}
	for _, way := range ways {
		fmt.Fprintf(said, "recipe: %s\n", way.name)
		if _, _, err := observeInference(ctx, way.open, way.request, said, nil); err != nil {
			return err
		}
	}
	return nil
}

// measureInference runs the active inference recipe of the model at path once,
// on the first request its verification ran, and records the run as the
// serving attempt the scorecard reads; open loads the model. On the model it
// loaded it then reads a fresh prompt of each of evaluation.PromptLengths its
// context holds, each recorded as an attempt of its own (observeLengths). The
// store is written only once the model is closed, so the writer never spans
// model execution. Where the load's time went, and when the first token came,
// goes beside the result on the other stream. It returns every attempt it
// published, the measured request's first and then the rest in the order
// published, so a run measured beside other work sets all of them aside: the
// longer prompts and the warm request are read on the same loaded model, beside
// the same work (SQA-739).
func measureInference(ctx context.Context, repository, path string, open func(context.Context) (servedModel, error)) (evaluation.ExactResult, []artifact.ID, error) {
	inventory, active, requests, err := measuredInventory(ctx, repository, path)
	if err == nil {
		err = clioptions.Ready()
	}
	var cache runrecord.LoadCache
	if err == nil {
		// The load starts from its files dropped from the page cache, wherever an earlier cell left them.
		cache, err = droppedLoad(inventory)
	}
	if err != nil {
		return evaluation.ExactResult{}, nil, err
	}
	model := inventory.Manifest.ID
	var lengths []runrecord.ServingObservation
	var policy modelrecipe.RuntimePolicy
	// A failed preparation is published with the readings before it, after the model closes, and fails the run.
	var prepared error
	observation, result, cause := observeInference(ctx, open, requests[0], os.Stderr, func(loaded servedModel) {
		policy = loaded.RuntimePolicy()
		lengths, prepared = observeLengths(ctx, loaded, os.Stderr)
		if ctx.Err() == nil {
			warm, warmErr := observeWarm(ctx, loaded, os.Stderr)
			lengths, prepared = append(lengths, warm...), errors.Join(prepared, warmErr)
		}
		// Keep the historical word-list timings on their original requests.
		// Each rendered family has its own warm series and its own handoff.
		if model, ok := loaded.(benchmarkrecord.FamilyModel); ok && model.ModelProperties().ChatTemplate != "" && ctx.Err() == nil && prepared == nil {
			mix, err := evaluation.MeasureFamilyMix(ctx, repository, model, os.Stderr)
			lengths, prepared = append(lengths, mix...), err
		}
	})
	cause = errors.Join(cause, prepared)
	// The first attempt timed the load; the others ran on the model it loaded.
	observation.LoadCache = cache
	store, err := overgodb.Open(repository)
	if err != nil {
		return result, nil, errors.Join(cause, err)
	}
	var recorded []artifact.ID
	for _, attempt := range append([]runrecord.ServingObservation{observation}, lengths...) {
		attempt.Model, attempt.Recipe = model, active
		if policy.ID.Valid() {
			cause = errors.Join(cause, modelrecipe.BindServingPolicy(context.WithoutCancel(ctx), store, &attempt, policy))
		}
		published, recordErr := servingattempt.Record(context.WithoutCancel(ctx), store, attempt)
		if published.ID.Valid() {
			recorded = append(recorded, published.ID)
		}
		cause = errors.Join(cause, recordErr)
	}
	return result, recorded, errors.Join(cause, store.Close())
}

// lengthTokens is how many tokens a longer prompt's request generates:
// Strata's for its fresh prompts, enough for a first token and a decode.
const lengthTokens = 24

// The openings of a longer prompt's two readings: the unmeasured one that readies the model for its size, and the
// measured one. Each names its size, so neither begins as the other did and a prefix cache gives none of it.
const (
	warmingOpening  = "warm-up prompt"
	measuredOpening = "prompt"
)

// observeLengths reads, on a model loaded and served once, a fresh prompt of
// each of evaluation.PromptLengths that its context holds with its answer,
// and returns each as a serving attempt with no load of its own: its first
// output is the model's prompt processing at that size, warm. Each size is
// read first unmeasured, so what a model readies once for a size is not in
// its reading. A prompt is Strata's word list sized by the model's own
// tokenizer, opened by a line that names its size and reading, so no prompt
// begins as another did and a prefix cache gives none of it. A length the
// model cannot read is said and left out; a request that fails is a failed
// attempt. An unmeasured reading that fails is kept as the failed attempt it
// was, its size's measured reading is not taken, and the failure is returned
// (SQA-335); one cancelled ends the readings.
func observeLengths(ctx context.Context, model servedModel, said io.Writer) ([]runrecord.ServingObservation, error) {
	var observed []runrecord.ServingObservation
	var failed error
	context := int(model.ModelProperties().ContextLength)
	for _, length := range evaluation.PromptLengths {
		if context != 0 && length+lengthTokens > context {
			fmt.Fprintf(said, "recipe: no %d-token prompt: the context holds %d tokens\n", length, context)
			continue
		}
		warming, err := lengthPrompt(model, length, warmingOpening)
		var prompt string
		if err == nil {
			prompt, err = lengthPrompt(model, length, measuredOpening)
		}
		if err != nil {
			fmt.Fprintf(said, "recipe: no %d-token prompt: %v\n", length, err)
			continue
		}
		fmt.Fprintf(said, "recipe: a fresh %d-token prompt, read once unmeasured and then measured on another\n", length)
		warm, _, warmErr := observeRequest(ctx, throughEnd{model}, evaluation.ExactCase{Name: fmt.Sprintf("warm-up-%d", length), Prompt: warming, MaxTokens: lengthTokens}, io.Discard)
		if warmErr != nil {
			fmt.Fprintf(said, "recipe: the unmeasured %d-token prompt failed, so its reading is not taken: %v\n", length, warmErr)
			observed, failed = append(observed, warm), errors.Join(failed, fmt.Errorf("recipe: the unmeasured %d-token prompt: %w", length, warmErr))
			if warm.Outcome == runrecord.OutcomeCancelled {
				return observed, failed
			}
			continue
		}
		observation, _, err := observeRequest(ctx, throughEnd{model}, evaluation.ExactCase{Name: fmt.Sprintf("prompt-%d", length), Prompt: prompt, MaxTokens: lengthTokens}, said)
		if err != nil {
			fmt.Fprintf(said, "recipe: the %d-token prompt failed: %v\n", length, err)
		}
		// A reading whose size was read once before is timed again on the loaded model, which the scorecard's
		// longer-prompt cells read alone.
		observation.SessionReused = true
		observed = append(observed, observation)
	}
	return observed, failed
}

// throughEnd is a loaded model whose generation continues past its end of
// generation to the request's token count, as the Strata benchmark's runs do:
// a speed reading times a whole decode, where a model that ends its answer at
// its first token would time one token (MiniCPM5-1B's and Qwen2.5-0.5B's warm
// readings of one token read 8,969 and 13,055 tok/s).
type throughEnd struct{ servedModel }

// Generate generates through the request's token count.
func (model throughEnd) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	options.ContinueAfterEOG = true
	return model.servedModel.Generate(ctx, prompt, options)
}

// warmPromptTokens and warmTokens size the request a loaded model is timed on
// again: a word list it reads once and then, its state cached, as a follow-up,
// generating enough tokens that their rate is the decode's and not its start's
// (Qwen3.8-27B's verified answer, three tokens, read 26 tok/s drafted where its
// 128-token requests decode at 48.6).
const (
	warmPromptTokens = 256
	warmTokens       = benchmarkrecord.FamilyTokens
)

// observeWarm runs, on a model loaded and served, a request of warmTokens on a
// word list of warmPromptTokens twice, and returns the second as a serving
// attempt that reused the session: its first output is a follow-up's, its
// prompt read through the cache the first left, and its rate the warm decode's.
// The first readies the decode's graphs and records nothing. A prompt the model
// cannot build is said and no attempt returned; a request that fails is a
// failed attempt. Both generate their whole warmTokens (throughEnd). A first
// request that fails is kept as the failed attempt it was, the second is not
// made, and the failure is returned (SQA-335).
func observeWarm(ctx context.Context, model servedModel, said io.Writer) ([]runrecord.ServingObservation, error) {
	if context := int(model.ModelProperties().ContextLength); context != 0 && warmPromptTokens+warmTokens > context {
		fmt.Fprintf(said, "recipe: no warm request: the context holds %d tokens\n", context)
		return nil, nil
	}
	prompt, err := lengthPrompt(model, warmPromptTokens, measuredOpening)
	if err != nil {
		fmt.Fprintf(said, "recipe: no warm request: %v\n", err)
		return nil, nil
	}
	request := evaluation.ExactCase{Name: "warm", Prompt: prompt, MaxTokens: warmTokens}
	fmt.Fprintf(said, "recipe: a request of %d tokens, then the same again on the loaded model\n", warmTokens)
	if first, _, err := observeRequest(ctx, throughEnd{model}, request, io.Discard); err != nil {
		fmt.Fprintf(said, "recipe: the first warm request failed, so the warm reading is not taken: %v\n", err)
		return []runrecord.ServingObservation{first}, fmt.Errorf("recipe: the first warm request: %w", err)
	}
	observation, _, err := observeRequest(ctx, throughEnd{model}, request, said)
	if err != nil {
		fmt.Fprintf(said, "recipe: the warm request failed: %v\n", err)
	}
	observation.SessionReused = true
	return []runrecord.ServingObservation{observation}, nil
}

// lengthPrompt is the longest of Strata's word lists, opened by a line naming
// the reading and length, that the model's tokenizer reads as no more than
// length tokens.
func lengthPrompt(model servedModel, length int, opening string) (string, error) {
	prompt := func(words int) string {
		return fmt.Sprintf("[%s of %d tokens]\n%s", opening, length, evaluation.WordList(words))
	}
	// The most words a prompt may hold: the fewest whose one word more is past length. Every word is
	// at least a token, so length words with their opening are more than length tokens.
	var failed error
	words := sort.Search(length, func(words int) bool {
		ids, err := model.TokenizeSamplingText(prompt(words + 1))
		failed = cmp.Or(failed, err)
		return err != nil || len(ids) > length
	})
	switch {
	case failed != nil:
		return "", failed
	case words == 0:
		return "", fmt.Errorf("a word with its opening is more than %d tokens", length)
	}
	return prompt(words), nil
}

// verifiedCase finds the requests an active inference recipe's verification
// ran: the cases of the exact suite its activation's gate replayed, in order,
// which a DNA model's verification states in its own alphabet.
func verifiedCase(ctx context.Context, store *overgodb.Store, model artifact.ID) (active artifact.ID, requests []evaluation.ExactCase, err error) {
	activation, found, err := modelrecipe.ActiveRecord(ctx, store, model, recipe.TaskInference)
	if err != nil || !found {
		return active, nil, cmp.Or(err, fmt.Errorf("recipe: %s has no active inference recipe", model))
	}
	verified := activation.Verified
	// A gate records at least one step, its candidate execution first.
	planID, _ := exactEvidence(verified.Gate.Steps[0].Evidence)
	if !planID.Valid() {
		// A protocol acceptance names the exact plan it recorded on its candidate.
		planID = protocolEvidencePlan(verified.Gate.Steps[0].Evidence)
	}
	content, err := artifact.RequireTypedContent(ctx, store, planID)
	if err != nil {
		return active, nil, fmt.Errorf("recipe: the verification of %s names no exact plan; verify it again with -input: %w", model, err)
	}
	plan, err := evaluation.ParsePlan(content.Data)
	if err != nil {
		return active, nil, err
	}
	dataset, err := artifact.RequireTypedContent(ctx, store, plan.Dataset())
	if err != nil {
		return active, nil, err
	}
	var cases []evaluation.ExactCase
	if err := json.Unmarshal(dataset.Data, &cases); err != nil || len(cases) == 0 {
		return active, nil, errors.Join(err, fmt.Errorf("recipe: the exact suite %s holds no case", plan.Dataset()))
	}
	return activation.Definition.ID, cases, nil
}

// observeInference loads the model and runs the request on it the way its
// verification ran it, and returns the attempt as a serving observation: the
// load, prefill and decode it timed, the tokens it read and gave, and device
// memory at the start, the prefill and the finish, timed from the request's
// start as the server times a page's. It also returns the request's result
// and the failure the attempt met: a model that did not load or a request
// that did not generate is a failed attempt. A span the clock could not time
// is left out. Where the request was served, then, if given, reads more of
// the loaded model before it is closed.
//
// It writes to said where the load's time went, by the parts of the load that
// name themselves, and when the request's prompt was evaluated, when device
// memory was sampled for it, which is the time the scorecard reads as first
// output, and when its first token came, each from the request's start.
func observeInference(ctx context.Context, open func(context.Context) (servedModel, error), request evaluation.ExactCase, said io.Writer, then func(servedModel)) (runrecord.ServingObservation, evaluation.ExactResult, error) {
	started := time.Now().UnixNano()
	var walls processmeasure.Walls
	clock := processmeasure.NewStopwatch()
	staged, stages := processmeasure.WithStages(ctx)
	model, err := open(staged)
	load := walls.Elapsed(clock)
	fmt.Fprintf(said, "recipe: the load took %.3f s\n", time.Duration(load).Seconds())
	if _, reportErr := stages.Report(said, time.Duration(load)); reportErr != nil {
		fmt.Fprintf(said, "recipe: its parts are no division of it: %v\n", reportErr)
	}
	observation := runrecord.ServingObservation{Version: artifact.InitialDocumentVersion, Task: recipe.TaskInference, Outcome: runrecord.OutcomeFailed, Failure: loadFailed}
	var result evaluation.ExactResult
	released := error(nil)
	if err == nil {
		// The request is read on the load's ledger (served-parts): the attempt records the load's parts and the
		// turn's, each with its wall, processor time and bytes read, as a picture's or a clip's attempt does, where it
		// had recorded none and printed the load's alone.
		observation, result, err = observeRequest(staged, model, request, said)
		if err == nil && then != nil {
			if peakErr := observation.Resources.SampleHostPeak(request.Prompt, request.MaxTokens); peakErr != nil {
				fmt.Fprintf(said, "recipe: peak host memory unavailable: %v\n", peakErr)
			}
			then(model)
		}
		released = model.Close()
	}
	observation.StartedUnixNS, observation.MeasuredNS = started, load+observation.MeasuredNS
	var unstaged error
	if observation.Stages, unstaged = stagedParts(stages, time.Duration(observation.MeasuredNS)); unstaged != nil {
		observation.Lost = append(observation.Lost, unstaged.Error())
	}
	if observation.MeasuredNS > load {
		fmt.Fprintf(said, "recipe: the load and the request took %.3f s\n", time.Duration(observation.MeasuredNS).Seconds())
		if _, reportErr := stages.Report(said, time.Duration(observation.MeasuredNS)); reportErr != nil {
			fmt.Fprintf(said, "recipe: their parts are no division of them: %v\n", reportErr)
		}
	}
	if load != 0 {
		observation.Phases = append([]runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: load}}, observation.Phases...)
	}
	// A model that served its request but did not release is no failed
	// attempt; its release failure is still the command's.
	return observation, result, errors.Join(err, released)
}

// observeRequest runs the request on a loaded model and returns it as a
// serving attempt with no load: its prefill and decode, the tokens it read
// and gave, and device memory at its start, prefill and finish, each timed
// from the request's start. A request that did not generate is a failed
// attempt.
func observeRequest(ctx context.Context, model servedModel, request evaluation.ExactCase, said io.Writer) (runrecord.ServingObservation, evaluation.ExactResult, error) {
	observation := runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(),
	}
	generation := &observedGeneration{servedModel: model, clock: processmeasure.NewStopwatch()}
	generation.sample(ctx, runrecord.ServingHardwareStart)
	generating := processmeasure.Stage(ctx, "chat turn generated")
	result, err := evaluation.Record(ctx, generation, request.Name, request.Prompt, request.MaxTokens)
	generating()
	generation.sample(ctx, runrecord.ServingHardwareFinish)
	total := generation.walls.Elapsed(generation.clock)
	fmt.Fprintf(said, "recipe: from the request's start, the prompt was evaluated at %s, device memory was sampled at %s and the first token came at %s\n",
		time.Duration(generation.evaluated), time.Duration(generation.sampled), time.Duration(generation.first))
	switch {
	case err != nil && ctx.Err() != nil:
		// A request its caller stopped is cancelled, not failed.
		observation.Outcome = runrecord.OutcomeCancelled
	case err != nil:
		observation.Outcome, observation.Failure = runrecord.OutcomeFailed, generationFailed
	}
	prefill := min(generation.prefill, total)
	// Decode runs from the moment the prompt was evaluated, so what the request
	// did before its prefill (the memory sample, tokenizing, a wait) counts in
	// first output alone and never in decode; a prompt never evaluated leaves
	// decode the request past its prefill.
	decode := total - min(cmp.Or(generation.evaluated, prefill), total)
	observation.MeasuredNS, observation.Hardware = total, generation.samples
	// An attempt that lost a sample holds none, so no reader takes a peak lower than the one it held, as the server's.
	if len(generation.lost) != 0 {
		observation.Hardware, observation.Lost = nil, append(observation.Lost, generation.lost...)
	}
	observation.Usage.InputTokens, observation.Usage.CachedTokens = generation.tokens, min(generation.cached, generation.tokens)
	observation.Usage.OutputTokens = uint64(max(result.GeneratedTokens, 0))
	observation.Phases = slices.DeleteFunc([]runrecord.PhaseMetric{
		{Phase: runrecord.PhasePrefill, DurationNS: prefill}, {Phase: runrecord.PhaseDecode, DurationNS: decode},
	}, func(phase runrecord.PhaseMetric) bool { return phase.DurationNS == 0 })
	return observation, result, err
}

// observedGeneration is a loaded model whose generation reports what the
// server's per-request observation reads: the prefill it waited for, and
// device memory sampled at the stages of the request. It also keeps three
// moments of the request, each from its start: when the prompt was evaluated,
// when device memory had been sampled for it, and when the first token was
// emitted, and how many tokens its prompt was read as and a prompt cache
// answered of them. A zero is a moment the request did not reach.
type observedGeneration struct {
	servedModel
	clock                     processmeasure.Stopwatch
	walls                     processmeasure.Walls
	prefill                   uint64
	evaluated, sampled, first uint64
	tokens, cached            uint64
	samples                   []runrecord.ServingHardwareSample
	// lost names each stage the device gave no reading of (runrecord.ServingObservation.Lost).
	lost []string
}

// Generate runs the model, timing its prefill and sampling device memory when
// the prompt is evaluated, and keeps the moment its first token is emitted.
// The token callback is wrapped only where the caller gave one: a generation
// with none takes another path through the model.
func (generation *observedGeneration) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	evaluated := options.OnPromptEvaluated
	options.OnPromptEvaluated = func(prompted modelapi.PromptEvaluation) {
		generation.prefill += uint64(max(prompted.Duration, 0))
		if generation.evaluated == 0 {
			generation.tokens = uint64(max(prompted.Tokens, 0))
			generation.cached = uint64(max(prompted.Cached, 0))
			generation.evaluated = generation.walls.Elapsed(generation.clock)
		}
		generation.sample(ctx, runrecord.ServingHardwarePrefill)
		if generation.sampled == 0 {
			generation.sampled = generation.walls.Elapsed(generation.clock)
		}
		if evaluated != nil {
			evaluated(prompted)
		}
	}
	if emitted := options.OnToken; emitted != nil {
		options.OnToken = func(event modelapi.TokenEvent) error {
			if generation.first == 0 {
				generation.first = generation.walls.Elapsed(generation.clock)
			}
			return emitted(event)
		}
	}
	return generation.servedModel.Generate(ctx, prompt, options)
}

// sample records device memory at one stage of the request, the prefill once.
// A model whose weights stay on the host records none, and a stage the device
// gave no reading of is lost, named, as the server's are.
func (generation *observedGeneration) sample(ctx context.Context, stage runrecord.ServingHardwareStage) {
	if slices.ContainsFunc(generation.samples, func(sample runrecord.ServingHardwareSample) bool { return sample.Stage == stage }) {
		return
	}
	defer processmeasure.Stage(ctx, "device memory sampled")()
	stats, err := generation.DeviceMemoryStats()
	if errors.Is(err, devicestats.ErrNoDeviceWorker) {
		return
	}
	if err != nil {
		generation.lost = append(generation.lost, fmt.Sprintf("the %s hardware sample, which the device did not give: %v", stage, err))
		return
	}
	generation.samples = append(generation.samples, runrecord.SampleServingMemory(stage, generation.walls.Elapsed(generation.clock), stats))
}
