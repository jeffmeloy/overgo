package inference

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/tokenizer"
)

// ContinuousGenerator: dynamic token-step scheduler.
type ContinuousGenerator struct {
	runner   *Runner
	batch    continuousBatchAPI
	options  modelapi.ContinuousGeneratorOptions
	ctx      context.Context
	cancel   context.CancelFunc
	submit   chan continuousGenerateRequest
	done     chan struct{}
	close    sync.Once
	closeErr error // published by closing done
}

type continuousBatchAPI interface {
	Step(context.Context, []SequenceBatchInput) ([]SequenceBatchOutput, error)
	Remove(context.Context, SequenceID) error
	ReleaseDevice(context.Context) (func(context.Context) error, error)
	Close() error
}

type continuousGreedyBatchAPI interface {
	StepGreedy(context.Context, []SequenceBatchInput) ([]SequenceBatchOutput, error)
}

type continuousTopKBatchAPI interface {
	StepTopK(context.Context, []SequenceBatchInput, uint32) ([]SequenceBatchOutput, error)
}

type continuousGenerateRequest struct {
	ctx      context.Context
	prompt   string
	options  modelapi.GenerateOptions
	response chan continuousGenerateResult
}

type continuousGenerateResult struct {
	ids  []tokenizer.TokenID
	text string
	err  error
}

type continuousGenerateState struct {
	id         SequenceID
	request    continuousGenerateRequest
	ids        []tokenizer.TokenID
	generated  strings.Builder
	topKIDs    []int
	topKLogits []float32
	index      int
	started    time.Duration
	evaluated  bool
}

// NewContinuousGenerator: fused device scheduler.
func (r *Runner) NewContinuousGenerator(
	options modelapi.ContinuousGeneratorOptions,
) (modelapi.Generator, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if options.MaxSequences <= 0 {
		return nil, errors.New("inference: maximum sequence count must be positive")
	}
	batch, err := r.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences:  options.MaxSequences,
		PackCellRows:  options.PackCellRows,
		Device:        true,
		ContextShift:  options.ContextShift,
		KeepTokens:    options.KeepTokens,
		DiscardTokens: options.DiscardTokens,
	})
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	generator := &ContinuousGenerator{
		runner: r, batch: batch, options: options,
		ctx: ctx, cancel: cancel,
		submit: make(chan continuousGenerateRequest, options.MaxSequences),
		done:   make(chan struct{}),
	}
	go generator.run()
	return generator, nil
}

// Generate: queued fused generation.
func (g *ContinuousGenerator) Generate(
	ctx context.Context,
	prompt string,
	options modelapi.GenerateOptions,
) ([]tokenizer.TokenID, string, error) {
	if g == nil || g.runner == nil {
		return nil, "", errors.New("inference: continuous generator is nil")
	}
	if err := g.validateOptions(options); err != nil {
		return nil, "", err
	}
	request := continuousGenerateRequest{
		ctx: ctx, prompt: prompt, options: options,
		response: make(chan continuousGenerateResult, 1),
	}
	select {
	case g.submit <- request:
	case <-ctx.Done():
		return nil, "", ctx.Err()
	case <-g.done:
		return nil, "", errors.New("inference: continuous generator is closed")
	}
	select {
	case result := <-request.response:
		return result.ids, result.text, result.err
	case <-ctx.Done():
		return nil, "", ctx.Err()
	case <-g.done:
		return nil, "", errors.New("inference: continuous generator is closed")
	}
}

func (g *ContinuousGenerator) validateOptions(options modelapi.GenerateOptions) error {
	if options.Lookup != nil || options.LoopCount != 0 || options.LoopCache != "" ||
		options.Control != nil || options.ProjectedInputs != nil || options.CachePrompt && !g.runner.continuousPromptCache() ||
		options.MinCacheReuse < 0 || !options.CachePrompt && options.MinCacheReuse != 0 ||
		options.LoRAConfigured || len(options.LoRA) > 0 || options.SpeculativeDecode ||
		g.runner.hasInvocationLoRA() ||
		options.KeepTokens != int(g.options.KeepTokens) ||
		options.DiscardTokens != g.options.DiscardTokens ||
		options.ContextShift != g.options.ContextShift {
		return errors.New("inference: request is incompatible with continuous generation plan")
	}
	return nil
}

func (r *Runner) hasInvocationLoRA() bool {
	for _, loaded := range r.loraAdapters {
		if loaded.adapter != nil && len(loaded.adapter.InvocationTokens) > 0 {
			return true
		}
	}
	return false
}

// ReleaseDevice gives back the card memory of the generator's batch and its runner (ContinuousBatch.ReleaseDevice),
// and answers the restore that loads its runner back once it has left the card, its batch taking its sequences' caches
// again as requests come; it is refused, answering none, while a request holds a sequence.
func (g *ContinuousGenerator) ReleaseDevice(ctx context.Context) (restore func(context.Context) error, err error) {
	if g == nil || g.batch == nil {
		return nil, errors.New("inference: continuous generator is nil")
	}
	return g.batch.ReleaseDevice(ctx)
}

// Close: stop scheduler and release active caches.
func (g *ContinuousGenerator) Close() error {
	if g == nil || g.cancel == nil || g.done == nil {
		return nil
	}
	g.close.Do(g.cancel)
	<-g.done
	return g.closeErr
}

func (g *ContinuousGenerator) run() {
	defer close(g.done)
	defer func() { g.closeErr = g.batch.Close() }()
	active := make(map[SequenceID]*continuousGenerateState)
	stateIDs := make([]SequenceID, 0, g.options.MaxSequences)
	inputs := make([]SequenceBatchInput, 0, g.options.MaxSequences)
	stepping := make([]*continuousGenerateState, 0, g.options.MaxSequences)
	var nextID SequenceID
	for {
		if len(active) == 0 {
			select {
			case <-g.ctx.Done():
				g.rejectQueued(g.ctx.Err())
				return
			case request := <-g.submit:
				nextID++
				g.admit(active, nextID, request)
			}
		}
		for len(active) < g.options.MaxSequences {
			select {
			case request := <-g.submit:
				nextID++
				g.admit(active, nextID, request)
			default:
				goto admitted
			}
		}
	admitted:
		if g.ctx.Err() != nil {
			for _, state := range active {
				g.finish(active, state, continuousGenerateResult{err: g.ctx.Err()})
			}
			g.rejectQueued(g.ctx.Err())
			return
		}
		stateIDs = sortedContinuousStateIDs(active, stateIDs[:0])
		inputs = inputs[:0]
		stepping = stepping[:0]
		for _, id := range stateIDs {
			state := active[id]
			if err := state.request.ctx.Err(); err != nil {
				g.finish(active, state, continuousGenerateResult{err: err})
				continue
			}
			input := SequenceBatchInput{ID: id, Tokens: state.ids}
			if state.evaluated {
				input.Tokens = state.ids[len(state.ids)-1:]
			} else {
				input.CachePrompt = state.request.options.CachePrompt
				input.MinCacheReuse = state.request.options.MinCacheReuse
			}
			inputs = append(inputs, input)
			stepping = append(stepping, state)
		}
		if len(inputs) == 0 {
			continue
		}
		greedyBatch, greedy := g.batch.(continuousGreedyBatchAPI)
		greedy = greedy && g.runner.deviceSelects() && g.runner.forwardProgram().DeviceBatchSelection() &&
			continuousStatesUseDeviceGreedy(stepping)
		topKBatch, bounded := g.batch.(continuousTopKBatchAPI)
		topK := 0
		if !greedy && bounded && g.runner.deviceSelects() {
			topK, bounded = continuousStatesUseDeviceTopK(stepping, int(g.runner.spec.VocabularySize))
		} else if !greedy {
			bounded = false
		}
		step := g.batch.Step
		if greedy {
			step = greedyBatch.StepGreedy
		} else if bounded {
			step = func(ctx context.Context, rows []SequenceBatchInput) ([]SequenceBatchOutput, error) {
				return topKBatch.StepTopK(ctx, rows, uint32(topK))
			}
		}
		outputs, err := g.stepRequests(inputs, stepping, step)
		if err != nil {
			// A failed step committed no rows. Give each surviving waiter
			// its own full read, independent of the reader and its cache.
			retry := len(inputs) > 1 && g.ctx.Err() == nil && slices.ContainsFunc(inputs, func(in SequenceBatchInput) bool { return in.CachePrompt })
			live := stepping[:0]
			outputs = nil
			for i, state := range stepping {
				cause := err
				if cancelled := state.request.ctx.Err(); cancelled != nil {
					cause = cancelled
				} else if retry {
					inputs[i].CachePrompt, inputs[i].MinCacheReuse = false, 0
					row, retryErr := step(g.ctx, inputs[i:i+1])
					if retryErr == nil {
						outputs = append(outputs, row...)
						live = append(live, state)
						continue
					}
					cause = errors.Join(err, retryErr)
				}
				g.finish(active, state, continuousGenerateResult{err: cause})
			}
			stepping = live
		}
		for index, output := range outputs {
			state := stepping[index]
			if !state.evaluated {
				state.evaluated = true
				if err := state.request.ctx.Err(); err != nil {
					g.finish(active, state, continuousGenerateResult{err: err})
					continue
				}
				if callback := state.request.options.OnPromptEvaluated; callback != nil {
					finished, err := processmeasure.Counter()
					if err != nil {
						g.finish(active, state, continuousGenerateResult{err: err})
						continue
					}
					callback(modelapi.PromptEvaluation{
						Tokens: len(state.ids), Cached: output.Cached, Duration: finished - state.started,
					})
				}
			}
			var result continuousGenerateResult
			var complete bool
			if forced, ok := state.request.options.ForcedReasoningToken(); ok {
				result, complete = g.acceptSampleEvent(state, modelapi.TokenEvent{ID: forced, Logits: output.Logits})
			} else if greedy {
				result, complete = g.acceptSampleEvent(state, modelapi.TokenEvent{ID: output.Token})
			} else if bounded {
				result, complete = g.sampleTopK(state, output.Candidates)
			} else {
				result, complete = g.sample(state, output.Logits)
			}
			if !complete {
				continue
			}
			g.finish(active, state, result)
		}
	}
}

// A cache reader's cancellation invalidates the pending shared read.
// Ordinary decode steps keep the scheduler's context as before.
func (g *ContinuousGenerator) stepRequests(inputs []SequenceBatchInput, states []*continuousGenerateState,
	step func(context.Context, []SequenceBatchInput) ([]SequenceBatchOutput, error),
) ([]SequenceBatchOutput, error) {
	ctx := g.ctx
	var cancel context.CancelFunc
	for i, input := range inputs {
		if input.CachePrompt {
			if cancel == nil {
				ctx, cancel = context.WithCancel(ctx)
				defer cancel()
			}
			defer context.AfterFunc(states[i].request.ctx, cancel)()
		}
	}
	return step(ctx, inputs)
}

func continuousStatesUseDeviceGreedy(states []*continuousGenerateState) bool {
	if len(states) == 0 {
		return false
	}
	for _, state := range states {
		options := state.request.options
		if !options.DeviceGreedy || options.PostSamplingProbabilities != 0 ||
			options.Sampler == nil || !options.Sampler.IsRawGreedy() {
			return false
		}
	}
	return true
}

func continuousStatesUseDeviceTopK(
	states []*continuousGenerateState,
	vocabulary int,
) (int, bool) {
	limit := 0
	for _, state := range states {
		candidateLimit := deviceTopK(state.request.options, vocabulary)
		if candidateLimit == 0 || limit != 0 && candidateLimit != limit {
			return 0, false
		}
		limit = candidateLimit
	}
	return limit, limit > 0
}

func (g *ContinuousGenerator) admit(
	active map[SequenceID]*continuousGenerateState,
	id SequenceID,
	request continuousGenerateRequest,
) {
	if err := request.ctx.Err(); err != nil {
		request.response <- continuousGenerateResult{err: err}
		return
	}
	options := request.options
	if err := normalizeGenerateOptions(&options, g.runner.runtimePolicy.Serving.Limits.StopSequences); err != nil {
		request.response <- continuousGenerateResult{err: err}
		return
	}
	if options.ReasoningBudget != 0 {
		if err := g.runner.prepareReasoning(&options); err != nil {
			request.response <- continuousGenerateResult{err: err}
			return
		}
	}
	request.options = options
	ids, err := g.runner.promptTokenIDs(request.prompt, options)
	if err != nil {
		request.response <- continuousGenerateResult{err: err}
		return
	}
	if options.MaxNewTokens == 0 {
		text, decodeErr := g.runner.vocab.Decode(ids, false)
		request.response <- continuousGenerateResult{ids: ids, text: text, err: decodeErr}
		return
	}
	started, err := processmeasure.Counter()
	if err != nil {
		request.response <- continuousGenerateResult{err: err}
		return
	}
	active[id] = &continuousGenerateState{
		id: id, request: request, ids: ids, started: started,
	}
}

func (g *ContinuousGenerator) sample(
	state *continuousGenerateState,
	logits []float32,
) (continuousGenerateResult, bool) {
	options := state.request.options
	event, err := sampleGenerationToken(logits, state.ids, options)
	if err != nil {
		return continuousGenerateResult{err: err}, true
	}
	return g.acceptSampleEvent(state, event)
}

func (g *ContinuousGenerator) sampleTopK(
	state *continuousGenerateState,
	candidates []LogitCandidate,
) (continuousGenerateResult, bool) {
	if cap(state.topKIDs) < len(candidates) {
		state.topKIDs = make([]int, len(candidates))
		state.topKLogits = make([]float32, len(candidates))
	} else {
		state.topKIDs = state.topKIDs[:len(candidates)]
		state.topKLogits = state.topKLogits[:len(candidates)]
	}
	for index, candidate := range candidates {
		state.topKIDs[index], state.topKLogits[index] = int(candidate.ID), candidate.Logit
	}
	next, err := state.request.options.Sampler.SampleTopK(
		state.topKIDs, state.topKLogits, int(g.runner.spec.VocabularySize), nil,
	)
	if err != nil {
		return continuousGenerateResult{err: err}, true
	}
	return g.acceptSampleEvent(state, modelapi.TokenEvent{ID: tokenizer.TokenID(next)})
}

func (g *ContinuousGenerator) acceptSampleEvent(
	state *continuousGenerateState,
	event modelapi.TokenEvent,
) (continuousGenerateResult, bool) {
	if err := state.request.ctx.Err(); err != nil {
		return continuousGenerateResult{err: err}, true
	}
	options := state.request.options
	event.Index = state.index
	state.ids = append(state.ids, event.ID)
	stop, deliverErr := g.runner.deliverGenerationToken(&event, options, &state.generated)
	if deliverErr != nil {
		return continuousGenerateResult{err: deliverErr}, true
	}
	state.index++
	complete := state.index >= options.MaxNewTokens || stop
	if !complete {
		return continuousGenerateResult{}, false
	}
	text, decodeErr := g.runner.vocab.Decode(state.ids, false)
	return continuousGenerateResult{ids: slices.Clone(state.ids), text: text, err: decodeErr}, true
}

func sortedContinuousStateIDs(
	active map[SequenceID]*continuousGenerateState,
	ids []SequenceID,
) []SequenceID {
	for id := range active {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

func (g *ContinuousGenerator) rejectQueued(err error) {
	for {
		select {
		case request := <-g.submit:
			request.response <- continuousGenerateResult{err: err}
		default:
			return
		}
	}
}

// A successful first step commits the sequence. Release it before replying,
// even when the request stopped waiting or the scheduler is shutting down.
func (g *ContinuousGenerator) finish(active map[SequenceID]*continuousGenerateState, state *continuousGenerateState, result continuousGenerateResult) {
	if state.evaluated {
		if err := g.batch.Remove(context.Background(), state.id); err != nil {
			result.err = errors.Join(result.err, err)
		}
	}
	delete(active, state.id)
	state.request.response <- result
}
