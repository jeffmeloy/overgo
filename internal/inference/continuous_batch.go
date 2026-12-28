package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// SequenceID: continuous-batch cache owner.
type SequenceID uint64

// ContinuousBatchOptions: cache and admission policy.
type ContinuousBatchOptions struct {
	// PackCellRows opts into shared attention pages for concurrent text rows.
	PackCellRows  bool
	MaxSequences  int
	Device        bool
	ContextShift  bool
	KeepTokens    uint32
	DiscardTokens int
}

// SequenceBatchInput: one sequence append.
type SequenceBatchInput struct {
	ID     SequenceID
	Tokens []tokenizer.TokenID
	// CachePrompt opts a fresh device text row into this batch's prompt
	// cache. MinCacheReuse is the fewest leading tokens it may reuse.
	CachePrompt   bool
	MinCacheReuse int
	// ForkFrom starts a new ID at a held device sequence's pre-step position.
	// Tokens continue that past. A lone Step input can omit them to hold
	// just the fork, returning its position and pages without a new row.
	ForkFrom *SequenceID
	// Embeddings take the place of their tokens' own rows; a device batch reads them.
	Embeddings []modelapi.EmbeddingOverride
}

// SequenceBatchOutput: one committed append result.
type SequenceBatchOutput struct {
	PackedCells bool // this step used a single cell attention graph
	Cached      int  // prompt tokens already read by another row or request
	ID          SequenceID
	Hidden      reference.Value
	Logits      []float32
	Candidates  []LogitCandidate
	Token       tokenizer.TokenID
	Tokens      uint32
	Position    uint32
	Pages       []SequenceCachePage
}

// LogitCandidate: bounded device sampling pair.
type LogitCandidate struct {
	ID    tokenizer.TokenID
	Logit float32
}

// SequenceCachePage: logical half-open cache page.
type SequenceCachePage struct {
	Start  uint32
	Tokens uint32
}

// ContinuousBatch: dynamic independent-sequence cache set.
type ContinuousBatch struct {
	runner      *Runner
	options     ContinuousBatchOptions
	operation   sync.Mutex
	mu          sync.Mutex
	sequences   map[SequenceID]*continuousSequence
	deferred    []*deviceKVCache
	cellSession *deviceDecodeSession
	prefix      *cachedPrompt
	cleanupErr  error
	closed      bool
}

type continuousSequence struct {
	host   *KVCache
	device *deviceKVCache
}

// NewContinuousBatch: dynamic sequence scheduler.
func (r *Runner) NewContinuousBatch(
	options ContinuousBatchOptions,
) (*ContinuousBatch, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if options.MaxSequences <= 0 {
		return nil, errors.New("inference: maximum sequence count must be positive")
	}
	if _, err := r.lockOpen(); err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	if options.Device && !r.hasPreloadedWeights() {
		return nil, errors.New("inference: device batch requires preloaded weights")
	}
	forward := r.forwardProgram()
	if options.Device && !forward.PersistentDeviceCache() {
		return nil, errors.New("inference: architecture does not support a retained device cache")
	}
	if !forward.ContinuousBatch() {
		return nil, errors.New("inference: architecture does not support continuous KV batching")
	}
	if options.PackCellRows && (!options.Device || r.cellLayers == nil || !forward.DeviceBatchSelection() || r.spec.NGram != nil || r.weights.PositionEmbedding != nil) {
		return nil, errors.New("inference: packed rows require a device batch with gated attention cells")
	}
	if options.PackCellRows {
		if window, _ := r.cellRingWindow(); window != 0 {
			return nil, errors.New("inference: packed rows require full attention pages")
		}
	}
	return &ContinuousBatch{
		runner:    r,
		options:   options,
		sequences: make(map[SequenceID]*continuousSequence),
	}, nil
}

// Step: transactional multi-sequence append.
func (b *ContinuousBatch) Step(
	ctx context.Context,
	inputs []SequenceBatchInput,
) ([]SequenceBatchOutput, error) {
	return b.step(ctx, inputs, deviceOutputLogits, 0)
}

// errCardSelectsExcluded refuses a step that selects on the card for a runner that excludes output tokens, which the
// selection would not see (deviceSelects): such a runner's batch steps whole rows.
var errCardSelectsExcluded = errors.New("inference: the runner excludes output tokens, which a selection on the card would not see")

// StepGreedy: device argmax with retained token feedback.
func (b *ContinuousBatch) StepGreedy(
	ctx context.Context,
	inputs []SequenceBatchInput,
) ([]SequenceBatchOutput, error) {
	return b.step(ctx, inputs, deviceOutputGreedy, 0)
}

// StepTopK: bounded device candidate transfer.
func (b *ContinuousBatch) StepTopK(
	ctx context.Context,
	inputs []SequenceBatchInput,
	topK uint32,
) ([]SequenceBatchOutput, error) {
	return b.step(ctx, inputs, deviceOutputTopK, topK)
}

// StepHidden appends to one sequence and answers its logits and, in Hidden, the appended rows after the output norm: what
// a decoder that follows the text model reads.
func (b *ContinuousBatch) StepHidden(ctx context.Context, input SequenceBatchInput) (SequenceBatchOutput, error) {
	outputs, err := b.stepPlanned(ctx, []SequenceBatchInput{input}, deviceOutputPlan{hidden: true})
	if err != nil {
		return SequenceBatchOutput{}, err
	}
	return outputs[0], nil
}

func (b *ContinuousBatch) step(
	ctx context.Context,
	inputs []SequenceBatchInput,
	mode deviceOutputMode,
	topK uint32,
) ([]SequenceBatchOutput, error) {
	if b == nil || b.runner == nil {
		return nil, errors.New("inference: continuous batch is nil")
	}
	if len(inputs) == 0 {
		return nil, errors.New("inference: continuous batch step is empty")
	}
	if mode != deviceOutputLogits && !b.runner.deviceSelects() {
		return nil, errCardSelectsExcluded
	}
	plan, err := compileDeviceOutputPlan(mode, topK, b.runner.spec.VocabularySize)
	if err != nil {
		return nil, err
	}
	return b.stepPlanned(ctx, inputs, plan)
}

func (b *ContinuousBatch) stepPlanned(ctx context.Context, inputs []SequenceBatchInput, plan deviceOutputPlan) ([]SequenceBatchOutput, error) {
	b.operation.Lock()
	defer b.operation.Unlock()
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return nil, errors.New("inference: continuous batch is closed")
	}
	seen := make(map[SequenceID]struct{}, len(inputs))
	newCount := len(b.sequences)
	for index, input := range inputs {
		if input.MinCacheReuse < 0 || !input.CachePrompt && input.MinCacheReuse != 0 ||
			input.CachePrompt && (!b.options.Device || !b.runner.continuousPromptCache() || b.sequences[input.ID] != nil ||
				input.ForkFrom != nil || len(input.Embeddings) != 0 || plan.hidden) {
			b.mu.Unlock()
			return nil, fmt.Errorf("inference: sequence %d requires a fresh device text prompt over full attention cells to cache", input.ID)
		}
		if input.ForkFrom != nil && (!b.options.Device || b.sequences[input.ID] != nil || b.sequences[*input.ForkFrom] == nil) {
			b.mu.Unlock()
			return nil, fmt.Errorf("inference: fork %d to %d requires an active device source and a new ID", *input.ForkFrom, input.ID)
		}
		if len(input.Tokens) == 0 && (input.ForkFrom == nil || len(inputs) != 1 || len(input.Embeddings) != 0 || plan != (deviceOutputPlan{})) {
			b.mu.Unlock()
			return nil, fmt.Errorf("inference: sequence %d token append is empty", index)
		}
		if len(input.Embeddings) != 0 && !b.options.Device {
			b.mu.Unlock()
			return nil, fmt.Errorf("inference: sequence %d brings embedding rows, which a device batch reads", index)
		}
		if _, duplicate := seen[input.ID]; duplicate {
			b.mu.Unlock()
			return nil, fmt.Errorf("inference: sequence ID %d is duplicated", input.ID)
		}
		seen[input.ID] = struct{}{}
		if _, exists := b.sequences[input.ID]; !exists {
			newCount++
		}
	}
	if newCount > b.options.MaxSequences {
		b.mu.Unlock()
		return nil, fmt.Errorf(
			"inference: continuous batch would contain %d sequences, maximum %d",
			newCount,
			b.options.MaxSequences,
		)
	}
	b.mu.Unlock()
	r, err := b.runner.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	if b.options.Device {
		return b.stepDeviceLocked(ctx, r, inputs, plan)
	}
	if !plan.is(deviceOutputLogits) {
		return nil, errors.New("inference: reduced device output requires a device batch")
	}
	candidates := make(map[SequenceID]*continuousSequence, len(inputs))
	outputs := make([]SequenceBatchOutput, len(inputs))
	for index, input := range inputs {
		current := b.sequences[input.ID]
		if current == nil {
			current = &continuousSequence{}
		}
		cache := current.host
		var err error
		cache, err = r.cacheForAppendKeeping(
			cache,
			len(input.Tokens),
			b.options.ContextShift,
			b.options.KeepTokens,
			b.options.DiscardTokens,
		)
		if err != nil {
			return nil, fmt.Errorf("inference: sequence %d: %w", input.ID, err)
		}
		hidden, next, err := r.forwardCachedLocked(ctx, input.Tokens, cache)
		if err != nil {
			return nil, fmt.Errorf("inference: sequence %d: %w", input.ID, err)
		}
		last := hidden.LastRowView()
		if len(last.Data) == 0 {
			return nil, fmt.Errorf("inference: sequence %d hidden state is incompatible", input.ID)
		}
		outputInfo := r.outputTensor()
		logits, err := r.logits(ctx, outputInfo, last.Data)
		if err != nil {
			return nil, fmt.Errorf("inference: sequence %d logits: %w", input.ID, err)
		}
		candidates[input.ID] = &continuousSequence{host: next}
		outputs[index] = SequenceBatchOutput{
			ID: input.ID, Hidden: hidden, Logits: logits, Tokens: next.Tokens,
			Position: next.Position,
			Pages:    sequencePages(next.Tokens, b.runner.program.Decode.Session),
		}
	}
	b.mu.Lock()
	for id, candidate := range candidates {
		if current := b.sequences[id]; current != nil && current.device != nil {
			b.deferCleanup(current.device, current.device.Release())
		}
		b.sequences[id] = candidate
	}
	b.mu.Unlock()
	return outputs, nil
}

func (b *ContinuousBatch) stepDeviceLocked(
	ctx context.Context,
	r heldRunner,
	inputs []SequenceBatchInput,
	plan deviceOutputPlan,
) ([]SequenceBatchOutput, error) {
	appends := make([]deviceBatchAppend, len(inputs))
	working := make([]*deviceKVCache, len(inputs))
	cachePrompt := false
	cleanupWorking := func() error {
		var errs []error
		for index, cache := range working {
			current := b.sequences[inputs[index].ID]
			if cache != nil && (current == nil || cache != current.device) {
				if err := b.releaseTemporary(cache); err != nil {
					errs = append(errs, err)
				}
			}
		}
		return errors.Join(errs...)
	}
	for index, input := range inputs {
		cachePrompt = cachePrompt || input.CachePrompt
		if input.ForkFrom != nil {
			fork, err := r.forkDeviceCache(ctx, b.sequences[*input.ForkFrom].device)
			if err != nil {
				return nil, errors.Join(err, cleanupWorking())
			}
			working[index] = fork
		} else if current := b.sequences[input.ID]; current != nil {
			working[index] = current.device
		}
		if working[index] != nil && b.options.ContextShift {
			shifted, err := r.compactDeviceCacheForAppend(
				ctx, working[index], len(input.Tokens), b.options.KeepTokens,
				b.options.DiscardTokens, true,
			)
			if err != nil {
				return nil, errors.Join(
					fmt.Errorf("inference: sequence %d: %w", input.ID, err),
					cleanupWorking(),
				)
			}
			if input.ForkFrom != nil && shifted != working[index] {
				// The source still holds the storage.
				b.deferCleanup(working[index], working[index].Release())
			}
			working[index] = shifted
		}
		appends[index] = deviceBatchAppend{
			Tokens: input.Tokens, Past: working[index],
		}
		if len(input.Embeddings) != 0 {
			if err := validateEmbeddingOverrides(len(input.Tokens), int(r.spec.EmbeddingLength), input.Embeddings); err != nil {
				return nil, errors.Join(err, cleanupWorking())
			}
			appends[index].Projected = &modelapi.ProjectedInputs{EmbeddingOverrides: input.Embeddings}
		}
	}
	// A fork without tokens is the step's only input. Commit its hold
	// directly. An append replaces any temporary holds with its outputs.
	next := working
	outputs := make([]SequenceBatchOutput, len(inputs))
	var cleanupErr error
	if len(inputs[0].Tokens) != 0 {
		var err error
		if cachePrompt {
			next, err = b.forwardPrompts(ctx, r, inputs, appends, plan, outputs)
		} else {
			var packed bool
			next, packed, err = b.forwardRows(ctx, r, appends, plan)
			// A retained prompt yields to a graph refused before execution.
			// A live branch still holds its own pages and recurrent outputs.
			var refused *executor.MemoryCapacityError
			if b.prefix != nil && errors.As(err, &refused) {
				b.dropPrefix()
				next, packed, err = b.forwardRows(ctx, r, appends, plan)
			}
			for i := range outputs {
				outputs[i].PackedCells = packed
			}
		}
		cleanupErr = cleanupWorking()
		if err != nil {
			return nil, errors.Join(err, cleanupErr)
		}
	}
	for index, cache := range next {
		input := inputs[index]
		outputs[index] = SequenceBatchOutput{
			PackedCells: outputs[index].PackedCells, Cached: outputs[index].Cached,
			ID: input.ID, Hidden: cache.SpanHidden, Logits: slices.Clone(cache.Logits), Candidates: slices.Clone(cache.Candidates), Token: cache.Selected,
			Tokens: cache.Tokens, Position: cache.Position,
			Pages: sequencePages(cache.Tokens, b.runner.program.Decode.Session),
		}
	}
	b.mu.Lock()
	b.cleanupErr = errors.Join(b.cleanupErr, cleanupErr)
	for index, input := range inputs {
		if current := b.sequences[input.ID]; current != nil && current.device != nil {
			b.deferCleanup(current.device, current.device.Release())
		}
		b.sequences[input.ID] = &continuousSequence{device: next[index]}
	}
	b.mu.Unlock()
	return outputs, nil
}

func (b *ContinuousBatch) releaseTemporary(cache *deviceKVCache) error {
	if err := cache.Release(); err != nil {
		b.mu.Lock()
		b.deferred = append(b.deferred, cache)
		b.mu.Unlock()
		return err
	}
	return nil
}

func (b *ContinuousBatch) forwardRows(ctx context.Context, r heldRunner, appends []deviceBatchAppend, plan deviceOutputPlan) ([]*deviceKVCache, bool, error) {
	if b.options.PackCellRows && len(appends) > 1 {
		if next, packed, err := b.forwardCellRows(ctx, r, appends, plan); packed || err != nil {
			return next, packed, err
		}
	}
	next, err := r.forwardDeviceCachedBatchLocked(ctx, appends, plan)
	return next, false, err
}

// Remove: releases one sequence cache.
func (b *ContinuousBatch) Remove(_ context.Context, id SequenceID) error {
	if b == nil {
		return errors.New("inference: continuous batch is nil")
	}
	b.operation.Lock()
	defer b.operation.Unlock()
	b.mu.Lock()
	sequence, ok := b.sequences[id]
	if !ok {
		b.mu.Unlock()
		return fmt.Errorf("inference: sequence ID %d is not active", id)
	}
	delete(b.sequences, id)
	if len(b.sequences) == 0 {
		b.cellSession = nil
	}
	b.mu.Unlock()
	// A park must not close the device between dropping the last row and
	// returning its hold on the prompt's pages and execution outputs.
	return b.releaseTemporary(sequence.device)
}

// errSequencesHeld refuses a release of a batch whose sequences hold caches on the card: their requests are running.
var errSequencesHeld = errors.New("inference: a continuous batch holds running sequences and cannot release the card")

// ReleaseDevice gives back the batch's card memory and its runner's (Runner.ReleaseDevice): the caches its removed
// sequences left. It is refused while a sequence is held, whose request still runs, and no step starts until it ends.
// Only its runner's release leaves the card and answers a restore; a refusal before it, a held sequence or a cache it
// could not give back, answers none and leaves the batch serving.
func (b *ContinuousBatch) ReleaseDevice(ctx context.Context) (restore func(context.Context) error, err error) {
	if b == nil || b.runner == nil {
		return nil, errors.New("inference: continuous batch is nil")
	}
	b.operation.Lock()
	defer b.operation.Unlock()
	b.mu.Lock()
	if len(b.sequences) != 0 {
		b.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", errSequencesHeld, len(b.sequences))
	}
	deferred := b.takeIdleCaches()
	b.mu.Unlock()
	failed := deferred[:0]
	var errs []error
	for _, cache := range deferred {
		if err := cache.Release(); err != nil {
			errs = append(errs, err)
			failed = append(failed, cache)
		}
	}
	if len(failed) != 0 {
		b.mu.Lock()
		b.deferred = append(b.deferred, failed...)
		b.mu.Unlock()
		return nil, errors.Join(errs...)
	}
	return b.runner.ReleaseDevice(ctx)
}

// Close: releases all sequence caches.
func (b *ContinuousBatch) Close() error {
	if b == nil {
		return nil
	}
	b.operation.Lock()
	b.mu.Lock()
	if b.closed && len(b.sequences) == 0 && len(b.deferred) == 0 {
		b.mu.Unlock()
		b.operation.Unlock()
		return nil
	}
	b.closed = true
	errs := []error{b.cleanupErr}
	b.cleanupErr = nil
	deferred := b.takeIdleCaches()
	sequences := b.sequences
	b.sequences = make(map[SequenceID]*continuousSequence)
	b.cellSession = nil
	b.mu.Unlock()
	b.operation.Unlock()
	remaining := deferred[:0]
	for _, cache := range deferred {
		if err := cache.Release(); err != nil {
			errs = append(errs, err)
			remaining = append(remaining, cache)
		}
	}
	for _, sequence := range sequences {
		if sequence.device != nil {
			if err := sequence.device.Release(); err != nil {
				errs = append(errs, err)
				remaining = append(remaining, sequence.device)
				continue
			}
		}
	}
	if len(remaining) > 0 {
		b.mu.Lock()
		b.deferred = append(b.deferred, remaining...)
		b.mu.Unlock()
	}
	return errors.Join(errs...)
}

func (b *ContinuousBatch) takeIdleCaches() []*deviceKVCache {
	caches := b.deferred
	b.deferred = nil
	if b.prefix != nil {
		caches = append(caches, b.prefix.Device)
		b.prefix = nil
	}
	return caches
}

func (b *ContinuousBatch) deferCleanup(cache *deviceKVCache, err error) {
	if err == nil {
		return
	}
	b.cleanupErr = errors.Join(b.cleanupErr, err)
	b.deferred = append(b.deferred, cache)
}

func sequencePages(tokens uint32, session recipe.SessionPolicy) []SequenceCachePage {
	pageTokens := cachePageTokens(tokens, session)
	if pageTokens == 0 {
		return nil
	}
	pageCount := (uint64(tokens) + uint64(pageTokens) - 1) / uint64(pageTokens)
	pages := make([]SequenceCachePage, 0, int(pageCount))
	for start := uint32(0); start < tokens; start += pageTokens {
		count := min(pageTokens, tokens-start)
		pages = append(pages, SequenceCachePage{Start: start, Tokens: count})
	}
	return pages
}
