package inference

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modeldevice"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

type deviceKVCache struct {
	owner         *deviceCacheOwner
	storage       *deviceCacheStorage
	session       *deviceDecodeSession
	sessionBranch int
	Keys          []executor.DeviceValue
	Values        []executor.DeviceValue
	States        []deviceLayerStates
	Pages         []deviceKVPage
	Tokens        uint32
	Position      uint32
	Logits        []float32
	Candidates    []LogitCandidate
	Selection     executor.DeviceValue
	Selected      tokenizer.TokenID
	// SpanSelected holds the per-position greedy selections of a
	// span append — one token per consumed position, the MTP verify
	// batch's output.
	SpanSelected []tokenizer.TokenID
	// SpanLogits holds the per-position logits of a sampled verify span, one row a consumed position, which the request
	// draws its rows from.
	SpanLogits [][]float32
	// SpanCandidates holds each row's top-K candidates in SpanLogits' place, for a sampler that cuts to the top K first.
	SpanCandidates [][]LogitCandidate
	// SpanHidden holds the pre-output-norm hidden rows of a span
	// append, one column per consumed position — the trunk states the
	// NextN draft head seeds from. A hidden plan's are its append's rows after that norm.
	SpanHidden reference.Value
	// spanSlot holds the outputs a speculating runner's span wrote outside the token caches; nil => the pool holds them.
	spanSlot *spanSlot
	// ngramHistory is the lexical history the step that made the cache fed, which its state holds on the card; nil => only the card holds it.
	ngramHistory []float32
	// checkpoints are a verify span's cache after its pending tokens and after each prefix of its drafts, one of which a
	// window that keeps fewer tokens than it read keeps; none without them.
	checkpoints []*deviceCacheCheckpoint
}

type deviceCacheStorage struct {
	mu        sync.Mutex
	refs      int
	releasing bool
	// through bounds every live reader after an admitted in-place append or fork.
	// An unclassified retain clears the bound. Release can only shorten it.
	through uint32
	buffer  *executor.DeviceBuffer
	keys    []executor.DeviceValue
	values  []executor.DeviceValue
	states  []deviceLayerStates
	// qsa is the sequence's QSA cells, a QSA runner's token-aligned storage (qsa_cells.go); nil elsewhere.
	qsa *qsaCells
	// cells is the sequence's attention cells, an attention cell runner's token-aligned storage (attention_cells.go);
	// nil elsewhere.
	cells *attentionCells
}

func (s *deviceCacheStorage) retain() bool {
	return s.retainThrough(0)
}

func (s *deviceCacheStorage) retainThrough(end uint32) bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.retainLocked(end)
}

func (s *deviceCacheStorage) retainLocked(end uint32) bool {
	if s.refs <= 0 || s.releasing {
		return false
	}
	s.refs++
	s.through = end
	return true
}

// forkDeviceCache shares only token-aligned views backed by storage. Fixed
// state and a step's selection may belong to its output owner or a span slot.
// The batch appends into new views and always copies on a context shift.
func (r heldRunner) forkDeviceCache(ctx context.Context, past *deviceKVCache) (*deviceKVCache, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if past == nil || past.Tokens == 0 || len(past.Keys) == 0 || len(past.Keys) != len(past.Values) ||
		r.cellsRunner() || r.cacheType != dtype.F32 && r.cacheType != dtype.BF16 ||
		past.storage == nil || past.storage.windowLive() != nil || !past.storage.aliases(past) {
		return nil, errors.New("inference: fork requires a held full F32 or BF16 device cache")
	}
	s := past.storage
	for layer := range past.Keys {
		if s.keys[layer].Pointer != 0 && s.values[layer].Pointer != 0 {
			continue
		}
		// A shared layer has no targets of its own. Its source layer
		// holds the two views in the same storage.
		plan, err := r.program.Model.Layer(uint32(layer))
		if err != nil {
			return nil, fmt.Errorf("inference: fork layer %d: %w", layer, err)
		}
		if !plan.SharedKV || plan.KVSource >= uint32(len(past.Keys)) ||
			past.Keys[layer] != past.Keys[plan.KVSource] || past.Values[layer] != past.Values[plan.KVSource] {
			return nil, errors.New("inference: fork requires token-aligned keys and values")
		}
	}
	for layer, states := range past.States {
		for name, state := range states {
			if !state.Mode.TokenAligned() || layer >= len(s.states) || s.states[layer][name].Value.Pointer == 0 {
				return nil, fmt.Errorf("inference: fork requires token-aligned state %q", name)
			}
		}
	}
	if !s.retainPrefix(past.Tokens) {
		return nil, errors.New("inference: fork source storage is released")
	}
	return &deviceKVCache{
		storage: s, Keys: past.Keys, Values: past.Values, States: past.States,
		Pages: past.Pages, Tokens: past.Tokens, Position: past.Position,
	}, nil
}

func (s *deviceCacheStorage) retainPrefix(tokens uint32) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	// Only a sole reader establishes a new bound. Forking a shorter
	// prefix must preserve a longer reader's bound, or an unknown one.
	end := s.through
	if s.refs == 1 {
		end = tokens
	}
	return s.retainLocked(end)
}

// readWithin reports whether the last admitted append bounds every other
// reader to the prefix the caller will leave intact.
func (s *deviceCacheStorage) readWithin(tokens uint32) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.through != 0 && s.through <= tokens && !s.releasing && s.refs > 0
}

// holders is the caches that hold the storage, none while it is released.
func (s *deviceCacheStorage) holders() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.releasing {
		return 0
	}
	return s.refs
}

// aliases admits append only from the start of each owned token allocation.
// Shifted views require a fresh target because parallel prefix copies may overlap.
func (s *deviceCacheStorage) aliases(cache *deviceKVCache) bool {
	if s == nil || len(s.keys) != len(cache.Keys) || len(s.values) != len(cache.Values) {
		return false
	}
	for layer := range s.keys {
		if s.keys[layer].Pointer != 0 && s.keys[layer].Pointer != cache.Keys[layer].Pointer ||
			s.values[layer].Pointer != 0 && s.values[layer].Pointer != cache.Values[layer].Pointer {
			return false
		}
	}
	for layer, states := range s.states {
		for name, state := range states {
			if layer >= len(cache.States) || state.Value.Pointer != cache.States[layer][name].Value.Pointer {
				return false
			}
		}
	}
	return true
}

func (s *deviceCacheStorage) release() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if s.refs <= 0 || s.releasing {
		s.mu.Unlock()
		return nil
	}
	if s.refs > 1 {
		s.refs--
		s.mu.Unlock()
		return nil
	}
	buffer, keys, values, states, qsa, cells := s.buffer, s.keys, s.values, s.states, s.qsa, s.cells
	s.refs = 0
	s.releasing = true
	s.buffer = nil
	s.keys = nil
	s.values = nil
	s.states = nil
	s.qsa = nil
	s.cells = nil
	s.mu.Unlock()

	var err error
	if buffer != nil {
		err = buffer.Release()
	}
	if err == nil {
		err = qsa.release()
	}
	if err == nil {
		err = cells.release()
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.releasing = false
	if err != nil {
		s.refs = 1
		s.buffer = buffer
		s.keys = keys
		s.values = values
		s.states = states
		s.qsa = qsa
		s.cells = cells
		return err
	}
	s.refs = 0
	return nil
}

type deviceLayerState = model.CacheState[executor.DeviceValue]
type deviceLayerStates = model.CacheStates[executor.DeviceValue]

// deviceCacheOwner: shared fused-execution allocation owner.
type deviceCacheOwner struct {
	mu      sync.Mutex
	outputs *executor.RetainedOutputs
	refs    int
}

func newDeviceCacheOwner(outputs *executor.RetainedOutputs, refs int) *deviceCacheOwner {
	return &deviceCacheOwner{outputs: outputs, refs: refs}
}

func (o *deviceCacheOwner) release() error {
	if o == nil {
		return nil
	}
	o.mu.Lock()
	if o.refs <= 0 {
		o.mu.Unlock()
		return nil
	}
	o.refs--
	if o.refs > 0 || o.outputs == nil {
		o.mu.Unlock()
		return nil
	}
	outputs := o.outputs
	o.outputs = nil
	o.mu.Unlock()

	if err := outputs.Release(); err != nil {
		o.mu.Lock()
		if o.refs == 0 && o.outputs == nil {
			o.refs = 1
			o.outputs = outputs
		}
		o.mu.Unlock()
		return err
	}
	return nil
}

type deviceKVPage struct {
	Start  uint32
	Tokens uint32
	Keys   []executor.DeviceValue
	Values []executor.DeviceValue
}

// Release drops the cache's hold on its owner and storage, whatever has become of its caller's context. Nothing under
// it waits on the context: every card free it reaches runs as the worker's cleanup. It used to refuse a cancelled
// context and change nothing, which left freeing to each caller's choice of context, and a caller that had already
// let go of the cache then stranded it for the runner's life: about 3 GiB of the repair worker's 64k-token context
// at every wall limit (the qualification's tenth attempt, receipt f43d72a1), and after that a measured pass, a
// projection switch, a park and an adapter rescale, found one at a time.
func (c *deviceKVCache) Release() error {
	if c == nil {
		return nil
	}
	if err := c.owner.release(); err != nil {
		return err
	}
	c.owner = nil
	if err := c.storage.release(); err != nil {
		return err
	}
	c.storage = nil
	c.session = nil
	if c.spanSlot != nil {
		c.spanSlot.refs--
		c.spanSlot = nil
	}
	return nil
}

func (r heldRunner) shiftDeviceCacheForAppendPolicy(
	cache *deviceKVCache,
	incoming int,
	requestedDiscard int,
) error {
	if cache == nil || incoming <= 0 {
		return nil
	}
	discardCount, needed, err := planContextShift(
		cache.Tokens, incoming, r.spec.ContextLength, 0, requestedDiscard, true,
	)
	if err != nil {
		return err
	}
	if !needed {
		return nil
	}
	if r.cellsRunner() {
		return errQSAContextShift
	}
	discard := uint64(discardCount)
	remaining := uint64(cache.Tokens) - discard
	for layerIndex := range cache.Keys {
		recurrent := r.cacheLayer(layerIndex).CacheMode == model.CacheStateFixed
		if recurrent {
			// Recurrent primary state: position-independent.
		} else {
			for _, value := range []*executor.DeviceValue{
				&cache.Keys[layerIndex],
				&cache.Values[layerIndex],
			} {
				if err := shiftDeviceTokenState(value, cache.Tokens, discard, r.cacheType); err != nil {
					return fmt.Errorf("inference: layer %d device cache: %w", layerIndex, err)
				}
			}
		}
		if layerIndex < len(cache.States) {
			for name, state := range cache.States[layerIndex] {
				if !state.Mode.TokenAligned() {
					continue
				}
				if err := shiftDeviceTokenState(&state.Value, cache.Tokens, discard, dtype.F32); err != nil {
					return fmt.Errorf("inference: layer %d state %q: %w", layerIndex, name, err)
				}
				cache.States[layerIndex][name] = state
			}
		}
	}
	cache.Tokens = uint32(remaining)
	cache.session = nil
	return rebuildDeviceCachePages(cache, r.program.Decode.Session, r.cacheType)
}

func shiftDeviceTokenState(
	value *executor.DeviceValue,
	tokens uint32,
	discard uint64,
	stored dtype.Type,
) error {
	view, err := value.SliceLastAxisExactExtent(
		stored, discard, uint64(tokens)-discard, uint64(tokens),
	)
	if err != nil {
		return fmt.Errorf("shifted device cache: %w", err)
	}
	*value = view
	return nil
}

func (r heldRunner) compactDeviceCacheForAppend(
	ctx context.Context,
	cache *deviceKVCache,
	incoming int,
	keep uint32,
	requestedDiscard int,
	forceCopy bool,
) (*deviceKVCache, error) {
	if cache == nil || incoming <= 0 {
		return cache, nil
	}
	discard, needed, err := planContextShift(
		cache.Tokens, incoming, r.spec.ContextLength, keep, requestedDiscard, true,
	)
	if err != nil {
		return nil, err
	}
	if !needed {
		return cache, nil
	}
	if r.cellsRunner() {
		return nil, errQSAContextShift
	}
	if keep == 0 && !forceCopy {
		if err := r.shiftDeviceCacheForAppendPolicy(
			cache,
			incoming,
			requestedDiscard,
		); err != nil {
			return nil, err
		}
		return cache, nil
	}
	return r.copyDeviceCacheRows(ctx, cache, cache.Tokens-discard, func(value executor.DeviceValue, stored dtype.Type) (executor.DeviceCopy, error) {
		return value.CopyWithoutLastAxisRange(stored, uint64(keep), uint64(discard), uint64(cache.Tokens))
	})
}

func (r heldRunner) copyDeviceCacheRows(
	ctx context.Context, cache *deviceKVCache, remaining uint32,
	rows func(executor.DeviceValue, dtype.Type) (executor.DeviceCopy, error),
) (*deviceKVCache, error) {
	edit := func(value executor.DeviceValue, stored dtype.Type, mode CacheStateMode) (executor.DeviceCopy, error) {
		if mode == CacheStateFixed {
			return value.Copy(stored)
		}
		return rows(value, stored)
	}
	if len(cache.Keys) != r.executionPlan().LayerCount() ||
		len(cache.Values) != r.executionPlan().LayerCount() {
		return nil, errors.New("inference: device cache layer count differs")
	}
	copies := make([]executor.DeviceCopy, 0, len(cache.Keys)*2)
	type stateCopyTarget struct {
		layer int
		name  model.CacheStateName
		mode  CacheStateMode
	}
	stateTargets := make([]stateCopyTarget, 0)
	stateCopies := make([]executor.DeviceCopy, 0)
	for layerIndex := range cache.Keys {
		layer := r.cacheLayer(layerIndex)
		if layer.SharedKV {
			continue
		}
		for _, item := range []struct {
			label string
			value executor.DeviceValue
		}{
			{"key", cache.Keys[layerIndex]},
			{"value", cache.Values[layerIndex]},
		} {
			copySpec, copyErr := edit(item.value, r.cacheType, layer.CacheMode)
			if copyErr != nil {
				return nil, fmt.Errorf(
					"inference: layer %d device cache %s: %w",
					layerIndex,
					item.label,
					copyErr,
				)
			}
			copies = append(copies, copySpec)
		}
		if layerIndex < len(cache.States) && len(cache.States[layerIndex]) != 0 {
			for _, stateName := range cache.States[layerIndex].SortedNames() {
				state := cache.States[layerIndex][stateName]
				copySpec, copyErr := edit(state.Value, dtype.F32, state.Mode)
				if copyErr != nil {
					return nil, fmt.Errorf(
						"inference: layer %d device cache state %q: %w",
						layerIndex, stateName, copyErr,
					)
				}
				stateCopies = append(stateCopies, copySpec)
				stateTargets = append(stateTargets, stateCopyTarget{
					layer: layerIndex, name: stateName, mode: state.Mode,
				})
			}
		}
	}
	copies = append(copies, stateCopies...)
	outputs, values, err := r.cuda.CopyDeviceValues(ctx, copies)
	if err != nil {
		return nil, err
	}
	next := &deviceKVCache{
		owner:    newDeviceCacheOwner(outputs, 1),
		Keys:     make([]executor.DeviceValue, len(cache.Keys)),
		Values:   make([]executor.DeviceValue, len(cache.Values)),
		States:   make([]deviceLayerStates, len(cache.States)),
		Tokens:   remaining,
		Position: cache.Position,
	}
	stateOffset := 0
	for index := range next.Keys {
		if layer := r.cacheLayer(index); layer.SharedKV {
			next.Keys[index], next.Values[index] = next.Keys[layer.KVSource], next.Values[layer.KVSource]
			continue
		}
		next.Keys[index], next.Values[index] = values[stateOffset], values[stateOffset+1]
		stateOffset += 2
	}
	for index, target := range stateTargets {
		if next.States[target.layer] == nil {
			next.States[target.layer] = make(deviceLayerStates)
		}
		next.States[target.layer][target.name] = deviceLayerState{
			Mode: target.mode, Value: values[stateOffset+index],
		}
	}
	if err := rebuildDeviceCachePages(next, r.program.Decode.Session, r.cacheType); err != nil {
		return nil, errors.Join(err, next.Release())
	}
	return next, nil
}

// spanRow is a sampled span's row: its logits, or the card's top K of them.
func (c *deviceKVCache) spanRow(row int) ([]float32, []LogitCandidate) {
	if c.SpanCandidates != nil {
		return nil, c.SpanCandidates[row]
	}
	return c.SpanLogits[row], nil
}

// forwardDeviceWindowLocked steps a verify window of tokens over a past whose fixed state is its sequence's live state
// (Strata's verifier, qsa_window.go): the window reads that state where it sits and keeps its rows for its commit
// (commitWindowLocked); a one-token window commits itself.
func (r heldRunner) forwardDeviceWindowLocked(
	ctx context.Context, plan deviceOutputPlan, tokenIDs []tokenizer.TokenID, past *deviceKVCache,
) (*deviceKVCache, error) {
	next, err := r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokenIDs, Past: past, Window: true}}, plan)
	if err != nil {
		return nil, err
	}
	if len(tokenIDs) == tensor.SingletonExtent {
		if err := r.commitWindowLocked(ctx, past.storage, past.Tokens, len(tokenIDs), len(tokenIDs)); err != nil {
			return nil, errors.Join(err, next[0].Release())
		}
	}
	return next[0], nil
}

// windowsDecode reports whether the runner decodes through Strata's verifier: a cell runner whose every recurrent layer
// steps a window by Strata's verify kernels (qsaWindowSet).
func (r *Runner) windowsDecode() bool { return r.qsaWindows }

// windowsPlainDecode reports whether the runner's plain decode steps are windows too: a QSA runner's, whose live state
// its round reads. A cell runner's windows verify its drafts alone, since a window runner holds its sequence's live
// state beside the prompt cache's copy: Bonsai-27B's plain request had peaked 181.6 MiB higher in windows.
func (r *Runner) windowsPlainDecode() bool { return r.windowsDecode() && r.qsaLayers != nil }

// qsaWindowSet reports whether a cell runner's every recurrent layer steps a verify window by Strata's verify kernels
// (model.Spec.HoldsGatedDeltaWindow), so the runner decodes through Strata's verifier: a QSA runner's cells, or the
// attention cells of the qwen35 family, whose drafts had verified in spans keeping every position's state (span slots).
func (r *Runner) qsaWindowSet() bool {
	if !r.cellsRunner() {
		return false
	}
	recurrent := false
	for layer, weights := range r.weights.Layers {
		if plan := r.layerProgram(layer).Layer(); plan.Recurrent {
			if !r.spec.HoldsGatedDeltaWindow(plan, weights) {
				return false
			}
			recurrent = true
		}
	}
	// A cell runner verifies in windows for its gated-delta state; one without, gemma-4 over its cells, has none to keep.
	return r.qsaLayers != nil || recurrent
}

// forwardDeviceCachedModeLocked: single-branch forward under a chosen output
// plan. With deviceOutputGreedySpan every appended position stays in the
// output head and selects greedily — the MTP verify batch; the result cache
// carries SpanSelected, one token per consumed position.
// A span with checkpoints also keeps its layers' fixed state after each of those token counts.
// A prompt's projected inputs, nil for text, are its media rows, multi-axis positions and deepstack streams.
func (r heldRunner) forwardDeviceCachedModeLocked(
	ctx context.Context,
	mode deviceOutputMode,
	tokenIDs []tokenizer.TokenID,
	past *deviceKVCache,
	projected *modelapi.ProjectedInputs,
	checkpoints ...uint32,
) (*deviceKVCache, error) {
	plan, err := compileDeviceOutputPlan(mode, 0, r.spec.VocabularySize)
	if err != nil {
		return nil, err
	}
	next, err := r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{
		Tokens:      tokenIDs,
		Past:        past,
		Checkpoints: checkpoints,
		Projected:   projected,
	}}, plan)
	if err != nil {
		return nil, err
	}
	return next[0], nil
}

type deviceBatchAppend struct {
	Tokens []tokenizer.TokenID
	Past   *deviceKVCache
	// Checkpoints are the token counts of a verify span, ascending, after which its layers also keep their fixed state,
	// so a window that keeps its pending tokens and some of its drafts keeps them without reading them again.
	Checkpoints []uint32
	// Reserve is the tokens the cache holds once its prompt is read, so a prompt read in chunks sizes its storage once,
	// at its first chunk, rather than in each chunk that outgrows a page beside the storage it replaces.
	Reserve uint32
	// Projected is the media rows, multi-axis positions and deepstack streams of the append's own tokens; nil for text.
	Projected *modelapi.ProjectedInputs
	// Window steps the append as a verify window in Strata's verifier over a past whose fixed state is its sequence's
	// live state (qsa_window.go): the layers read it where it sits and keep their rows for the window's commit.
	Window bool
}

// ownRow is the row that takes the place of the append's one token's, where the append projects nothing else.
func (a deviceBatchAppend) ownRow() []float32 {
	if a.Projected == nil || len(a.Tokens) != 1 || len(a.Projected.EmbeddingOverrides) != 1 || a.Projected.MultiAxisPositions != nil ||
		len(a.Projected.DeepstackEmbeddings)+len(a.Projected.BidirectionalAttentionBlocks)+len(a.Projected.VisualExpertBlocks) != 0 {
		return nil
	}
	return a.Projected.EmbeddingOverrides[0].Embedding
}

// cacheCapacity is the tokens an append's cache storage holds: its past storage's capacity where that holds the
// append's tokens, else the page of the append's tokens or its reserve, whichever is more.
func (r *Runner) cacheCapacity(past *deviceKVCache, tokens, reserve uint32) uint32 {
	if stored := past.storedCapacity(); stored >= tokens {
		return stored
	}
	if r.qsaLayers != nil {
		return r.qsaSequenceCapacity(max(tokens, reserve))
	}
	return cachePageCapacity(max(tokens, reserve), r.spec.ContextLength, r.program.Decode.Session)
}

// storedCapacity is the tokens the cache's storage holds, its QSA cells' capacity or the trailing extent of its first
// token-aligned key, or zero without one.
func (c *deviceKVCache) storedCapacity() uint32 {
	if c == nil || c.storage == nil {
		return 0
	}
	if c.storage.qsa != nil {
		return c.storage.qsa.capacity
	}
	if c.storage.cells != nil {
		return c.storage.cells.capacity
	}
	for _, key := range c.storage.keys {
		if key.Pointer != 0 && key.Shape.Rank > 0 {
			return uint32(key.Shape.Dims[key.Shape.Rank-tensor.SingletonExtent])
		}
	}
	return 0
}

type deviceBatchGraph struct {
	taps       []*tensor.Tensor
	loadInputs func() error
	logits     *tensor.Tensor
	selection  *tensor.Tensor
	candidates *tensor.Tensor
	hidden     *tensor.Tensor
	feedback   *tensor.Tensor
	tokenInput *tensor.Tensor
	// ownRow is the host-fed row of an append that brings one (deviceBatchAppend.ownRow).
	ownRow       *tensor.Tensor
	perLayerRows *tensor.Tensor
	positionRows []*tensor.Tensor
	// positionFeeds and the lexical inputs are host-fed inputs that follow the step, which a replay writes again.
	positionFeeds  []*tensor.Tensor
	ngramEmbedding *tensor.Tensor
	ngramHistory   *tensor.Tensor
	keys           []*tensor.Tensor
	values         []*tensor.Tensor
	states         []deviceGraphStates
	// checkpointTokens are the span's token counts after which checkpoints holds each layer's fixed state, by layer and then
	// by count; none for none.
	checkpointTokens []uint32
	checkpoints      [][]model.LayerCheckpoint
	cacheInputs      []layerGraphCacheInputs
	// qsaInputs are a QSA layer's cell inputs, a layer each (qsaStateInputs), bound once the step's storage is chosen; none
	// for another layer. qsaPositions are a projected step's cells' temporal, height and width positions, nil for text.
	qsaInputs        [][]*tensor.Tensor
	qsaStageCapacity uint32
	qsaPositions     [][tensor.QSAPositionAxes]uint32
	// cellInputs are an attention cell layer's cell inputs, a layer each (cellStateInputs), bound once the step's storage
	// is chosen; none for another layer.
	cellInputs   [][]*tensor.Tensor
	pastTokens   uint32
	nextPosition uint32
	// positionAfter is the cache's next position past a projected prompt's largest; zero past one whose tokens follow it.
	positionAfter uint32
	tokenCount    uint32
	sequences     uint32
	// window is a verify window's rows by layer, which it keeps for its commit (qsa_window.go); nil for a step that writes
	// its fixed state out.
	window []model.LayerWindow
}

type deviceCacheTargetLayer struct {
	key, value deviceCacheTargetValue
	states     map[model.CacheStateName]deviceCacheTargetValue
}

type deviceCacheTargetValue struct {
	slot            executor.OutputSlot
	shape, capacity tensor.Shape
	offset          uint64
	enabled         bool
}

type deviceCacheTargetPlan struct {
	layers   []deviceCacheTargetLayer
	elements uint64
	// qsaCapacity is the cells a QSA runner's step reads its cells at, zero for another runner.
	qsaCapacity uint32
	// cellCapacity is the cells an attention cell runner's step reads its cells at, zero for another runner.
	cellCapacity uint32
}

type deviceDecodeSession struct {
	execution *executor.IndexedGraph
	graphs    []deviceBatchGraph
	program   decodeSessionPlan
	owners    []*deviceDecodeSession
	hostFeeds map[*tensor.Tensor]reference.Value
	rebuilds  uint64
	replays   uint64
}

type deviceGraphStates = model.CacheStates[*tensor.Tensor]

func retainedDeviceGreedySelections(
	ctx context.Context,
	retained *executor.RetainedOutputs,
	node *tensor.Tensor,
	count, vocabulary int,
) ([]tokenizer.TokenID, executor.DeviceValue, error) {
	if retained == nil || node == nil || count <= 0 || vocabulary <= 0 {
		return nil, executor.DeviceValue{}, errors.New("inference: device greedy selection is invalid")
	}
	device, ok := retained.Value(node)
	if !ok || device.Pointer == 0 {
		return nil, executor.DeviceValue{}, errors.New("inference: retained device greedy selection is missing")
	}
	host, err := retained.CopyToHost(ctx, node)
	if err != nil {
		return nil, executor.DeviceValue{}, err
	}
	if len(host.Data) != count {
		return nil, executor.DeviceValue{}, fmt.Errorf(
			"inference: device greedy selection count %d differs from %d", len(host.Data), count,
		)
	}
	tokens := make([]tokenizer.TokenID, count)
	for index, raw := range host.Data {
		token := int(raw)
		if raw != float32(token) || token < 0 || token >= vocabulary {
			return nil, executor.DeviceValue{}, fmt.Errorf(
				"inference: device greedy selection %d is invalid: %g", index, raw,
			)
		}
		tokens[index] = tokenizer.TokenID(token)
	}
	return tokens, executor.DeviceValue{
		Pointer: device.Pointer,
		Shape:   tensor.MustShape(uint64(count)),
	}, nil
}

func (r *Runner) decodeCandidatePairs(
	data []float32,
	sequences int,
	topK uint32,
) ([][]LogitCandidate, error) {
	count := int(topK)
	if sequences <= 0 || count <= 0 || len(data) != sequences*count*tensor.PairedExtent {
		return nil, errors.New("inference: device top-K pair shape is invalid")
	}
	vocabulary := int(r.spec.VocabularySize)
	result := make([][]LogitCandidate, sequences)
	for sequence := range sequences {
		items := make([]LogitCandidate, count)
		logits := make([]float32, count)
		base := sequence * count * tensor.PairedExtent
		for index := range count {
			raw := data[base+index*tensor.PairedExtent]
			id := int(raw)
			if raw != float32(id) || id < 0 || id >= vocabulary {
				return nil, fmt.Errorf("inference: device top-K token %d is invalid: %g", index, raw)
			}
			items[index].ID = tokenizer.TokenID(id)
			logits[index] = data[base+index*tensor.PairedExtent+tensor.SingletonExtent]
		}
		logits = r.finalizeLogits(logits)
		for index := range items {
			items[index].Logit = logits[index]
		}
		result[sequence] = items
	}
	return result, nil
}

// forwardDeviceCachedBatchLocked: compiled output, independent branches.
func (r heldRunner) forwardDeviceCachedBatchLocked(
	ctx context.Context,
	appends []deviceBatchAppend,
	plan deviceOutputPlan,
) ([]*deviceKVCache, error) {
	if len(appends) == 0 {
		return nil, errors.New("inference: device batch is empty")
	}
	if len(appends) == 1 && len(appends[0].Tokens) > 1 && !plan.span() {
		chunk := len(appends[0].Tokens)
		if r.promptChunkTokens > 0 {
			chunk = min(chunk, r.promptChunkTokens)
		}
		next, err := r.prefillDeviceCachedLocked(ctx, appends[0], plan, chunk)
		if err != nil {
			return nil, err
		}
		return []*deviceKVCache{next}, nil
	}
	if next, handled, err := r.forwardPackedDeviceCohortsLocked(ctx, appends, plan); handled {
		return next, err
	}
	return r.forwardDeviceCachedBranchedBatchLocked(ctx, appends, plan)
}

// greedyFeedback is the device selections a greedy append feeds as its token rows, one a sequence: each its past's last
// pick, which the card gathers its row by with no host round trip. It is made only by newGreedyFeedback, the one
// reader of a past's selection for its rows.
//   - none => every row is looked up from the supplied tokens, so the embedding, the per-layer rows and the lexical
//     inputs read the same tokens
type greedyFeedback []executor.DeviceValue

// newGreedyFeedback decides once, before packing or replay, whether the appends' selections stand for their tokens: a
// greedy append of one token to each past, the token each past picked, with no rows of its own supplied (Projected).
// One sequence that differs (a prompt's one-token tail, a caller's own token) makes the whole batch look its rows up.
func newGreedyFeedback(plan deviceOutputPlan, appends []deviceBatchAppend) greedyFeedback {
	if !plan.is(deviceOutputGreedy) || len(appends) == 0 {
		return nil
	}
	feedback := make(greedyFeedback, len(appends))
	for index, item := range appends {
		past := item.Past
		if len(item.Tokens) != 1 || item.Projected != nil || past == nil || past.Selection.Pointer == 0 || past.Selected != item.Tokens[0] {
			return nil
		}
		feedback[index] = past.Selection
	}
	return feedback
}

// at is the sequence's selection; zero without feedback.
func (f greedyFeedback) at(index int) executor.DeviceValue {
	if len(f) == 0 {
		return executor.DeviceValue{}
	}
	return f[index]
}

type deviceCacheAppendPlan struct {
	tensor.CacheAppendPlan
	replay bool
	// feedback is the appends' greedy feedback, which a greedy replay binds and requires.
	feedback greedyFeedback
}

func (r *Runner) cacheAppendPlan(appends []deviceBatchAppend, plan deviceOutputPlan) deviceCacheAppendPlan {
	feedback := newGreedyFeedback(plan, appends)
	none := deviceCacheAppendPlan{feedback: feedback}
	if len(appends) == 0 || r.program.Decode.Session != modelrecipe.DecodeSessionCapacity || !r.program.Model.SupportsCapacityCache() {
		return none
	}
	span := plan.span()
	result := deviceCacheAppendPlan{replay: (!span || len(appends) == 1) && (!plan.is(deviceOutputGreedy) || feedback != nil), feedback: feedback}
	var count uint32
	for index, item := range appends {
		past := item.Past
		appended := uint32(len(item.Tokens))
		if appended == 0 || past == nil || past.Tokens == 0 || !past.storage.aliases(past) || uint64(past.Tokens)+uint64(appended) > uint64(r.spec.ContextLength) || past.Tokens == math.MaxUint32 {
			return none
		}
		result.replay = result.replay && (span || appended == 1) && (len(appends) == 1 || item.Projected == nil)
		current := r.cacheCapacity(past, past.Tokens, 0)
		next := r.cacheCapacity(past, past.Tokens+appended, item.Reserve)
		if current < past.Tokens || next < past.Tokens+appended {
			return none
		}
		if index == 0 {
			result.CacheAppendPlan = tensor.CacheAppendPlan{ActiveTokens: past.Tokens, SourceCapacityTokens: current, CapacityTokens: next}
			count = appended
		} else if next != result.CapacityTokens || current != result.SourceCapacityTokens || appended != count {
			return none
		} else if past.Tokens != result.ActiveTokens {
			// Each attention cell branch has its own runtime positions. Only the
			// page geometry and the graph's block-selection mode must agree.
			if r.cellLayers == nil || appended != 1 || r.program.Model.SelectsAttentionBlocks(past.Tokens+appended) != r.program.Model.SelectsAttentionBlocks(result.ActiveTokens+count) {
				return none
			}
		}
	}
	return result
}

func (r heldRunner) executeParameterizedDecodeSession(
	ctx context.Context,
	session *deviceDecodeSession,
	appends []deviceBatchAppend,
	feedback greedyFeedback,
) ([]*deviceKVCache, error) {
	if session == nil || session.execution.Graph == nil || len(appends) != len(session.graphs) ||
		!session.program.identity.matches(
			session.program.identity.capacity,
			session.program.identity.source,
			session.program.identity.tokenCount,
			session.program.identity.output,
			session.program.identity.blockSelection,
			r.currentAdapterSignature(),
		) {
		return nil, errors.New("inference: parameterized decode session is invalid")
	}
	for index, item := range appends {
		if len(item.Tokens) != int(session.program.identity.tokenCount) {
			return nil, errors.New("inference: parameterized decode token count differs")
		}
		for _, token := range item.Tokens {
			if token < 0 || int(token) >= r.vocab.Len() {
				return nil, errors.New("inference: parameterized decode token is invalid")
			}
		}
		rows, err := r.vocab.TensorIndices(item.Tokens)
		if err != nil {
			return nil, err
		}
		if err := session.program.updateBranch(
			index, rows, item.Past.Position, item.Past.Tokens,
		); err != nil {
			return nil, err
		}
		if err := r.refreshDecodeHostFeeds(ctx, session, session.graphs[index], rows, item); err != nil {
			return nil, err
		}
	}
	if err := bindParameterizedDecodeInputs(session, appends, feedback); err != nil {
		return nil, err
	}
	graphs := session.graphs
	for index := range graphs {
		graphs[index].pastTokens = appends[index].Past.Tokens
		graphs[index].nextPosition = appends[index].Past.Position
	}
	plans := session.program.targets
	targets, storages, err := r.prepareDeviceCacheTargets(
		ctx, session.execution.Graph, session.execution.Inputs, graphs, appends, plans,
	)
	if err != nil {
		return nil, err
	}
	slot, err := r.bindSpanSlot(ctx, session.execution.Graph, graphs, appends, plans, targets, session.program.identity.output)
	if err == nil {
		err = r.bindWindowRows(ctx, targets, graphs)
	}
	if err != nil {
		return nil, errors.Join(err, releaseStorages(storages))
	}
	retained, err := r.cuda.ExecuteRetainedCompiled(
		ctx, session.execution.Graph, session.hostFeeds, session.execution.Inputs, targets, session.program.attributes,
	)
	if err != nil {
		return nil, errors.Join(err, releaseStorages(storages))
	}
	next, err := r.assembleDeviceBatchCaches(
		ctx, retained, storages, graphs, appends, plans, session.owners, session.hostFeeds,
		session.program.identity.output,
	)
	if err == nil {
		session.replays++
		holdSpanSlot(next, slot)
	}
	return next, err
}

// refreshDecodeHostFeeds writes the host-fed inputs of one replayed branch from its step.
//   - a block-sparse layer's current positions follow the step's position, as its RoPE positions do
//   - the lexical rows and history follow the step's tokens and the past's history, so the replay loads them as a fresh step does
func (r heldRunner) refreshDecodeHostFeeds(
	ctx context.Context,
	session *deviceDecodeSession,
	graph deviceBatchGraph,
	rows []uint32,
	item deviceBatchAppend,
) error {
	past := item.Past
	if row := item.ownRow(); row != nil && copy(session.hostFeeds[graph.ownRow].Data, row) != len(row) {
		return errors.New("inference: replayed embedding row does not fit its input")
	}
	for _, node := range graph.positionFeeds {
		feed, ok := session.hostFeeds[node]
		if !ok || uint64(len(feed.Data)) != node.Shape.Dims[0]*uint64(len(rows)) {
			return fmt.Errorf("inference: replayed position input %q is not fed for %d tokens", node.Name, len(rows))
		}
		if err := writeCurrentPositions(feed.Data, int(node.Shape.Dims[0]), func(index, _ int) (uint32, error) {
			return past.Position + uint32(index), nil
		}); err != nil {
			return err
		}
	}
	if graph.ngramEmbedding == nil {
		return nil
	}
	history, err := r.deviceNGramHistory(ctx, past)
	if err != nil {
		return err
	}
	load, err := r.feedNGramInputs(ctx, graph.ngramEmbedding, graph.ngramHistory, rows, history, session.hostFeeds)
	if err != nil {
		return err
	}
	return load()
}

func repeatDecodeSession(session *deviceDecodeSession, count int) []*deviceDecodeSession {
	result := make([]*deviceDecodeSession, count)
	for index := range result {
		result[index] = session
	}
	return result
}

func bindParameterizedDecodeInputs(session *deviceDecodeSession, appends []deviceBatchAppend, feedback greedyFeedback) error {
	if len(session.program.branches) != len(appends) {
		return errors.New("inference: parameterized cache branch count differs")
	}
	for branch, branchPlan := range session.program.branches {
		past := appends[branch].Past
		if past == nil || len(branchPlan.cacheInputs) != len(past.Keys) || len(past.Keys) != len(past.Values) {
			return errors.New("inference: parameterized cache binding count differs")
		}
		if branchPlan.feedback.present {
			if len(feedback) != len(appends) {
				return errors.New("inference: parameterized decode feedback is missing")
			}
			session.execution.Inputs.Pointers[branchPlan.feedback.slot] = feedback[branch].Pointer
		}
		for layer, inputs := range branchPlan.cacheInputs {
			// The compiled session reads the whole source page from each
			// cache input; a past whose page is smaller than the page the
			// session was compiled over must refuse here, never be read
			// past its end by the append copy.
			for _, binding := range []struct {
				input decodeInputSlot
				value executor.DeviceValue
				kind  string
			}{
				{input: inputs.key, value: past.Keys[layer], kind: "key"},
				{input: inputs.value, value: past.Values[layer], kind: "value"},
			} {
				if !binding.input.present {
					continue
				}
				needed, ok, err := session.execution.Graph.InputBytes(binding.input.slot)
				if err != nil {
					return err
				}
				if !ok || binding.value.CapacityBytes < needed {
					return fmt.Errorf("inference: parameterized decode %s cache layer %d holds %d bytes, the session reads %d",
						binding.kind, layer, binding.value.CapacityBytes, needed)
				}
				session.execution.Inputs.Pointers[binding.input.slot] = binding.value.Pointer
			}
			if len(inputs.states) != 0 && layer >= len(past.States) {
				return errors.New("inference: parameterized cache state layer is missing")
			}
			for _, input := range inputs.states {
				name := input.name
				state, ok := past.States[layer][name]
				if !ok || state.Value.Pointer == 0 {
					return fmt.Errorf("inference: parameterized cache state %q layer %d is missing", name, layer)
				}
				session.execution.Inputs.Pointers[input.slot] = state.Value.Pointer
			}
		}
	}
	return nil
}

// decodeSessionLimit bounds the kept single-branch decode sessions.
//   - a generation keeps one session for each capacity page, one for the step onto each page and, under speculation, one for each span length of a page
//   - 35 span identities were measured across a 512-token run, so 64 holds every live combination of a generation before a full clear
//   - reconsider when one generation clears the kept sessions
//   - trades the sessions a generation recreates (a graph's capture, 13 to 60 ms) against the card memory kept ones hold.
const decodeSessionLimit = 64

// keptDecodeSession finds the compiled session that serves the step's identity.
//   - a single-branch session rebinds every cache input, state and greedy feedback on each replay, so a past of its identity made by any session is a valid boundary
//   - a multi-branch session serves only the pasts it produced, each on its own branch
func (r heldRunner) keptDecodeSession(identity decodeSessionIdentity, appends []deviceBatchAppend) *deviceDecodeSession {
	session := appends[0].Past.session
	if session == nil || session.program.identity != identity {
		session = r.decodeSession
		if identity.branches == 1 {
			session = r.decodeSessions[identity]
		}
	}
	if session == nil || session.program.identity != identity {
		return nil
	}
	for index, item := range appends {
		if identity.branches > 1 && item.Past.session != nil &&
			(item.Past.session != session || item.Past.sessionBranch != index) {
			return nil
		}
	}
	return session
}

func (r heldRunner) forwardDeviceCachedBranchedBatchLocked(
	ctx context.Context,
	appends []deviceBatchAppend,
	plan deviceOutputPlan,
) ([]*deviceKVCache, error) {
	// A prompt read keeps its rows' streams for the draft where some lie in the window the draft attends over; the read
	// builds its graph afresh, as a kept session keeps no streams.
	var first uint32
	if appends[0].Past != nil {
		first = appends[0].Past.Tokens
	}
	from, draftPrompt := r.draftPromptFrom()
	plan.streams = plan.streams && draftPrompt && len(appends) == 1 && first+uint32(len(appends[0].Tokens)) > from
	appendPlan := r.cacheAppendPlan(appends, plan)
	// A kept session replays a step's token rows and positions, or the row its one token brings, not a projected prompt's
	// media inputs.
	ownRow := len(appends) == 1 && appends[0].ownRow() != nil
	capacity, source, parameterized := appendPlan.CapacityTokens, appendPlan.SourceCapacityTokens, appendPlan.replay && (appends[0].Projected == nil || ownRow) && !plan.streams && !r.editing
	tokenCount := uint32(1)
	var identity decodeSessionIdentity
	if parameterized {
		tokenCount = uint32(len(appends[0].Tokens))
		identity = decodeSessionIdentity{
			capacity: capacity, source: source,
			branches: uint32(len(appends)), tokenCount: tokenCount, output: plan,
			blockSelection: r.program.Model.SelectsAttentionBlocks(appendPlan.ActiveTokens + tokenCount),
			adapters:       r.currentAdapterSignature(),
			checkpoints:    spanCheckpointIdentity(appends[0].Checkpoints),
			window:         appends[0].Window,
			ownRow:         ownRow,
		}
		if session := r.keptDecodeSession(identity, appends); session != nil {
			return r.executeParameterizedDecodeSession(ctx, session, appends, appendPlan.feedback)
		}
	}
	builder := r.newGraphBuilder()
	builder.SetPromptExperts(plan.promptExperts)
	hostFeeds := make(map[*tensor.Tensor]reference.Value)
	var deviceFeeds tensor.InputBindings[driver.DevicePtr]
	graphs := make([]deviceBatchGraph, len(appends))
	cacheWrite := tensor.CacheWriteConcat
	if capacity != 0 {
		cacheWrite = tensor.CacheWriteAppend
	}
	outputs := make([]*tensor.Tensor, 0, len(appends)*(1+2*r.executionPlan().LayerCount()))
	for index, appendInput := range appends {
		if capacity != 0 {
			branchPlan := appendPlan.CacheAppendPlan
			branchPlan.ActiveTokens = appendInput.Past.Tokens
			builder.SetCacheAppendPlan(branchPlan)
		}
		// A cell runner's step reads its cells at the capacity its storage holds them at (compileDeviceCacheTargetPlans).
		var cells uint32
		if r.cellsRunner() {
			var pastTokens uint32
			if appendInput.Past != nil {
				pastTokens = appendInput.Past.Tokens
			}
			capacity := r.cacheCapacity(appendInput.Past, pastTokens+uint32(len(appendInput.Tokens)), appendInput.Reserve)
			cells = cellCapacity(capacity)
			if r.qsaLayers != nil {
				cells = qsaCapacity(capacity)
			}
		}
		graph, err := r.buildDeviceCachedBatchBranch(
			ctx, builder, index, appendInput.Tokens, appendInput.Past, appendPlan.feedback.at(index), 1, plan,
			cacheWrite, hostFeeds, &deviceFeeds, appendInput.Checkpoints, appendInput.Projected, cells, appendInput.Window, nil,
		)
		if err != nil {
			return nil, fmt.Errorf("inference: device batch branch %d: %w", index, err)
		}
		graphs[index] = graph
		outputs = append(outputs, decodeGraphOutputs(graph, plan)...)
	}
	if err := builder.Err(); err != nil {
		return nil, err
	}
	execution, err := executor.CompileIndexed(outputs...)
	if err != nil {
		return nil, err
	}
	if err := plan.readBack(execution.Graph, graphs...); err != nil {
		return nil, err
	}
	if err := execution.Inputs.Bind(deviceFeeds); err != nil {
		return nil, err
	}
	targetPlans, err := r.compileDeviceCacheTargetPlans(execution.Graph, graphs, appends)
	if err != nil {
		return nil, err
	}
	if len(appends) == 1 && len(appends[0].Tokens) > 1 && !plan.span() {
		if err := r.checkDevicePrefillMemory(ctx, execution, targetPlans[0], appends[0].Past, &graphs[0]); err != nil {
			return nil, err
		}
	}
	for _, graph := range graphs {
		if graph.loadInputs != nil {
			if err := graph.loadInputs(); err != nil {
				return nil, err
			}
		}
	}
	var sessions []*deviceDecodeSession
	retainable := parameterized
	for _, graph := range graphs {
		retainable = retainable && (graph.feedback != nil || graph.tokenInput != nil)
	}
	if retainable {
		rebuilds := uint64(1)
		var replays uint64
		if prior := appends[0].Past.session; prior != nil {
			rebuilds += prior.rebuilds
			replays = prior.replays
		}
		program, programErr := compileDecodeSessionPlan(execution.Graph, graphs, targetPlans, identity)
		if programErr != nil {
			return nil, programErr
		}
		session := &deviceDecodeSession{
			execution: execution, graphs: slices.Clone(graphs), program: program,
			hostFeeds: hostFeeds,
			rebuilds:  rebuilds, replays: replays,
		}
		session.owners = repeatDecodeSession(session, len(graphs))
		if len(graphs) == 1 {
			if r.decodeSessions == nil {
				r.decodeSessions = make(map[decodeSessionIdentity]*deviceDecodeSession)
			}
			if len(r.decodeSessions) >= decodeSessionLimit {
				clear(r.decodeSessions)
			}
			r.decodeSessions[program.identity] = session
		} else {
			r.decodeSession = session
		}
		sessions = session.owners
	}
	targets, storages, err := r.prepareDeviceCacheTargets(ctx, execution.Graph, execution.Inputs, graphs, appends, targetPlans)
	if err != nil {
		return nil, err
	}
	targets.HeldPrefix = r.card.holdExperts && first == 0 && len(appends) == 1 && plan.promptExperts
	// A prompt read writes its draft streams into the prompt's buffer, not beside the outputs the read's cache keeps.
	var streams executor.DeviceValue
	if plan.streams {
		if streams, err = r.promptStreamsLocked(ctx, graphs[0].hidden.Shape); err == nil {
			err = targets.Set(graphs[0].hidden, streams)
		}
		if err != nil {
			return nil, errors.Join(err, releaseStorages(storages))
		}
	}
	slot, err := r.bindSpanSlot(ctx, execution.Graph, graphs, appends, targetPlans, targets, plan)
	if err == nil {
		err = r.bindWindowRows(ctx, targets, graphs)
	}
	if err != nil {
		return nil, errors.Join(err, releaseStorages(storages))
	}
	execute := r.cuda.ExecuteRetainedCompiledOnce
	if retainable {
		execute = r.cuda.ExecuteRetainedCompiled
	}
	retained, err := execute(ctx, execution.Graph, hostFeeds, execution.Inputs, targets, nil)
	if err != nil {
		return nil, errors.Join(err, releaseStorages(storages))
	}
	if encoder := plan.encoder; encoder != nil {
		err := encoder.collect(ctx, retained)
		if err == nil && encoder.readout != nil {
			err = r.deviceLayerReadout(ctx, encoder, retained, int(graphs[0].tokenCount))
		}
		return nil, errors.Join(err, retained.Release(), releaseStorages(storages))
	}
	next, err := r.assembleDeviceBatchCaches(
		ctx, retained, storages, graphs, appends, targetPlans, sessions, hostFeeds, plan,
	)
	if err == nil {
		holdSpanSlot(next, slot)
	}
	if err == nil && plan.streams {
		record := r.recordHyperDraftPromptLocked
		if r.strataPrompt != nil {
			record = r.recordStrataDraftPromptLocked
		}
		if err = record(ctx, streams, graphs[0].hidden.Type, appends[0].Tokens, first); err != nil {
			return nil, errors.Join(err, next[0].Release())
		}
	}
	return next, err
}

func (r heldRunner) assembleDeviceBatchCaches(
	ctx context.Context,
	retained *executor.RetainedOutputs,
	storages []*deviceCacheStorage,
	graphs []deviceBatchGraph,
	appends []deviceBatchAppend,
	targetPlans []deviceCacheTargetPlan,
	sessions []*deviceDecodeSession,
	hostFeeds map[*tensor.Tensor]reference.Value,
	plan deviceOutputPlan,
) ([]*deviceKVCache, error) {
	fail := func(cause error) ([]*deviceKVCache, error) {
		return nil, errors.Join(cause, retained.Release(), releaseStorages(storages))
	}
	if retained == nil || len(storages) != len(graphs) || len(appends) != len(graphs) ||
		len(targetPlans) != len(graphs) {
		return fail(errors.New("inference: retained device batch result is invalid"))
	}
	next := make([]*deviceKVCache, len(graphs))
	for index, graph := range graphs {
		cache := &deviceKVCache{
			storage:  storages[index],
			Keys:     make([]executor.DeviceValue, len(graph.keys)),
			Values:   make([]executor.DeviceValue, len(graph.values)),
			States:   make([]deviceLayerStates, len(graph.states)),
			Tokens:   graph.pastTokens + graph.tokenCount,
			Position: cmp.Or(graph.positionAfter, graph.nextPosition+graph.tokenCount),
		}
		if graph.ngramHistory != nil {
			cache.ngramHistory = hostFeeds[graph.ngramHistory].Data
		}
		if appends[index].Past != nil {
			cache.session = appends[index].Past.session
			cache.sessionBranch = appends[index].Past.sessionBranch
		}
		if index < len(sessions) && sessions[index] != nil {
			cache.session = sessions[index]
			cache.sessionBranch = index
		}
		if collectErr := plan.collect(ctx, r, retained, graph, []*deviceKVCache{cache}); collectErr != nil {
			return fail(collectErr)
		}
		var ok bool
		for layer := range graph.keys {
			if r.holdsCells(layer) {
				continue
			}
			// SharedKV layers alias the source layer's cache, as on the host path
			if layerPlan := r.cacheLayer(layer); layerPlan.SharedKV {
				cache.Keys[layer] = cache.Keys[layerPlan.KVSource]
				cache.Values[layer] = cache.Values[layerPlan.KVSource]
				continue
			}
			// A verify window's layers keep their fixed state where its past names it, the sequence's live state.
			if graph.window != nil {
				past := appends[index].Past
				cache.Keys[layer], cache.Values[layer] = past.Keys[layer], past.Values[layer]
				if layer < len(past.States) && len(past.States[layer]) != 0 {
					cache.States[layer] = past.States[layer].Clone()
				}
				continue
			}
			cache.Keys[layer], ok = retained.Value(graph.keys[layer])
			if !ok {
				return fail(fmt.Errorf("inference: missing retained key for branch %d layer %d", index, layer))
			}
			cache.Values[layer], ok = retained.Value(graph.values[layer])
			if !ok {
				return fail(fmt.Errorf("inference: missing retained value for branch %d layer %d", index, layer))
			}
			if targetPlans[index].layers[layer].key.enabled {
				cache.Keys[layer].Shape = targetPlans[index].layers[layer].key.shape
				cache.Keys[layer].Shape.Dims[cache.Keys[layer].Shape.Rank-1] = uint64(cache.Tokens)
			}
			if targetPlans[index].layers[layer].value.enabled {
				cache.Values[layer].Shape = targetPlans[index].layers[layer].value.shape
				cache.Values[layer].Shape.Dims[cache.Values[layer].Shape.Rank-1] = uint64(cache.Tokens)
			}
			if len(graph.states[layer]) != 0 {
				cache.States[layer] = make(deviceLayerStates, len(graph.states[layer]))
				for name, state := range graph.states[layer] {
					value, present := retained.Value(state.Value)
					if !present {
						return fail(fmt.Errorf(
							"inference: missing retained state %q for branch %d layer %d",
							name, index, layer,
						))
					}
					if targetPlans[index].layers[layer].states[name].enabled {
						value.Shape.Dims[value.Shape.Rank-1] = uint64(cache.Tokens)
					}
					cache.States[layer][name] = deviceLayerState{Mode: state.Mode, Value: value}
				}
			}
		}
		var checkpointErr error
		if cache.checkpoints, checkpointErr = collectSpanCheckpoints(retained, graph); checkpointErr != nil {
			return fail(checkpointErr)
		}
		if pageErr := rebuildDeviceCachePages(cache, r.program.Decode.Session, r.cacheType); pageErr != nil {
			return fail(pageErr)
		}
		next[index] = cache
	}
	owner := newDeviceCacheOwner(retained, len(next))
	for _, cache := range next {
		cache.owner = owner
	}
	return next, nil
}

func (r heldRunner) compileDeviceCacheTargetPlans(
	compiled *executor.CompiledGraph,
	graphs []deviceBatchGraph,
	appends []deviceBatchAppend,
) ([]deviceCacheTargetPlan, error) {
	if compiled == nil || len(graphs) != len(appends) {
		return nil, errors.New("inference: device cache target graph set is invalid")
	}
	plans := make([]deviceCacheTargetPlan, len(graphs))
	for branch, graph := range graphs {
		plan := deviceCacheTargetPlan{layers: make([]deviceCacheTargetLayer, len(graph.keys))}
		capacity := uint64(r.cacheCapacity(appends[branch].Past, graph.pastTokens+graph.tokenCount, appends[branch].Reserve))
		if r.qsaLayers != nil {
			plan.qsaCapacity = qsaCapacity(uint32(capacity))
		}
		if r.cellLayers != nil {
			plan.cellCapacity = cellCapacity(uint32(capacity))
		}
		target := func(node *tensor.Tensor, schema model.CacheState[model.CacheValueSchema]) (deviceCacheTargetValue, error) {
			if node == nil || !schema.Value.AcceptsTokenTarget(schema.Mode, node.Shape) {
				return deviceCacheTargetValue{}, nil
			}
			slot, ok := compiled.OutputSlot(node)
			if !ok {
				return deviceCacheTargetValue{}, errors.New("inference: cache target is not a compiled output")
			}
			shape, ok := tensor.WithTrailingExtent(node.Shape, capacity)
			if !ok {
				return deviceCacheTargetValue{}, errors.New("inference: cache capacity shape is invalid")
			}
			count, err := shape.Elements()
			if err != nil {
				return deviceCacheTargetValue{}, err
			}
			result := deviceCacheTargetValue{slot: slot, shape: node.Shape, capacity: shape, offset: plan.elements, enabled: true}
			if plan.elements, ok = checked.Add64(plan.elements, count); !ok {
				return deviceCacheTargetValue{}, errors.New("inference: cache storage extent overflows")
			}
			return result, nil
		}
		for layer := range graph.keys {
			// A layer over cells keeps its tokens in them, no cache value of its own.
			if r.cacheLayer(layer).SharedKV || r.holdsCells(layer) {
				continue
			}
			schema, err := r.scheduledSchema(layer, graph.pastTokens+graph.tokenCount)
			if err != nil {
				return nil, err
			}
			entry := &plan.layers[layer]
			if entry.key, err = target(graph.keys[layer], schema.Primary.Key); err != nil {
				return nil, err
			}
			if entry.value, err = target(graph.values[layer], schema.Primary.Value); err != nil {
				return nil, err
			}
			if layer >= len(graph.states) {
				continue
			}
			for _, name := range graph.states[layer].SortedNames() {
				state := graph.states[layer][name]
				if !state.Mode.TokenAligned() {
					continue
				}
				declared, ok := schema.State(name)
				if !ok || declared.Mode != state.Mode || !declared.Value.AcceptsTokenTarget(state.Mode, state.Value.Shape) {
					return nil, fmt.Errorf("inference: cache layer %d state %q differs from its token schema", layer, name)
				}
				value, err := target(state.Value, declared)
				if err != nil {
					return nil, err
				}
				if entry.states == nil {
					entry.states = make(map[model.CacheStateName]deviceCacheTargetValue)
				}
				entry.states[name] = value
			}
		}
		plans[branch] = plan
	}
	return plans, nil
}

// prepareDeviceCacheTargets chooses each branch's storage - its past's where an append writes it in place, otherwise a
// new one - and binds the graph's cache outputs to it; a QSA runner's storage holds the branch's QSA cells, its past's
// or a fork of their prefix, which the graph's QSA inputs are bound to.
func (r heldRunner) prepareDeviceCacheTargets(
	ctx context.Context,
	compiled *executor.CompiledGraph,
	inputs *executor.DeviceInputs,
	graphs []deviceBatchGraph,
	appends []deviceBatchAppend,
	plans []deviceCacheTargetPlan,
) (*executor.RetainedTargets, []*deviceCacheStorage, error) {
	targets := compiled.NewRetainedTargets()
	storages := make([]*deviceCacheStorage, len(graphs))
	used := make(map[*deviceCacheStorage]struct{})
	fail := func(cause error) (*executor.RetainedTargets, []*deviceCacheStorage, error) {
		return nil, nil, errors.Join(cause, releaseStorages(storages))
	}
	for branch, graph := range graphs {
		if branch >= len(plans) || len(plans[branch].layers) != len(graph.keys) {
			return fail(errors.New("inference: device cache target plan is invalid"))
		}
		past := appends[branch].Past
		var storage *deviceCacheStorage
		if reusable := r.reusableDeviceCacheStorage(past, plans[branch]); reusable != nil {
			if _, duplicate := used[past.storage]; !duplicate && past.storage.retainThrough(graph.pastTokens+graph.tokenCount) {
				storage = past.storage
				used[storage] = struct{}{}
			}
		}
		var group executor.DeviceValue
		if storage == nil && appends[branch].Window {
			// A verify window appends to its sequence's cells beside the live state it reads; it never forks them.
			return fail(errors.New("inference: a verify window's past does not hold its sequence's storage alone"))
		}
		if storage == nil {
			storage = &deviceCacheStorage{refs: 1, keys: make([]executor.DeviceValue, len(graph.keys)), values: make([]executor.DeviceValue, len(graph.values)), states: make([]deviceLayerStates, len(graph.states))}
			storages[branch] = storage
			if plans[branch].elements > 0 {
				shape, err := tensor.NewShape(plans[branch].elements)
				if err != nil {
					return fail(err)
				}
				// A BF16 cache keeps no state beside its keys and values (cacheTypeOf), so its every element is BF16.
				bytes, err := shape.Bytes(r.cacheType)
				if err != nil {
					return fail(err)
				}
				storage.buffer, err = r.cuda.AllocateDeviceBuffer(ctx, bytes)
				if err != nil {
					return fail(err)
				}
				group, err = storage.buffer.ValueAs(shape, r.cacheType)
				if err != nil {
					return fail(err)
				}
			}
		}
		storages[branch] = storage
		bind := func(target deviceCacheTargetValue, stored *executor.DeviceValue, storedType dtype.Type) error {
			if !target.enabled {
				return nil
			}
			if group.Pointer != 0 {
				var err error
				*stored, err = deviceCacheStorageView(group, target.offset, target.capacity, storedType)
				if err != nil {
					return err
				}
			}
			active := *stored
			active.Shape = target.shape
			return targets.SetSlot(target.slot, active)
		}
		for layer, target := range plans[branch].layers {
			if err := bind(target.key, &storage.keys[layer], r.cacheType); err != nil {
				return fail(err)
			}
			if err := bind(target.value, &storage.values[layer], r.cacheType); err != nil {
				return fail(err)
			}
			if len(target.states) != 0 && storage.states[layer] == nil {
				storage.states[layer] = make(deviceLayerStates, len(target.states))
			}
			for name, value := range target.states {
				state := storage.states[layer][name]
				state.Mode = model.CacheStateToken
				if err := bind(value, &state.Value, dtype.F32); err != nil {
					return fail(err)
				}
				storage.states[layer][name] = state
			}
		}
		if plans[branch].qsaCapacity != 0 {
			if err := r.prepareQSACells(ctx, compiled, inputs, storage, past, graph, plans[branch].qsaCapacity); err != nil {
				return fail(err)
			}
		}
		if plans[branch].cellCapacity != 0 {
			if err := r.prepareAttentionCells(ctx, compiled, inputs, storage, past, graph, plans[branch].cellCapacity); err != nil {
				return fail(err)
			}
		}
	}
	return targets, storages, nil
}

func deviceCacheStorageView(group executor.DeviceValue, offset uint64, shape tensor.Shape, stored dtype.Type) (executor.DeviceValue, error) {
	elements, err := shape.Elements()
	if err != nil {
		return executor.DeviceValue{}, err
	}
	view, err := group.SliceLastAxis(stored, offset, elements)
	if err != nil {
		return executor.DeviceValue{}, err
	}
	view.Shape = shape
	view.CapacityBytes, err = shape.Bytes(stored)
	return view, err
}

// deviceCacheStorageFits reports whether storage holds plan's targets, its keys and values stored as stored.
func deviceCacheStorageFits(storage *deviceCacheStorage, plan deviceCacheTargetPlan, stored dtype.Type) bool {
	if storage == nil || len(storage.keys) != len(plan.layers) || len(storage.values) != len(plan.layers) {
		return false
	}
	if plan.qsaCapacity != 0 && (storage.qsa == nil || storage.qsa.capacity != plan.qsaCapacity) {
		return false
	}
	if plan.cellCapacity != 0 && (storage.cells == nil || storage.cells.capacity != plan.cellCapacity) {
		return false
	}
	fits := func(target deviceCacheTargetValue, value executor.DeviceValue, stored dtype.Type) bool {
		if !target.enabled {
			return true
		}
		bytes, err := target.capacity.Bytes(stored)
		return err == nil && value.Pointer != 0 && bytes <= value.CapacityBytes
	}
	for layer, target := range plan.layers {
		if !fits(target.key, storage.keys[layer], stored) || !fits(target.value, storage.values[layer], stored) {
			return false
		}
		for name, value := range target.states {
			if layer >= len(storage.states) || !fits(value, storage.states[layer][name].Value, dtype.F32) {
				return false
			}
		}
	}
	return true
}

// deviceTokenRows is an append's token rows and the input that feeds them: the card gathers each sequence's row by its
// greedy feedback where the table is one the gather reads (F32, Q8_0), and looks the tokens' rows up otherwise.
//   - lookup is nil where feedback feeds the rows, selection nil where the lookup does
func deviceTokenRows(
	builder *tensor.Builder,
	prefix string,
	table *tensor.Tensor,
	tokens []uint32,
	feedback executor.DeviceValue,
	sequences uint64,
	deviceFeeds *tensor.InputBindings[driver.DevicePtr],
) (rows, selection, lookup *tensor.Tensor) {
	if feedback.Pointer == 0 || table.Type != dtype.F32 && table.Type != dtype.Q8_0 {
		lookup = builder.GetRows(table, tokens)
		return lookup, nil, lookup
	}
	selection = builder.Input(prefix+"selected_token", dtype.F32, tensor.MustShape(sequences))
	deviceFeeds.Add(selection, feedback.Pointer)
	return builder.GatherLast(table, selection), selection, nil
}

func (r heldRunner) buildDeviceCachedBatchBranch(
	ctx context.Context,
	builder *tensor.Builder,
	branch int,
	tokenIDs []tokenizer.TokenID,
	past *deviceKVCache,
	feedback executor.DeviceValue,
	sequences uint64,
	plan deviceOutputPlan,
	cacheWrite tensor.CacheWriteMode,
	hostFeeds map[*tensor.Tensor]reference.Value,
	deviceFeeds *tensor.InputBindings[driver.DevicePtr],
	checkpoints []uint32,
	projected *modelapi.ProjectedInputs,
	cells uint32,
	window bool,
	packed *cellBatch,
) (deviceBatchGraph, error) {
	fail := func(err error) (deviceBatchGraph, error) {
		return deviceBatchGraph{}, err
	}
	if projected == nil {
		projected = &modelapi.ProjectedInputs{}
	}
	if past.staleLive() {
		return fail(errQSAStaleLive)
	}
	if past.staleCells() {
		return fail(errCellsStale)
	}
	if r.spec.NonCausalAttention {
		return fail(errors.New("non-causal models do not support a device KV cache"))
	}
	if len(tokenIDs) == 0 {
		return fail(errors.New("token sequence is empty"))
	}
	var pastTokens, nextPosition uint32
	if past != nil {
		pastTokens = past.Tokens
		nextPosition = past.Position
		if len(past.Keys) != r.executionPlan().LayerCount() || len(past.Values) != r.executionPlan().LayerCount() {
			return fail(errors.New("device cache layer count differs"))
		}
	}
	if sequences == 0 || uint64(len(tokenIDs))%sequences != 0 {
		return fail(errors.New("packed sequence token count is invalid"))
	}
	tokensPerSequence := len(tokenIDs) / int(sequences)
	builder.SetGroupedQ8Columns(r.groupedQ8Columns(len(tokenIDs)))
	tokenIndices, err := r.vocab.TensorIndices(tokenIDs)
	if err != nil {
		return fail(err)
	}
	var positions []uint32
	if packed != nil {
		positions = packed.positions
	} else {
		sequence, err := r.planForwardIndices(tokenIndices[:tokensPerSequence], pastTokens, nextPosition)
		if err != nil {
			return fail(err)
		}
		positions = sequence.positions
	}
	// A projected prompt's tokens take the multi-axis positions its media were placed at, and the cache's next
	// position follows the largest of them, as the host's forward keeps it.
	var multiPositions *[tensor.MaxDimensions][]uint32
	var positionAfter uint32
	if projected.MultiAxisPositions != nil {
		axes := [tensor.MaxDimensions][]uint32(*projected.MultiAxisPositions)
		multiPositions, positions = &axes, axes[0]
		if positionAfter, err = projectedPositionAfter(*projected.MultiAxisPositions, nextPosition, projected.Continues()); err != nil {
			return fail(err)
		}
	}
	var positionRows []*tensor.Tensor
	prefix := fmt.Sprintf("seq.%d.", branch)
	embeddingTable, embeddingPointer, err := r.deviceInput(builder, r.weights.TokenEmbedding)
	if err != nil {
		return fail(err)
	}
	deviceFeeds.Add(embeddingTable, embeddingPointer)
	current, feedbackInput, tokenRowInput := deviceTokenRows(builder, prefix, embeddingTable, tokenIndices, feedback, sequences, deviceFeeds)
	// Raw-scaled media rows take the place of token rows already scaled, and are not scaled themselves, as the host's
	// forward reads them (applyScaledRawEmbeddingOverrides).
	program := r.program.Model.ProjectedInput()
	rawScaled := program.Overrides == model.EmbeddingOverrideRawScaled && len(projected.EmbeddingOverrides) > 0
	if scale := r.spec.InputEmbeddingScale(); rawScaled && scale != 1 {
		current = builder.Scale(current, scale)
	}
	var placedRows *tensor.Tensor
	if len(projected.EmbeddingOverrides) > 0 {
		current = overrideDeviceRows(builder, prefix, current, projected.EmbeddingOverrides, len(tokenIDs), hostFeeds)
		placedRows = current.Inputs[1]
	}
	if r.weights.PositionEmbedding != nil {
		repeatedPositions := make([]uint32, 0, len(positions)*int(sequences))
		for range sequences {
			repeatedPositions = append(repeatedPositions, positions...)
		}
		if positionErr := validateLearnedPositions(repeatedPositions, r.spec.ContextLength); positionErr != nil {
			return fail(positionErr)
		}
		positionTable, pointer, positionErr := r.deviceInput(builder, *r.weights.PositionEmbedding)
		if positionErr != nil {
			return fail(positionErr)
		}
		deviceFeeds.Add(positionTable, pointer)
		positionInput := builder.GetRows(positionTable, repeatedPositions)
		positionRows = append(positionRows, positionInput)
		current = builder.Add(current, positionInput)
	}
	if scale := r.spec.InputEmbeddingScale(); !rawScaled && scale != 1 {
		current = builder.Scale(current, scale)
	}
	if r.weights.TokenEmbeddingNorm != nil {
		normWeight, pointer, normErr := r.deviceInput(builder, *r.weights.TokenEmbeddingNorm)
		if normErr != nil {
			return fail(normErr)
		}
		deviceFeeds.Add(normWeight, pointer)
		var normBias *tensor.Tensor
		if r.weights.TokenEmbeddingNormBias != nil {
			normBias, pointer, normErr = r.deviceInput(builder, *r.weights.TokenEmbeddingNormBias)
			if normErr != nil {
				return fail(normErr)
			}
			deviceFeeds.Add(normBias, pointer)
		}
		current = r.program.Model.Normalization().Apply(builder, current, normWeight, normBias)
	}
	embeddingSkip := current
	if r.program.Model.Normalization().EmbeddingRMS {
		current = builder.RMSNorm(current, r.spec.RMSNormEpsilon)
		embeddingSkip = current
	}
	var perLayerInputs []*tensor.Tensor
	var perLayerRows *tensor.Tensor
	var loadInputs func() error
	if program.PerLayerEmbeddings {
		if r.weights.PerLayerTokenEmbedding == nil || r.weights.PerLayerModelProjection == nil ||
			r.weights.PerLayerProjectionNorm == nil {
			return fail(errors.New("per-layer input weights are incomplete"))
		}
		perLayerTable, pointer, inputErr := r.deviceInput(builder, *r.weights.PerLayerTokenEmbedding)
		if inputErr != nil {
			return fail(inputErr)
		}
		deviceFeeds.Add(perLayerTable, pointer)
		projection, pointer, inputErr := r.deviceInput(builder, *r.weights.PerLayerModelProjection)
		if inputErr != nil {
			return fail(inputErr)
		}
		deviceFeeds.Add(projection, pointer)
		norm, pointer, inputErr := r.deviceInput(builder, *r.weights.PerLayerProjectionNorm)
		if inputErr != nil {
			return fail(inputErr)
		}
		deviceFeeds.Add(norm, pointer)
		media := projectedRequestPlan{overridePolicy: program.Overrides, overrides: projected.EmbeddingOverrides}
		rows, inputErr := media.perLayerEmbeddingRows(tokenIndices, r.vocab.PAD)
		if inputErr != nil {
			return fail(inputErr)
		}
		perLayerRows = builder.GetRows(perLayerTable, rows)
		perLayerInputs, inputErr = r.program.Model.BuildPerLayerInputs(
			builder, current, perLayerRows, projection, norm,
		)
		if inputErr != nil {
			return fail(inputErr)
		}
	}
	// A media span read with bidirectional attention attends within itself both ways, as the host's forward reads it:
	// each token's block, or -1, is a side input of every layer that reads blocks. It is read only where the whole
	// prompt is read at once, from no cache, so no block is cut by a chunk or a cached prefix.
	var attentionBlocks *tensor.Tensor
	if projected.BlocksSplit() {
		return fail(errors.New("bidirectional attention blocks require the prompt read in one chunk"))
	}
	if len(projected.BidirectionalAttentionBlocks) > 0 {
		if sequences != tensor.SingletonExtent {
			return fail(errors.New("bidirectional attention blocks require one sequence"))
		}
		ids, blockErr := projectedAttentionBlockIDs(r.program.Model.ProjectedInput().AttentionBlocks, len(tokenIDs), pastTokens > 0, projected.BidirectionalAttentionBlocks)
		if blockErr != nil {
			return fail(blockErr)
		}
		shape := tensor.MustShape(uint64(len(ids)))
		attentionBlocks = builder.Input(prefix+"attention_block_ids", dtype.F32, shape)
		hostFeeds[attentionBlocks] = reference.Value{Shape: shape, Data: ids}
	}
	layers := r.executionPlan().LayerCount()
	keys := make([]*tensor.Tensor, layers)
	values := make([]*tensor.Tensor, layers)
	var streams *tensor.Tensor
	states := make([]deviceGraphStates, layers)
	layerCheckpoints := make([][]model.LayerCheckpoint, layers)
	cacheBindings := make([]layerGraphCacheInputs, layers)
	var qsaInputs, cellInputs [][]*tensor.Tensor
	var qsaPositions [][tensor.QSAPositionAxes]uint32
	var qsaStageCapacity uint32
	if r.cellsRunner() && (cells == 0 || sequences != tensor.SingletonExtent && packed == nil) {
		return fail(errors.New("cell layers take one sequence's cells at a capacity"))
	}
	if r.cellLayers != nil {
		cellInputs = make([][]*tensor.Tensor, layers)
	}
	if r.qsaLayers != nil {
		qsaInputs = make([][]*tensor.Tensor, layers)
		// A multi-row span can replay at a different prefix. Keep the fallback
		// bound in that graph. In-place windows always use the decode kernels.
		first := pastTokens
		if plan.span() {
			first = 0
		}
		if !window && tensor.QSAStreamNeedsStage(first, uint32(tokensPerSequence), r.qsaSlots(cells)) {
			qsaStageCapacity = cells
		}
		if multiPositions != nil {
			qsaPositions = make([][tensor.QSAPositionAxes]uint32, tokensPerSequence)
			for index := range qsaPositions {
				for axis := range tensor.QSAPositionAxes {
					qsaPositions[index][axis] = multiPositions[axis][index]
				}
			}
		}
	}
	// A verify window reads its layers' fixed state where it sits and keeps their rows for its commit; its one-token
	// form's kept count and its QSA layers' tail snapshots are the runner's (qsa_window.go).
	var windowRows []model.LayerWindow
	var windowOne *tensor.Tensor
	if window {
		if !r.cellsRunner() || sequences != tensor.SingletonExtent || len(checkpoints) != 0 || tokensPerSequence > tensor.GatedDeltaWindowTokens {
			return fail(errors.New("a verify window takes a cell runner's one sequence of at most its most tokens, without checkpoints"))
		}
		control, controlErr := r.qsaWindowControl(ctx)
		if controlErr != nil {
			return fail(controlErr)
		}
		windowRows = make([]model.LayerWindow, layers)
		windowOne = builder.Input(prefix+"window_one", dtype.I32, control.one.Shape)
		*deviceFeeds = append(*deviceFeeds, tensor.InputBinding[driver.DevicePtr]{Node: windowOne, Value: control.one.Pointer})
	}
	var positionFeeds []*tensor.Tensor
	var ngramEmbedding, ngramHistory *tensor.Tensor
	decodeCatalog := plan.is(deviceOutputGreedy) && tokensPerSequence == 1 && r.decodeWeights != nil
	bindLayerTensor := modeldevice.DeviceTensorBinder(r.deviceInput)
	if decodeCatalog {
		bindLayerTensor = r.decodeDeviceInput
	}
	loop, shared, err := r.weights.BindLoop(func(info gguf.TensorInfo) (*tensor.Tensor, error) {
		node, ptr, err := bindLayerTensor(builder, info)
		if err == nil {
			deviceFeeds.Add(node, ptr)
		}
		return node, err
	})
	if err != nil {
		return fail(err)
	}
	var taps []*tensor.Tensor
	encoder := plan.encoder
	if encoder != nil {
		encoder.tap(builder, r.spec, 0, current)
		layers = encoder.limit
	}
	for layerIndex := range layers {
		if plan.tapLayers.wants(layerIndex) {
			taps = append(taps, current)
		}
		program, planErr := r.executionPlan().LayerProgram(uint32(layerIndex))
		if planErr != nil {
			return fail(planErr)
		}
		plan := program.Layer()
		storage := r.cacheVisit(layerIndex, plan)
		var graphWeights model.LayerGraphWeights
		var layerErr error
		if loop != nil {
			graphWeights = shared[plan.Layer]
		} else {
			var layerFeeds tensor.InputBindings[driver.DevicePtr]
			graphWeights, layerFeeds, layerErr = modeldevice.BindDeviceLayerGraphInputs(builder, r.weights.Layers[layerIndex], bindLayerTensor)
			if layerErr != nil {
				return fail(layerErr)
			}
			*deviceFeeds = append(*deviceFeeds, layerFeeds...)
		}
		sideInputs := layerSideInputs{embeddingSkip: embeddingSkip, multiPositions: projected.MultiAxisPositions, attentionBlock: attentionBlocks}
		if len(perLayerInputs) > 0 {
			sideInputs.perLayerInput = perLayerInputs[layerIndex]
		}
		boundSideInputs, sideErr := bindLayerSideInputs(
			builder, r.spec, positions, plan, hostFeeds, &graphWeights, sideInputs,
		)
		if sideErr != nil {
			return fail(sideErr)
		}
		if boundSideInputs.currentPositions != nil {
			positionFeeds = append(positionFeeds, boundSideInputs.currentPositions)
		}
		cacheInputs := layerGraphCacheInputs{states: make(model.CacheStates[*tensor.Tensor])}
		var cellBinding *model.CellBinding
		switch {
		case r.holdsCells(layerIndex):
			// A layer over cells reads and appends them in place and takes no cache value as an input.
			kvHeads, width, _ := program.AttentionCells()
			pages, _ := r.cellPoolPages(layerIndex, cells)
			state, nodes := cellStateInputs(builder, func(suffix string) string {
				return prefix + fmt.Sprintf("blk.%d.%s", layerIndex, suffix)
			}, kvHeads, width, cells, pages*tensor.CellPageCells)
			if packed != nil {
				state.Rows = &packed.rows
			}
			cellInputs[layerIndex] = nodes
			cellBinding = &model.CellBinding{State: state, Capacity: cells, FirstCell: pastTokens}
			// A windowed layer reads its blocks as the masked attention does: each token of a block to the block's end.
			// Its window still begins where its own cell's does (cellReach).
			if attentionBlocks != nil && plan.AttentionGraph.Window != tensor.FirstOffset {
				cellBinding.Reach = cellReach(pastTokens, len(tokenIDs), projected.BidirectionalAttentionBlocks)
			}
		case storage.SharedKV && !plan.SharedKV:
			cacheInputs = cacheBindings[storage.KVSource]
		case plan.SharedKV:
			cacheInputs.key, cacheInputs.value = keys[plan.KVSource], values[plan.KVSource]
		default:
			cacheInputs, layerErr = r.deviceBatchLayerCacheInputs(
				builder, prefix, layerIndex, past, hostFeeds, deviceFeeds,
			)
			if layerErr != nil {
				return fail(layerErr)
			}
			cacheBindings[layerIndex] = cacheInputs
		}

		var layerHistory *tensor.Tensor
		if n := r.spec.NGram; n != nil && n.Layer == uint32(layerIndex) {
			if sequences != tensor.SingletonExtent {
				return fail(errors.New("ngram embedding requires one sequence"))
			}
			history, historyErr := r.deviceNGramHistory(ctx, past)
			if historyErr != nil {
				return fail(historyErr)
			}
			graphWeights.PerLayerInput, layerHistory, loadInputs, layerErr = r.planNGramGraphInputs(ctx, builder, tokenIndices, history, hostFeeds)
			if layerErr != nil {
				return fail(layerErr)
			}
			ngramEmbedding, ngramHistory = graphWeights.PerLayerInput, layerHistory
		}
		current = addDeepstackRows(builder, prefix+fmt.Sprintf("blk.%d.deepstack_input", layerIndex), current, plan.DeepstackBefore, projected.DeepstackEmbeddings, hostFeeds)
		var qsa *model.QSABinding
		if r.holdsQSA(layerIndex) {
			state, nodes := qsaStateInputs(builder, func(suffix string) string {
				return prefix + fmt.Sprintf("blk.%d.%s", layerIndex, suffix)
			}, cells, r.qsaSlots(cells), qsaStageCapacity != 0)
			qsaInputs[layerIndex] = nodes
			qsa = &model.QSABinding{State: state, Capacity: cells, FirstCell: pastTokens}
		}
		var windowBinding *model.WindowBinding
		if window {
			windowBinding = &model.WindowBinding{One: windowOne}
			if r.holdsQSA(layerIndex) {
				snapshot := r.qsaWindow.snapshots[layerIndex]
				windowBinding.Snapshot = builder.Input(prefix+fmt.Sprintf("blk.%d.window_snapshot", layerIndex), dtype.F32, snapshot.Shape)
				*deviceFeeds = append(*deviceFeeds, tensor.InputBinding[driver.DevicePtr]{Node: windowBinding.Snapshot, Value: snapshot.Pointer})
			}
		}
		block := model.CachedBlockContext{
			NGramHistory: layerHistory, MultiPositions: multiPositions,
			Builder: builder, Input: current, Positions: positions, TokenRows: tokenIndices,
			PastKey: cacheInputs.key, PastValue: cacheInputs.value,
			PastStates:       cacheInputs.states,
			CurrentPositions: boundSideInputs.currentPositions,
			PerLayerInput:    graphWeights.PerLayerInput,
			Layer:            plan.Layer, Recurrent: plan.Recurrent, Loop: loop,
			CacheWrite: cacheWrite, Sequences: sequences, Checkpoints: checkpoints,
			QSA: qsa, Cells: cellBinding, Window: windowBinding,
		}
		var result model.DenseBlockResult
		var buildErr error
		switch {
		case packed != nil && cellBinding != nil:
			// Attention sees one flat token axis with independent page ranges and rotary positions.
			block.Sequences = 1
			result, buildErr = program.Build(block, graphWeights)
		case packed != nil && packed.prompt:
			result, buildErr = packed.promptLayer(program, block, graphWeights)
		default:
			if packed != nil {
				// The recurrent scan keeps its sequence axis and advances one token per state.
				block.Positions = positions[:1]
			}
			result, buildErr = program.Build(block, graphWeights)
		}
		if buildErr != nil {
			return fail(buildErr)
		}
		current, streams = r.control.Apply(builder, hostFeeds, prefix, layerIndex+1, result.Output), result.Streams
		current = addDeepstackRows(builder, prefix+fmt.Sprintf("blk.%d.deepstack_output", layerIndex), current, plan.DeepstackAfter, projected.DeepstackEmbeddings, hostFeeds)
		if encoder != nil {
			encoder.tap(builder, r.spec, layerIndex+1, current)
			if encoder.readout != nil && layerIndex+1 == layers && r.spec.GatedHyper() {
				if err := encoder.mixStreams(builder, r.spec, graphWeights); err != nil {
					return fail(err)
				}
			}
		}
		keys[layerIndex], values[layerIndex] = result.Key, result.Value
		// A prompt without a past writes its F32 keys and values to a BF16 cache as BF16; an append writes them so itself.
		if r.cacheType == dtype.BF16 && result.Key != nil && result.Key.Type == dtype.F32 {
			keys[layerIndex], values[layerIndex] = builder.StoreCache(result.Key, r.cacheType), builder.StoreCache(result.Value, r.cacheType)
		}
		if storage.SharedKV && !plan.SharedKV {
			keys[storage.KVSource], values[storage.KVSource] = keys[layerIndex], values[layerIndex]
			keys[layerIndex], values[layerIndex] = nil, nil
		}
		states[layerIndex] = result.States
		layerCheckpoints[layerIndex] = result.Checkpoints
		if window {
			windowRows[layerIndex] = result.Window
		}
	}
	if encoder != nil {
		// Attention still needs its cells during this call. No cache,
		// draft streams, normalization or logit projection survives it.
		return deviceBatchGraph{
			loadInputs: loadInputs, qsaInputs: qsaInputs, qsaStageCapacity: qsaStageCapacity,
			qsaPositions: qsaPositions, cellInputs: cellInputs, tokenCount: uint32(tokensPerSequence),
			nextPosition: nextPosition, positionAfter: positionAfter, sequences: uint32(sequences),
		}, builder.Err()
	}
	// Span plans retain the pre-output-norm hidden rows: the NextN draft
	// head normalizes the trunk hidden itself, so speculation seeds from
	// the un-normed rows. A hyper-connection trunk's draft head reads the
	// residual streams its head mixed, so those are the rows it keeps.
	preNormHidden := current
	if streams != nil {
		preNormHidden = streams
	}
	current, err = r.applyDeviceOutputNorm(builder, current, deviceFeeds)
	if err != nil {
		return fail(err)
	}
	outputInfo := r.outputTensor()
	var outputTable *tensor.Tensor
	var outputPointer driver.DevicePtr
	if decodeCatalog {
		outputTable, outputPointer, err = r.decodeDeviceInput(builder, outputInfo)
	} else {
		outputTable, outputPointer, err = r.deviceInput(builder, outputInfo)
	}
	if err != nil {
		return fail(err)
	}
	deviceFeeds.Add(outputTable, outputPointer)
	width := uint64(r.spec.EmbeddingLength)
	hiddenElements, err := current.Shape.Elements()
	if err != nil {
		return fail(err)
	}
	lastHidden := current
	if plan.span() {
		if sequences != 1 {
			return fail(errors.New("span output selection requires one sequence"))
		}
	} else if packed != nil && packed.prompt {
		lastHidden = builder.GetRows(current, packed.last)
	} else if sequences == 1 {
		lastHidden = builder.FlatSlice(current, hiddenElements-width, width, 1)
	} else if tokensPerSequence != 1 {
		return fail(errors.New("packed output selection requires one token per sequence"))
	}
	logits := builder.MulMat(outputTable, lastHidden)
	if r.weights.OutputBias != nil {
		bias, pointer, biasErr := r.deviceInput(builder, *r.weights.OutputBias)
		if biasErr != nil {
			return fail(biasErr)
		}
		deviceFeeds.Add(bias, pointer)
		logits = builder.Add(logits, bias)
	}
	if scale := r.spec.OutputLogitMultiplier(); scale != 1 {
		logits = builder.Scale(logits, scale)
	}
	selection, candidates := plan.reduce(builder, logits)
	var spanHidden *tensor.Tensor
	switch {
	case plan.span() || plan.streams:
		spanHidden = preNormHidden
	case plan.hidden:
		spanHidden = current
	}
	if window {
		if r.qsaWindowLayouts == nil {
			r.qsaWindowLayouts = make(map[int][]model.LayerWindow)
		}
		r.qsaWindowLayouts[tokensPerSequence] = windowRows
	}
	return deviceBatchGraph{
		loadInputs: loadInputs, taps: append(taps, plan.loopTaps(loop)...),
		logits: logits, selection: selection, candidates: candidates, feedback: feedbackInput,
		hidden: spanHidden, tokenInput: tokenRowInput, ownRow: placedRows, perLayerRows: perLayerRows, positionRows: positionRows,
		positionFeeds: positionFeeds, ngramEmbedding: ngramEmbedding, ngramHistory: ngramHistory,
		keys: keys, values: values, states: states, cacheInputs: cacheBindings,
		qsaInputs: qsaInputs, qsaStageCapacity: qsaStageCapacity, qsaPositions: qsaPositions, cellInputs: cellInputs,
		checkpointTokens: checkpoints, checkpoints: layerCheckpoints,
		pastTokens: pastTokens, nextPosition: nextPosition, positionAfter: positionAfter,
		tokenCount: uint32(tokensPerSequence), sequences: uint32(sequences), window: windowRows,
	}, nil
}

func (r heldRunner) deviceBatchLayerCacheInputs(
	builder *tensor.Builder,
	prefix string,
	layerIndex int,
	past *deviceKVCache,
	hostFeeds map[*tensor.Tensor]reference.Value,
	deviceFeeds *tensor.InputBindings[driver.DevicePtr],
) (layerGraphCacheInputs, error) {
	name := func(suffix string) string {
		return prefix + fmt.Sprintf("blk.%d.%s", layerIndex, suffix)
	}
	inputDevice := func(suffix string, value executor.DeviceValue) *tensor.Tensor {
		// The keys and values are read at the cache's type, its states at F32.
		stored := dtype.F32
		if suffix == cacheKeyInputName || suffix == cacheValueInputName {
			stored = r.cacheType
		}
		input := builder.Input(name(suffix), stored, value.Shape)
		deviceFeeds.Add(input, value.Pointer)
		return input
	}
	inputZero := func(suffix string, shape tensor.Shape) *tensor.Tensor {
		input := builder.Input(name(suffix), dtype.F32, shape)
		hostFeeds[input] = reference.ZeroValue(shape)
		return input
	}
	schema, err := r.scheduledSchema(layerIndex, 0)
	if err != nil {
		return layerGraphCacheInputs{}, err
	}
	var source *layerCacheSource[executor.DeviceValue]
	if past != nil {
		var states deviceLayerStates
		if layerIndex < len(past.States) {
			states = past.States[layerIndex]
		}
		key, value := past.Keys[layerIndex], past.Values[layerIndex]
		if capacity, fixed := builder.CacheSourceCapacity(); fixed {
			if schema.Primary.Key.Mode.TokenAligned() {
				key.Shape.Dims[key.Shape.Rank-1] = uint64(capacity)
			}
			if schema.Primary.Value.Mode.TokenAligned() {
				value.Shape.Dims[value.Shape.Rank-1] = uint64(capacity)
			}
			states = states.Clone()
			for name, state := range states {
				if state.Mode.TokenAligned() {
					state.Value.Shape.Dims[state.Value.Shape.Rank-1] = uint64(capacity)
					states[name] = state
				}
			}
		}
		source = &layerCacheSource[executor.DeviceValue]{
			primary: model.NewCachePair(key, value),
			states:  states,
		}
	}
	return r.editedInputs(builder, layerIndex, bindLayerGraphCacheInputs(schema, source, inputDevice, inputZero)), nil
}

// rebuildDeviceCachePages cuts the cache's keys and values, stored as stored, into the session's pages.
func rebuildDeviceCachePages(
	cache *deviceKVCache,
	session recipe.SessionPolicy,
	stored dtype.Type,
) error {
	if cache == nil {
		return errors.New("inference: device cache is nil")
	}
	pageTokens := cachePageTokens(cache.Tokens, session)
	if pageTokens == 0 {
		cache.Pages = nil
		return nil
	}
	pageCount := int(cache.Tokens / pageTokens)
	if cache.Tokens%pageTokens != 0 {
		pageCount++
	}
	if cap(cache.Pages) < pageCount {
		cache.Pages = make([]deviceKVPage, pageCount)
	} else {
		cache.Pages = cache.Pages[:pageCount]
	}
	pageIndex := 0
	for start := uint32(0); start < cache.Tokens; start += pageTokens {
		count := pageTokens
		if remaining := cache.Tokens - start; remaining < count {
			count = remaining
		}
		page := &cache.Pages[pageIndex]
		page.Start, page.Tokens = start, count
		page.Keys = resizeDeviceValues(page.Keys, len(cache.Keys))
		page.Values = resizeDeviceValues(page.Values, len(cache.Values))
		for layer := range cache.Keys {
			var err error
			page.Keys[layer], err = cache.Keys[layer].SliceLastAxisIfExtent(
				stored, uint64(start), uint64(count), uint64(cache.Tokens),
			)
			if err != nil {
				return fmt.Errorf("inference: device cache key layer %d page: %w", layer, err)
			}
			page.Values[layer], err = cache.Values[layer].SliceLastAxisIfExtent(
				stored, uint64(start), uint64(count), uint64(cache.Tokens),
			)
			if err != nil {
				return fmt.Errorf("inference: device cache value layer %d page: %w", layer, err)
			}
		}
		pageIndex++
	}
	return nil
}

// downloadDeviceCache reads a device cache back into the host cache layout.
//   - each tensor's active tokens are one block from its pointer because the token axis is outermost, so a read is one copy per tensor
//   - a shared-KV layer holds its source layer's key and value, as the host forward stores them
func (r heldRunner) downloadDeviceCache(ctx context.Context, cache *deviceKVCache) (*KVCache, error) {
	if r.cellsRunner() {
		return nil, errQSAHostCache
	}
	if cache == nil || len(cache.Keys) != r.executionPlan().LayerCount() || len(cache.Values) != len(cache.Keys) {
		return nil, errors.New("inference: device cache layer count differs")
	}
	reads := make([]executor.DeviceValue, 0, tensor.PairedExtent*len(cache.Keys))
	for layer := range cache.Keys {
		if !r.cacheLayer(layer).SharedKV {
			reads = append(reads, cache.Keys[layer], cache.Values[layer])
		}
	}
	type stateSlot struct {
		layer int
		name  model.CacheStateName
		mode  CacheStateMode
	}
	primaries := len(reads)
	var states []stateSlot
	for layer, layerStates := range cache.States {
		for _, name := range layerStates.SortedNames() {
			states = append(states, stateSlot{layer: layer, name: name, mode: layerStates[name].Mode})
			reads = append(reads, layerStates[name].Value)
		}
	}
	// The keys and values read at the cache's type, the states at F32.
	stored := make([]dtype.Type, len(reads))
	for index := range stored {
		stored[index] = dtype.F32
		if index < primaries {
			stored[index] = r.cacheType
		}
	}
	data, err := r.cuda.ReadDeviceValuesAs(ctx, reads, stored)
	if err != nil {
		return nil, err
	}
	host := &KVCache{controlSignature: r.control.Signature(), Layers: make([]LayerCache, len(cache.Keys)), Tokens: cache.Tokens, Position: cache.Position}
	read := 0
	for layer := range host.Layers {
		if plan := r.cacheLayer(layer); plan.SharedKV {
			host.Layers[layer].Key, host.Layers[layer].Value = host.Layers[plan.KVSource].Key, host.Layers[plan.KVSource].Value
			continue
		}
		host.Layers[layer].Key = reference.Value{Shape: reads[read].Shape, Data: data[read]}
		host.Layers[layer].Value = reference.Value{Shape: reads[read+1].Shape, Data: data[read+1]}
		read += tensor.PairedExtent
	}
	for index, slot := range states {
		if host.Layers[slot.layer].States == nil {
			host.Layers[slot.layer].States = make(LayerStates)
		}
		value := reference.Value{Shape: reads[primaries+index].Shape, Data: data[primaries+index]}
		host.Layers[slot.layer].States[slot.name] = LayerState{Mode: slot.mode, Value: value}
	}
	return host, nil
}

// uploadDeviceCache places a host cache on the device as a cache a decode appends to.
//   - one buffer holds every tensor, and the cache's storage owns it
//   - token-aligned values get cachePageCapacity rows for bounded append
//   - fixed values keep their exact shapes
//   - a shared-KV layer aliases its source layer, as a device forward does
func (r heldRunner) uploadDeviceCache(ctx context.Context, host *KVCache) (*deviceKVCache, error) {
	if r.cellsRunner() {
		return nil, errQSAHostCache
	}
	if host == nil || len(host.Layers) != r.executionPlan().LayerCount() || host.controlSignature != r.control.Signature() {
		return nil, errors.New("inference: host cache layer count or residual control differs from the device")
	}
	capacity := uint64(cachePageCapacity(host.Tokens, r.spec.ContextLength, r.program.Decode.Session))
	layers := len(host.Layers)
	cache := &deviceKVCache{
		Keys: make([]executor.DeviceValue, layers), Values: make([]executor.DeviceValue, layers),
		States: make([]deviceLayerStates, layers), Tokens: host.Tokens, Position: effectiveCachePosition(host),
	}
	storage := &deviceCacheStorage{
		refs: 1, keys: make([]executor.DeviceValue, layers), values: make([]executor.DeviceValue, layers), states: make([]deviceLayerStates, layers),
	}
	// placement holds one host tensor, its allocated shape, offset and stored type, and where its views go.
	type placement struct {
		value     reference.Value
		allocated tensor.Shape
		offset    uint64
		stored    dtype.Type
		assign    func(active, allocated executor.DeviceValue)
	}
	var placements []placement
	var elements uint64
	place := func(value reference.Value, allocated tensor.Shape, stored dtype.Type, assign func(active, allocated executor.DeviceValue)) error {
		count, err := allocated.Elements()
		if err != nil {
			return err
		}
		placements = append(placements, placement{value: value, allocated: allocated, offset: elements, stored: stored, assign: assign})
		var fits bool
		if elements, fits = checked.Add64(elements, count); !fits {
			return errors.New("inference: uploaded cache extent overflows")
		}
		return nil
	}
	for layer, layerCache := range host.Layers {
		if r.cacheLayer(layer).SharedKV {
			continue
		}
		schema, err := r.scheduledSchema(layer, host.Tokens)
		if err != nil {
			return nil, err
		}
		for _, primary := range []struct {
			value          reference.Value
			schema         model.CacheState[model.CacheValueSchema]
			active, stored *executor.DeviceValue
		}{
			{layerCache.Key, schema.Primary.Key, &cache.Keys[layer], &storage.keys[layer]},
			{layerCache.Value, schema.Primary.Value, &cache.Values[layer], &storage.values[layer]},
		} {
			allocated, target := primary.value.Shape, primary.schema.Value.AcceptsTokenTarget(primary.schema.Mode, primary.value.Shape)
			if target {
				allocated, _ = tensor.WithTrailingExtent(allocated, capacity)
			}
			if err := place(primary.value, allocated, r.cacheType, func(active, allocated executor.DeviceValue) {
				*primary.active = active
				if target {
					*primary.stored = allocated
				}
			}); err != nil {
				return nil, err
			}
		}
		if len(layerCache.States) != 0 {
			cache.States[layer] = make(deviceLayerStates, len(layerCache.States))
			storage.states[layer] = make(deviceLayerStates, len(layerCache.States))
		}
		for _, name := range layerCache.States.SortedNames() {
			state := layerCache.States[name]
			allocated := state.Value.Shape
			if state.Mode.TokenAligned() {
				declared, ok := schema.State(name)
				if !ok || declared.Mode != state.Mode || !declared.Value.AcceptsTokenTarget(state.Mode, allocated) {
					return nil, fmt.Errorf("inference: uploaded layer %d state %q differs from its token schema", layer, name)
				}
				allocated, _ = tensor.WithTrailingExtent(allocated, capacity)
			}
			if err := place(state.Value, allocated, dtype.F32, func(active, allocated executor.DeviceValue) {
				cache.States[layer][name] = deviceLayerState{Mode: state.Mode, Value: active}
				if state.Mode.TokenAligned() {
					storage.states[layer][name] = deviceLayerState{Mode: state.Mode, Value: allocated}
				}
			}); err != nil {
				return nil, err
			}
		}
	}
	if elements == 0 {
		return nil, errors.New("inference: host cache holds no device tensor")
	}
	shape, err := tensor.NewShape(elements)
	if err != nil {
		return nil, err
	}
	// A BF16 cache keeps no state beside its keys and values (cacheTypeOf), so its every element is BF16.
	bytes, err := shape.Bytes(r.cacheType)
	if err != nil {
		return nil, err
	}
	if storage.buffer, err = r.cuda.AllocateDeviceBuffer(ctx, bytes); err != nil {
		return nil, err
	}
	cache.storage = storage
	group, err := storage.buffer.ValueAs(shape, r.cacheType)
	writes := make([]executor.DeviceValue, len(placements))
	data := make([][]float32, len(placements))
	stored := make([]dtype.Type, len(placements))
	for index := 0; err == nil && index < len(placements); index++ {
		item := placements[index]
		var allocated executor.DeviceValue
		if allocated, err = deviceCacheStorageView(group, item.offset, item.allocated, item.stored); err == nil {
			writes[index], data[index], stored[index] = allocated, item.value.Data, item.stored
			writes[index].Shape = item.value.Shape
			item.assign(writes[index], allocated)
		}
	}
	if err == nil {
		err = r.cuda.WriteDeviceValuesAs(ctx, writes, data, stored)
	}
	if err != nil {
		return nil, errors.Join(err, cache.Release())
	}
	for layer := range cache.Keys {
		if plan := r.cacheLayer(layer); plan.SharedKV {
			cache.Keys[layer], cache.Values[layer] = cache.Keys[plan.KVSource], cache.Values[plan.KVSource]
		}
	}
	if err := rebuildDeviceCachePages(cache, r.program.Decode.Session, r.cacheType); err != nil {
		return nil, errors.Join(err, cache.Release())
	}
	return cache, nil
}

func resizeDeviceValues(values []executor.DeviceValue, count int) []executor.DeviceValue {
	if cap(values) < count {
		return make([]executor.DeviceValue, count)
	}
	return values[:count]
}

// releaseStorages releases each of a failed step's cache storages, after the context that ran it, and joins what
// their releases answer.
func releaseStorages(storages []*deviceCacheStorage) error {
	errs := make([]error, len(storages))
	for i, storage := range storages {
		errs[i] = storage.release()
	}
	return errors.Join(errs...)
}
