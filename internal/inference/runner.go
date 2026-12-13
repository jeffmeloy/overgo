package inference

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modeldevice"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/strataspec"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

type TokenEvent struct {
	ID    tokenizer.TokenID
	Piece string
	Index int
	// Logits: transient view of pre-sampling logits for this token
	// Callers must copy it if they retain it after callback returns
	Logits              []float32
	SelectedProbability float64
	TopProbabilities    []sampling.TokenProbability
}

// TokenEventDecoder supplies protocol text for callbacks and stop filtering.
// It does not change token IDs, sampling, or the returned detokenized sequence.
type TokenEventDecoder func(tokenizer.TokenID) (string, error)

type PromptEvaluation struct {
	Tokens   int
	Cached   int
	Duration time.Duration
}

// Usage is the token accounting a generator that tokenizes elsewhere (a
// hosted provider) reports for one generation; a local runner reports
// none, its counts being the caller's own token ids.
type Usage struct {
	PromptTokens     int
	CompletionTokens int
}

type GenerateOptions struct {
	MaxNewTokens int
	Sampler      *sampling.Sampler
	// OnUsage receives the provider's token accounting when a generation
	// carries one; absent for local runners.
	OnUsage func(Usage)
	// ContinueAfterEOG keeps sampled EOG tokens and continues to MaxNewTokens.
	// Intended for fixed-budget measurements; callbacks, cancellation and explicit
	// stop sequences still stop generation. The default preserves natural stopping.
	ContinueAfterEOG bool
	// DeviceGreedy: device argmax; TokenEvent.Logits omitted.
	DeviceGreedy bool
	// SpeculativeDecode: NextN MTP speculation under raw-greedy device
	// decode — several emissions per trunk weight read. A model's own draft
	// head is opt-in; a runner opened with a draft speculates by default.
	SpeculativeDecode bool
	// PlainDecode decodes a token a step though the runner holds an attached draft.
	PlainDecode bool
	// StrataRound decodes a greedy request through Strata's decode round (strata-port/decode) where the model is at
	// Flash-Next's geometry; off, the runner decodes as before.
	StrataRound bool
	// OnDraftSpan: each speculative verify span's drafted tokens and how
	// many of them the trunk accepted.
	OnDraftSpan func(drafted, accepted int)
	// DeviceTopK: exact bounded sampling; TokenEvent.Logits omitted.
	DeviceTopK        bool
	OnToken           func(TokenEvent) error
	TokenEventDecoder TokenEventDecoder
	// ShouldStop: evaluated after OnToken and after sampled piece has
	// been appended to generated text; Returning true ends generation
	// successfully while retaining that token
	ShouldStop func(TokenEvent) bool
	// PostSamplingProbabilities: requests top N normalized candidates after
	// configured sampler chain; Zero disables this instrumentation
	PostSamplingProbabilities int
	ParseSpecial              bool
	StopSequences             []string
	// PromptTokenIDs, when non-nil, replaces text tokenization with this exact
	// caller-owned prompt sequence; No BOS/EOS token is inserted implicitly
	PromptTokenIDs []tokenizer.TokenID
	// PenaltiesFrom is where in the generation's tokens its sampler's repetition, presence and frequency penalties
	// start reading: 0 reads its prompt too, as llama.cpp's penalties do, and the prompt's length only what it writes,
	// as ComfyUI's TextGenerate penalizes (the MOSS Ultra workflow's enhancer, moss-ultra-sections/prompt-modes).
	PenaltiesFrom int
	// ContextShift: permits generation to discard oldest attention KV
	// entries when active cache reaches model context length; Absolute
	// token positions and hybrid recurrent state are preserved
	ContextShift bool
	// KeepTokens: preserves this many initial prompt tokens when ContextShift
	// compacts full host cache; Minus one preserves as much of initial
	// prompt as context permits
	KeepTokens int
	// DiscardTokens: controls how many entries after KeepTokens are removed per
	// context shift; Zero uses half of discardable cache, matching
	// native server convention
	DiscardTokens int
	// CachePrompt: retains evaluated prompt state for later request whose
	// token sequence has this prompt as prefix
	CachePrompt bool
	// MinCacheReuse: requires at least this many matching prefix tokens before
	// retained prompt is reused
	MinCacheReuse     int
	OnPromptEvaluated func(PromptEvaluation)
	LoRA              []LoRAScale
	LoRAConfigured    bool
	// ProjectedInputs: prompt-only soft-token/MRoPE/deepstack payload.
	ProjectedInputs *ProjectedInputs
}

type LayerCache struct {
	Key   reference.Value
	Value reference.Value
	// States: persistent architecture-specific tensors.
	States LayerStates
	// Auxiliary: transient forward-pass state.
	Auxiliary *reference.Value
}

// CacheStateMode: serialized range-edit behavior.
type CacheStateMode = model.CacheStateMode

const (
	CacheStateFixed = model.CacheStateFixed
	CacheStateToken = model.CacheStateToken
)

// LayerState: named persistent tensor.
type LayerState = model.CacheState[reference.Value]

// LayerStates: named persistent tensor collection.
type LayerStates = model.CacheStates[reference.Value]

type KVCache struct {
	Layers []LayerCache
	// SparseTopK: transient sparse-attention MTP handoff.
	SparseTopK *reference.Value
	// Tokens: number of active attention tokens retained in Layers
	Tokens uint32
	// Position: absolute position assigned to next appended token
	// can exceed Tokens after attention-cache prefix has been removed
	Position uint32
}

// EncoderDecoderSession: encoder state plus decoder cache.
type EncoderDecoderSession struct {
	Encoder reference.Value
	Cache   *KVCache
}

// EmbeddingOverride: projected replacement for one chunk-local token.
type EmbeddingOverride struct {
	TokenIndex uint32
	Embedding  []float32
}

// MultiAxisPositions: temporal, height, width, extra MRoPE coordinates.
type MultiAxisPositions [4][]uint32

// AttentionBlock: half-open prompt range with bidirectional intra-block attention.
type AttentionBlock struct {
	Start uint32 `json:"start"`
	End   uint32 `json:"end"`
}

// ProjectedInputs: projected streams, positions, and optional attention blocks.
type ProjectedInputs struct {
	EmbeddingOverrides           []EmbeddingOverride
	MultiAxisPositions           *MultiAxisPositions
	DeepstackEmbeddings          []reference.Value
	BidirectionalAttentionBlocks []AttentionBlock
	VisualExpertBlocks           []AttentionBlock
	// continues marks the inputs of a chunk after a prompt's first (span): its cache is the prompt's own, read so far.
	continues bool
	// blocksSplit marks a chunk (span) that does not hold every bidirectional block of its prompt whole, which no
	// device prompt reads: a block cut by a chunk would attend only backwards across the cut.
	blocksSplit bool
}

// preparedModel: loaded assets; model-wide execution config.
type preparedModel struct {
	file                *gguf.File
	path                string
	spec                model.Spec
	program             modelrecipe.Plan
	runtimePolicy       modelrecipe.RuntimePolicy
	realizedResidency   recipe.RealizedResidency
	modelState          modelrecipe.ModelState
	weights             model.Weights
	vocab               *tokenizer.Vocab
	hostWeights         *model.HostTensorStore
	outputBias          []float32
	outputExclusions    []tokenizer.TokenRange
	promptCacheCapacity int
	// promptBoundaryTokens: the fewest tokens before a prompt's last turn for which its read keeps a boundary there.
	promptBoundaryTokens int
	// promptChunkTokens: the most tokens a prompt's read appends a chunk (devicePromptChunkTokens).
	promptChunkTokens  int
	modelSignature     [32]byte
	modelSignatureErr  error
	modelSignatureOnce sync.Once
	// ngramRows reads the n-gram table's rows and keeps those read, built by the first request that reads them.
	ngramRows *model.HostRows

	// hyperDraft is the attached draft layer of a hyper-connection trunk, nil without one.
	hyperDraft *hyperDraft

	// qsaLayers answers, a layer each, whether the runner builds the layer as Strata's QSA layer (qsaLayerSet); nil for none.
	qsaLayers []bool
	// cellLayers answers, a layer each, whether the runner builds the layer over attention cells (cellLayerSet); nil for
	// none.
	cellLayers []bool
	// cacheType is the type the runner's device cache keeps its keys and values at (cacheTypeOf): F32, or BF16.
	cacheType dtype.Type

	grammarVocabulary   func() (*sampling.GBNFVocabulary, error)
	grammarVocabularyMu sync.Mutex

	// card is what the runner's card load takes beside the model (loadCard), the open's and every restore's.
	card cardLoad
}

// cardState is everything the runner holds on the card, and all a park gives back (ReleaseDevice): the device worker
// and its context, the executor with its compiled kernels and captured graphs, the weight stores, and the state requests
// build on them. A runner before its card load holds the zero cardState, and a released one holds it again; the restore
// a release answers (restoreDevice) loads it back through the load the open takes (loadCard). What is made on first use
// (decode sessions, span slots, QSA tables and cells, the Strata round's tier) is made again on first use after a
// restore; the prompt caches are dropped, so a request after a restore reads its prompt as one past the cache's capacity
// does. Only a held runner (heldRunner) reaches it.
type cardState struct {
	cuda          *executor.Executor
	worker        *device.Worker
	deviceWeights *modeldevice.DeviceConvertedWeights
	rawWeights    *modeldevice.DeviceWeights
	decodeWeights *modeldevice.DeviceConvertedWeights
	promptCaches  []*cachedPrompt
	// decodeSession is the last multi-branch decode session, which serves only the pasts it produced.
	decodeSession *deviceDecodeSession
	// decodeSessions keeps the single-branch decode sessions by identity, so each capacity page and span length compiles once a process.
	decodeSessions map[decodeSessionIdentity]*deviceDecodeSession
	// speculating: a request has speculated, so the verify spans keep fixed output slots and the executor more captured graphs.
	speculating bool
	// spanSlots are the buffers a speculating runner's verify spans write their non-token outputs into, and its prompt reads their layers' states.
	spanSlots [spanSlotCount]*spanSlot
	// spanned is what the newest verify span wrote into its slot (spannedState).
	spanned spannedState
	// qsaRope is the QSA layers' rotation table, built at the first QSA step.
	qsaRope *qsaRope
	// qsaStage is the QSA layers' staging pool for a streamed prompt read, built at the first one.
	qsaStage *qsaStage
	// qsaSession is the session cells a round request's sequences take in turn (newQSACells), kept at fixed addresses
	// for the runner's life as Strata's one session is; nil before the first.
	qsaSession *qsaCells
	// qsaWindow is the rows a verify window keeps for its commit and the window's control, allocated at the first
	// window (qsa_window.go); qsaCommits are the compiled commits, a window size and cell layout each.
	qsaWindow  *qsaWindowScratch
	qsaCommits map[qsaCommitKey]*qsaCommitGraph
	// strata is the runner's Strata decode round, made at its first decode (strata_round.go); nil before.
	strata *strataRound
	// strataDraft is the round's draft layer on the card as Strata's rt pack holds it, placed at open (OpenOptions.StrataRound);
	// strataPrompt the prompt read's rows the round's drafter takes, while a round request reads its prompt.
	strataDraft  *strataDraftPack
	strataPrompt *strataDraftPrompt
	// qsaWindowLayouts are the rows a window of each size keeps a layer, recorded as its graph is built, which its commit
	// reads.
	qsaWindowLayouts map[int][]model.LayerWindow
}

// runnerState: the runner's mutable host state, which a park keeps (ReleaseDevice).
type runnerState struct {
	closed bool
	// parked is set while the runner's card state is released (ReleaseDevice): every operation is refused until
	// its restore (restoreDevice) loads it back.
	parked       bool
	loraAdapters []loadedLoRA
	// qsaRing is the cells a QSA layer keeps on the card once its sequence streams; zero for qsaRingCells.
	qsaRing uint32
	// qsaStreamed holds a request's sequences at the context from their first token (qsaSequenceCapacity), set while a
	// request decoding through Strata's round runs.
	qsaStreamed bool
	// qsaStreamedContext is the cells such a sequence holds (Strata's --max-context), zero for the model's context.
	qsaStreamedContext uint32
	// qsaWindows holds whether the runner decodes through Strata's verifier (qsaWindowSet).
	qsaWindows bool
	// strataSuffix and strataPolicy are the round's suffix drafter and draft policy, made at its first drafting request.
	strataSuffix *strataspec.SuffixDrafter
	strataPolicy *strataspec.DraftPolicy
	// strataTestDrafts drafts a round's windows in place of the drafter where a check sets it; nil: the drafter's.
	strataTestDrafts strataDraftSource
	// strataTestOvergo decodes a round runner's requests Overgo's own way, where a check compares the two.
	strataTestOvergo bool
	// strataTestShare is the PCIe share a check sets, nil for Strata's.
	strataTestShare *float64
	// strataTestRouteOrder orders the experts of every load after a check sets it as the tier ordered them before
	// strata-placement-state (modeldevice's OrderTierByRoutes), where the check compares the two orders.
	strataTestRouteOrder bool
	// strataTestGreedyRows reads a greedy decode's logits rows back beside the card's choice of each token
	// (deviceOutputPlan.rows), where a check compares the card's argmax input with a host-chosen decode's rows.
	strataTestGreedyRows bool
	// strataTestRows takes each round window's final residual rows, its streams over the hidden width a row, where a
	// check holds them: the window's first position and its rows.
	strataTestRows func(position int64, rows []float32)
	// ownDraftsRefused, once set by the open's measured verdict (JudgeOwnDrafts), ends drafting through the model's own
	// next-token layer by default.
	ownDraftsRefused atomic.Bool
}

// Runner: prepared assets + mutable request state.
type Runner struct {
	preparedModel
	runnerState
	// held is the runner's card state, which only the runner's lock reaches (heldRunner).
	held cardState
	mu   sync.Mutex
	// reading is the lock a reading of the card takes (readCard) and a load or release of it holds while it changes
	// the card's worker, executor and weight stores.
	reading sync.RWMutex
}

// heldRunner is the runner with its lock held, the one way code reaches its card state (cardState): only the lock's
// takers (lockOpen, lockCard) make one, so no method of the runner reads the card without the lock.
type heldRunner struct {
	*Runner
	*cardState
}

type cachedPrompt struct {
	Tokens              []tokenizer.TokenID
	Hidden              reference.Value
	Cache               *KVCache
	Device              *deviceKVCache
	LoRASignature       [32]byte
	ProjectionSignature [32]byte
	HasProjection       bool
	// Decoded: the entry ends in generated tokens, and its Hidden holds only
	// the last row, the one that predicts the pending token after Tokens.
	Decoded bool
	// Boundaries are a recurrent model's device caches of the entry's leading tokens on its storage, ascending, each
	// before a turn it read: a request that keeps a boundary's tokens and not the entry's reads on from the longest.
	Boundaries []*deviceKVCache
}

// deviceCaches is the entry's device caches, its boundaries and its own.
func (p *cachedPrompt) deviceCaches() []*deviceKVCache {
	if p == nil {
		return nil
	}
	caches := slices.Clone(p.Boundaries)
	if p.Device != nil {
		caches = append(caches, p.Device)
	}
	return caches
}

type OpenOptions struct {
	DeviceOrdinal int
	// PromptCacheEntries: bounds independently reusable prompt states
	// Zero: selects default capacity of one
	PromptCacheEntries int
	LoRAAdapters       []LoRAConfig
	// Draft names a draft file that attaches a draft layer to the trunk (a qwen4exp-mtp file for Flash-Next);
	// raw-greedy device decoding drafts with it when a request asks for speculation.
	Draft string
	// ExpertProfile names an expert profile file (STRP) whose top-ranked experts a file-backed expert residency
	// places on the card at load, where it would place them in index order.
	ExpertProfile string
	// HoldExperts keeps every expert of a file-backed residency where the load placed it, with no promotion
	// between runs, so runs of one prompt compute the same experts in the same places and decode the same
	// tokens: a library validation records and replays under it, where host and card products differ by
	// a rounding that flips a near tie. The open readies the held decode (readyHeldDecode), so a first run's
	// decode moves no expert its prompt read did not see.
	HoldExperts bool
	// StrataRound decodes through Strata's round (strata-port/decode): the draft file Draft names feeds the round's
	// drafter, placed on the card as Strata's rt pack holds it before the experts are, and is not attached as the trunk's
	// own draft layer.
	StrataRound bool
	// F32Cache keeps every attention layer's K/V in the F32 cache, where a layer whose geometry Strata's cells hold
	// would keep int8 cells: the path a held-out check holds the cells to.
	F32Cache bool
	// SpanKernels keeps the K-quant products of one to eight columns on the q8-input span kernels, where they would take
	// Strata's native MMVQ (executor.KeepSpanKernels): the path a held-out check holds the native products to.
	SpanKernels bool
	// JudgeOwnDrafts times the model's own next-token layer's drafted decoding against plain decoding at open, and drafts
	// by default only where it is faster (judgeOwnDrafts): a served model's open.
	JudgeOwnDrafts bool
	// PromptTensorCores holds a prompt's dense causal attention on the tensor-core kernel (true) or on the F32 paths
	// (false) whatever the stored profile admits; nil serves the profile's: the two arms a paired held-out check of the
	// kernel runs (internal/evaluation TestPromptTensorCoresHoldHeldOut).
	PromptTensorCores *bool
}

func (r *Runner) Spec() model.Spec {
	if r == nil {
		return model.Spec{}
	}
	return r.spec
}

// ModelState reports what the store records of the model's verification, the fact the run carries.
func (r *Runner) ModelState() modelrecipe.ModelState {
	if r == nil {
		return modelrecipe.ModelState{}
	}
	return r.modelState
}

// ModelID: exact model artifact bound by the active inference recipe.
func (r *Runner) ModelID() artifact.ID {
	if r == nil {
		return artifact.ID{}
	}
	return r.program.Identity.Model
}

// Residency: compiled weight-storage policy.
func (r *Runner) Residency() recipe.ResidencyPolicy {
	if r == nil {
		return ""
	}
	return r.program.Residency
}

func (r *Runner) RecipeRuntimeDescription(task recipe.Task) (modelrecipe.RuntimeDescription, error) {
	if r == nil || task != recipe.TaskInference {
		return modelrecipe.RuntimeDescription{}, fmt.Errorf("inference: active %s recipe is unavailable", task)
	}
	return modelrecipe.Describe(r.program)
}

// RuntimePolicy returns the recipe-bound request policy.
func (r *Runner) RuntimePolicy() modelrecipe.RuntimePolicy {
	if r == nil {
		return modelrecipe.RuntimePolicy{}
	}
	return r.runtimePolicy
}

// RealizedResidency reports the weight path selected after model open.
// An empty outcome is unobserved and cannot support a matched comparison. The open's first load writes it, before the
// runner is shared, and no restore does, so it reads without the lock.
func (r *Runner) RealizedResidency() recipe.RealizedResidency {
	if r == nil {
		return ""
	}
	return r.realizedResidency
}

// DeviceResident: all execution weights have device residency, as the open realized them (hasPreloadedWeights).
func (r *Runner) DeviceResident() bool { return r != nil && r.hasPreloadedWeights() }

func (r *Runner) layerProgram(layer int) model.CompiledLayerProgram {
	if r == nil {
		panic("inference: compiled layer plan is unavailable")
	}
	program, err := r.program.Model.LayerProgram(uint32(layer))
	if err != nil {
		panic("inference: compiled layer plan is unavailable")
	}
	return program
}

func (r *Runner) draftLayerProgram(offset uint32) (model.CompiledLayerProgram, error) {
	if r == nil {
		return model.CompiledLayerProgram{}, errors.New("inference: compiled draft layer is unavailable")
	}
	return r.program.Model.DraftProgram(offset)
}

func (r *Runner) forwardProgram() model.ForwardProgram {
	if r == nil || !r.program.Model.Compiled() {
		panic("inference: compiled forward program is unavailable")
	}
	return r.program.Model.Forward()
}

func (r *Runner) Vocab() *tokenizer.Vocab {
	if r == nil {
		return nil
	}
	return r.vocab
}

var (
	errRunnerNil    = errors.New("inference: runner is nil")
	errRunnerClosed = errors.New("inference: runner is closed")
	// errRunnerParked refuses an operation on a runner whose card state is released (ReleaseDevice).
	errRunnerParked = errors.New("inference: runner is parked off the card")
)

// lockOpen takes the runner's lock on a runner open on the card and yields the runner held (heldRunner), the lock its
// caller gives back; a closed or parked runner is refused, unlocked.
func (r *Runner) lockOpen() (heldRunner, error) {
	if r == nil {
		return heldRunner{}, errRunnerNil
	}
	held := r.lockCard()
	if r.closed {
		r.mu.Unlock()
		return heldRunner{}, errRunnerClosed
	}
	if r.parked {
		r.mu.Unlock()
		return heldRunner{}, errRunnerParked
	}
	return held, nil
}

// onCard runs run with the runner held (lockOpen), and refuses it on a closed or parked runner.
func (r *Runner) onCard(run func(heldRunner) error) error {
	held, err := r.lockOpen()
	if err != nil {
		return err
	}
	defer r.mu.Unlock()
	return run(held)
}

// lockCard takes the runner's lock whatever its card holds and yields the runner held: the lock a load, a release and
// a close of the card take (loadCard, ReleaseDevice, Close). Its caller gives the lock back.
func (r *Runner) lockCard() heldRunner {
	r.mu.Lock()
	return heldRunner{Runner: r, cardState: &r.held}
}

// cardReading is what a reading of the card takes (readCard): the device worker, the executor and the weight stores
// whose experts it reads, which a load and a release alone change, holding the runner's reading lock as they do.
type cardReading struct {
	worker     *device.Worker
	cuda       *executor.Executor
	rawWeights *modeldevice.DeviceWeights
}

// readCard runs read on the runner's card under the runner's reading lock, not its lock: a reading taken inside a
// generation (GenerateOptions.OnPromptEvaluated), which holds the runner's lock, takes it as one beside it does, and no
// load or release changes the card under it. A parked runner's card is the zero one, as before its load.
func readCard[T any](r *Runner, read func(cardReading) (T, error)) (T, error) {
	if r == nil {
		var none T
		return none, errRunnerNil
	}
	r.reading.RLock()
	defer r.reading.RUnlock()
	return read(cardReading{worker: r.held.worker, cuda: r.held.cuda, rawWeights: r.held.rawWeights})
}

// errNoDeviceWorker refuses a reading of a runner holding no device worker: parked, or never on the card.
var errNoDeviceWorker = errors.New("inference: CUDA worker is unavailable")

// readWorker runs read on the runner's card (readCard) where it holds a device worker, and refuses it otherwise.
func readWorker[T any](r *Runner, read func(cardReading) (T, error)) (T, error) {
	return readCard(r, func(card cardReading) (T, error) {
		if card.worker == nil {
			var none T
			return none, errNoDeviceWorker
		}
		return read(card)
	})
}

func (r heldRunner) forwardLocked(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
) (reference.Value, error) {
	program := r.forwardProgram()
	if int(program.Operation) >= len(forwardExecutors) || forwardExecutors[program.Operation] == nil {
		return reference.Value{}, errors.New("inference: unknown compiled forward policy")
	}
	return forwardExecutors[program.Operation](r, ctx, tokenIDs)
}

type forwardExecutor func(heldRunner, context.Context, []tokenizer.TokenID) (reference.Value, error)

var forwardExecutors = [...]forwardExecutor{
	model.ForwardOperationCached: func(r heldRunner, ctx context.Context, ids []tokenizer.TokenID) (reference.Value, error) {
		hidden, _, err := r.forwardCachedLocked(ctx, ids, nil)
		return hidden, err
	},
	model.ForwardOperationBidirectional: func(r heldRunner, ctx context.Context, ids []tokenizer.TokenID) (reference.Value, error) {
		return r.forwardNonCausalLocked(ctx, ids)
	},
	model.ForwardOperationAudioTokens: func(r heldRunner, ctx context.Context, ids []tokenizer.TokenID) (reference.Value, error) {
		return r.forwardAudioTokensLocked(ctx, ids)
	},
	model.ForwardOperationEncoder: func(r heldRunner, ctx context.Context, ids []tokenizer.TokenID) (reference.Value, error) {
		return r.forwardEncoderLocked(ctx, ids)
	},
	model.ForwardOperationSession: forwardSessionError,
}

var forwardSessionErrors = [...]error{
	model.ForwardSessionPairedFeatures:   errors.New("inference: model requires a paired-feature session"),
	model.ForwardSessionFeatureDraft:     errors.New("inference: model requires a feature-draft session"),
	model.ForwardSessionPairedProjection: errors.New("inference: model requires a paired projection session"),
	model.ForwardSessionEncoderDecoder:   errors.New("inference: model requires an encoder-decoder session"),
}

func forwardSessionError(r heldRunner, _ context.Context, _ []tokenizer.TokenID) (reference.Value, error) {
	session := r.forwardProgram().Session
	if int(session) >= len(forwardSessionErrors) || forwardSessionErrors[session] == nil {
		return reference.Value{}, errors.New("inference: unknown compiled forward session")
	}
	return reference.Value{}, forwardSessionErrors[session]
}

func (r heldRunner) forwardCachedWithProjectedInputsLocked(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	inputs ProjectedInputs,
) (reference.Value, *KVCache, error) {
	if len(inputs.VisualExpertBlocks) == 0 {
		return r.forwardCachedProjectedChunkLocked(ctx, tokenIDs, cache, inputs)
	}
	projected, err := r.compileProjectedRequestPlan(len(tokenIDs), cache != nil, inputs)
	if err != nil {
		return reference.Value{}, nil, err
	}
	overrides := make(map[uint32][]float32, len(projected.overrides))
	for _, override := range projected.overrides {
		overrides[override.TokenIndex] = override.Embedding
	}
	var hidden reference.Value
	next := cache
	start := 0
	for _, block := range projected.visualBlocks {
		if start < int(block.Start) {
			hidden, next, err = r.forwardCachedProjectedChunkLocked(
				ctx, tokenIDs[start:int(block.Start)], next, ProjectedInputs{},
			)
			if err != nil {
				return reference.Value{}, nil, err
			}
		}
		chunk := tokenIDs[int(block.Start):int(block.End)]
		chunkOverrides := make([]EmbeddingOverride, len(chunk))
		for index := range chunk {
			chunkOverrides[index] = EmbeddingOverride{TokenIndex: uint32(index), Embedding: overrides[block.Start+uint32(index)]}
		}
		hidden, next, err = r.forwardCachedProjectedChunkLocked(
			ctx, chunk, next, ProjectedInputs{EmbeddingOverrides: chunkOverrides},
		)
		if err != nil {
			return reference.Value{}, nil, err
		}
		start = int(block.End)
	}
	if start < len(tokenIDs) {
		hidden, next, err = r.forwardCachedProjectedChunkLocked(
			ctx, tokenIDs[start:], next, ProjectedInputs{},
		)
	}
	return hidden, next, err
}

func (r heldRunner) forwardCachedLocked(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
) (reference.Value, *KVCache, error) {
	return r.forwardCachedProjectedChunkLocked(ctx, tokenIDs, cache, ProjectedInputs{})
}

func (r heldRunner) forwardCachedProjectedChunkLocked(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	inputs ProjectedInputs,
) (reference.Value, *KVCache, error) {
	return r.forwardCachedProjectedChunkModeLocked(
		ctx, tokenIDs, cache, inputs, true, nil,
	)
}

func (r heldRunner) forwardCachedProjectedChunkModeLocked(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
	inputs ProjectedInputs,
	applyOutputNorm bool,
	capture *layerInputCapture,
) (reference.Value, *KVCache, error) {
	if _, catalog, ok := r.lookupSingleHeadMTP(); ok && catalog.MTPOnly {
		return reference.Value{}, nil, fmt.Errorf("inference: %s-only model requires a paired target session", mtpLabel)
	}
	if r.forwardProgram().Session == model.ForwardSessionPairedProjection {
		return reference.Value{}, nil, errors.New("inference: paired-projection session requires shared target context")
	}
	if r.forwardProgram().Operation == model.ForwardOperationEncoder {
		return reference.Value{}, nil, errors.New("inference: encoder-only program does not support KV caching")
	}
	projected, err := r.compileProjectedRequestPlan(len(tokenIDs), cache != nil, inputs)
	if err != nil {
		return reference.Value{}, nil, err
	}
	visualMode := projected.visualMode
	overrides := projected.overrides
	multiPositions := projected.multiPositions
	deepstackInputs := projected.deepstackInputs
	attentionBlockIDs := projected.attentionBlockIDs
	var pastTokens, nextPosition uint32
	if cache != nil {
		if err := r.validateCache(cache); err != nil {
			return reference.Value{}, nil, err
		}
		pastTokens = cache.Tokens
		nextPosition = effectiveCachePosition(cache)
	}
	sequence, err := r.planForwardSequence(tokenIDs, pastTokens, nextPosition)
	if err != nil {
		return reference.Value{}, nil, err
	}
	rows, positions := sequence.rows, sequence.positions
	if multiPositions != nil {
		positions = append(positions[:0], (*multiPositions)[0]...)
	}
	activation, err := r.gatherTensor(ctx, r.weights.TokenEmbedding, rows)
	if err != nil {
		return reference.Value{}, nil, err
	}
	embeddingScaleApplied := false
	var deepstackBase reference.Value
	graniteDeepstack := projected.deepstackBase
	if graniteDeepstack {
		deepstackBase = reference.Value{
			Shape: activation.Shape,
			Data:  slices.Clone(activation.Data),
		}
		if err := applyEmbeddingOverrides(&deepstackBase, overrides); err != nil {
			return reference.Value{}, nil, err
		}
		if scale := r.spec.InputEmbeddingScale(); scale != 1 {
			for index := range activation.Data {
				activation.Data[index] *= scale
			}
		}
		if err := applyEmbeddingOverrides(&activation, overrides); err != nil {
			return reference.Value{}, nil, err
		}
	} else if projected.overridePolicy == model.EmbeddingOverrideRawScaled && len(overrides) > 0 {
		if err := applyScaledRawEmbeddingOverrides(&activation, overrides, r.spec.InputEmbeddingScale()); err != nil {
			return reference.Value{}, nil, err
		}
		embeddingScaleApplied = true
	} else if err := applyEmbeddingOverrides(&activation, overrides); err != nil {
		return reference.Value{}, nil, err
	}
	activation, err = r.addPositionEmbeddings(ctx, activation, positions)
	if err != nil {
		return reference.Value{}, nil, err
	}
	if scale := r.spec.InputEmbeddingScale(); !graniteDeepstack && !embeddingScaleApplied && scale != 1 {
		for index := range activation.Data {
			activation.Data[index] *= scale
		}
	}
	activation, err = r.applyTokenEmbeddingNorm(ctx, activation)
	if err != nil {
		return reference.Value{}, nil, err
	}
	var embeddingSkip reference.Value
	if r.program.Model.Normalization().Operation == model.NormalizationUnweightedRMS {
		activation, err = r.runUnweightedRMSNorm(ctx, activation)
		if err != nil {
			return reference.Value{}, nil, err
		}
		embeddingSkip = activation
	}
	perLayerInputs, err := r.preparePerLayerInputs(ctx, activation, rows, projected)
	if err != nil {
		return reference.Value{}, nil, err
	}
	if forward := r.forwardProgram(); forward.AlternateStates() {
		if capture != nil {
			return reference.Value{}, nil, errors.New("inference: alternate-state layer extraction is unsupported")
		}
		return r.forwardAlternatePredictionsCachedLocked(
			ctx, forward.Alternate, activation, perLayerInputs, positions, cache, pastTokens, nextPosition,
		)
	}
	cachePosition := nextPosition + uint32(len(tokenIDs))
	if multiPositions != nil {
		var maximum uint32
		for axis := range multiPositions {
			for _, position := range (*multiPositions)[axis] {
				maximum = max(maximum, position)
			}
		}
		if maximum == math.MaxUint32 {
			return reference.Value{}, nil, errors.New("inference: multi-axis position exceeds resumable range")
		}
		cachePosition = maximum + 1
		if cache != nil && cachePosition < nextPosition {
			return reference.Value{}, nil, errors.New("inference: multi-axis positions regress cached position")
		}
	}
	nextCache := &KVCache{
		Layers:   make([]LayerCache, len(r.weights.Layers)),
		Tokens:   pastTokens + uint32(len(tokenIDs)),
		Position: cachePosition,
	}
	if r.hasPreloadedWeights() && r.program.Model.CachedGraph() == model.CachedGraphDense {
		return r.forwardDenseLayersPreloaded(
			ctx, activation, embeddingSkip, perLayerInputs, positions, multiPositions,
			deepstackBase, deepstackInputs, attentionBlockIDs,
			cache, nextCache, visualMode, applyOutputNorm, capture,
		)
	}
	auxiliaryValues := make(map[model.AuxiliaryFlow]*reference.Value)
	for layerIndex, layerInfo := range r.weights.Layers {
		plan := r.layerProgram(layerIndex).Layer()
		if stream := deepstackInputForLayer(plan.DeepstackBefore, deepstackBase, deepstackInputs); stream != nil {
			activation, err = addDeepstackEmbedding(activation, *stream)
			if err != nil {
				return reference.Value{}, nil, fmt.Errorf("inference layer %d deepstack input: %w", layerIndex, err)
			}
		}
		capture.set(layerIndex, activation)
		var past *LayerCache
		if plan.SharedKV {
			past = &nextCache.Layers[plan.KVSource]
		} else if cache != nil {
			past = &cache.Layers[layerIndex]
		}
		var perLayerInput *reference.Value
		if len(perLayerInputs) > 0 {
			perLayerInput = &perLayerInputs[layerIndex]
		}
		if plan.AuxiliaryInput != model.AuxiliaryNone {
			perLayerInput = auxiliaryValues[plan.AuxiliaryInput]
		}
		var layerCache LayerCache
		activation, layerCache, err = r.runLayerCached(
			ctx,
			activation,
			layerInfo,
			layerIndex,
			positions,
			rows,
			past,
			embeddingSkip,
			perLayerInput,
			multiPositions,
			visualMode,
			attentionBlockIDs,
		)
		if err != nil {
			return reference.Value{}, nil, fmt.Errorf("inference layer %d: %w", layerIndex, err)
		}
		if stream := deepstackInputForLayer(plan.DeepstackAfter, deepstackBase, deepstackInputs); stream != nil {
			activation, err = addDeepstackEmbedding(activation, *stream)
			if err != nil {
				return reference.Value{}, nil, fmt.Errorf("inference layer %d deepstack output: %w", layerIndex, err)
			}
		}
		if layerCache.Auxiliary != nil && plan.AuxiliaryOutput != model.AuxiliaryNone {
			auxiliaryValues[plan.AuxiliaryOutput] = layerCache.Auxiliary
			layerCache.Auxiliary = nil
		}
		nextCache.Layers[layerIndex] = layerCache
	}
	if topK := auxiliaryValues[model.AuxiliarySparseTopK]; topK != nil {
		value := *topK
		nextCache.SparseTopK = &value
	}
	if !r.hasPreloadedWeights() && applyOutputNorm {
		activation, err = r.runOutputNorm(ctx, activation)
		if err != nil {
			return reference.Value{}, nil, err
		}
	}
	return activation, nextCache, nil
}
