// Package server serves the loaded model over HTTP: the generation
// protocols, the store-backed workspace routes, and the web UI.
package server

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"math"
	"net/http"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/agentloop"
	"overgo/internal/apimanifest"
	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/devicestats"
	"overgo/internal/discovery"
	"overgo/internal/gguf"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/objectstore"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/strictjson"
	"overgo/internal/textcheck"
	"overgo/internal/tokenizer"
	"overgo/internal/workflowruntime"
)

const (
	counterStep = 1

	errorCodeUnsupportedOperation = "unsupported_operation"
	maxRequestBytes               = 1 << 20
	maxMultimodalRequestBytes     = 32 << 20
	maxImageBytes                 = 16 << 20
	maxMediaBytes                 = 24 << 20
	maxImageDimension             = 16384
	maxImagePixels                = 16 << 20
	maxRequestImagePixels         = 32 << 20
	maxCompletionChoices          = 8
)

// GenerationRefused is the generator of a runtime that serves no text: the
// cold proxy's workbench serves it and a transcription-only server embeds
// it, and every text request answers with the reason.
type GenerationRefused struct {
	Reason string
}

// textGenerationRefused preserves the refusal through composed runtime wrappers.
func (GenerationRefused) textGenerationRefused() {}

// Generate refuses with the reason.
func (refused GenerationRefused) Generate(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	return nil, "", errors.New(refused.Reason)
}

type runtimePolicyProvider interface {
	RuntimePolicy() modelrecipe.RuntimePolicy
}

type continuousGeneratorFactory interface {
	NewContinuousGenerator(
		modelapi.ContinuousGeneratorOptions,
	) (modelapi.Generator, error)
}

type promptCacheProvider interface {
	SupportsPromptCache() bool
}

type Embedder interface {
	Embed(context.Context, string) ([]float32, int, error)
}

type tokenEmbedder interface {
	EmbedTokens(context.Context, []tokenizer.TokenID) ([]float32, int, error)
}

type advancedEmbedder interface {
	EmbedAdvanced(
		context.Context,
		string,
		modelapi.EmbeddingOptions,
	) (modelapi.EmbeddingResult, error)
	EmbedTokensAdvanced(
		context.Context,
		[]tokenizer.TokenID,
		modelapi.EmbeddingOptions,
	) (modelapi.EmbeddingResult, error)
}

type Ranker interface {
	RankPair(context.Context, string, string) (modelapi.RankResult, error)
}

type RankCapability interface {
	SupportsRank() bool
}

type chatFormatter interface {
	FormatChat([]modelapi.ChatMessage) (string, error)
}

type toolAwareChatFormatter interface {
	FormatChatWithOptions(
		[]modelapi.ChatMessage,
		modelapi.ChatFormatOptions,
	) (string, error)
}

type chatOutputParser interface {
	ParseChatOutput(
		string,
		[]modelapi.ChatTool,
	) (modelapi.ChatMessage, error)
}

type chatOutputStreamProvider interface {
	NewChatOutputStream(
		[]modelapi.ChatTool,
	) (modelapi.ChatOutputStream, error)
}

// promptChatOutputStreamProvider separates output using the actual prepared
// prompt, including projected token IDs. Providers without it retain their
// existing content and tool parsing paths.
type promptChatOutputStreamProvider interface {
	NewChatOutputStreamForPrompt(string, []tokenizer.TokenID, []modelapi.ChatTool) (modelapi.ChatOutputStream, error)
}

type chatToolGrammarProvider interface {
	ChatToolGrammar(
		[]modelapi.ChatTool,
		bool,
		bool,
		bool,
	) (source, root string, triggerPatterns []string, err error)
}

type dryBreakerTokenizer interface {
	TokenizeDryBreakers([]string) ([][]int, error)
}

type grammarChoiceTokenizer interface {
	TokenizeGrammarChoices([]string) (*sampling.TokenGrammar, error)
}

type gbnfCompiler interface {
	CompileGBNF(string, string) (*sampling.GBNFGrammar, error)
}

type lazyGBNFCompiler interface {
	CompileLazyGBNF(
		string,
		string,
		[]string,
		[]tokenizer.TokenID,
	) (*sampling.GBNFGrammar, error)
}

type samplingVocabulary interface {
	TokenizeSamplingText(string) ([]tokenizer.TokenID, error)
	SamplingEOGTokens() []tokenizer.TokenID
	SamplingVocabularySize() int
}

type infillVocabularyProvider interface {
	SamplingInfillVocabulary() (*sampling.InfillVocabulary, error)
}

type infillFormatter interface {
	FormatInfillTokens(
		[]tokenizer.TokenID,
		[]tokenizer.TokenID,
		[]tokenizer.TokenID,
		[]modelapi.InfillExtra,
		modelapi.InfillFormatOptions,
	) ([]tokenizer.TokenID, error)
}

type tokenizationAPI interface {
	TokenizeText(string, bool, bool) ([]tokenizer.TokenID, error)
	Detokenize([]tokenizer.TokenID, modelapi.TokenRenderMode) (string, error)
	SamplingVocabularySize() int
}

type tokenPieceAPI interface {
	TokenPiece(tokenizer.TokenID) (string, error)
}

type modelPropertiesAPI interface {
	ModelProperties() modelapi.ModelProperties
}

// loRAAdaptersAPI lists the served model's adapters and their scales: a host read.
type loRAAdaptersAPI interface {
	LoRAAdapters() []modelapi.LoRAAdapterInfo
}

// loRAScaleAPI sets the served model's adapter scales: a resident change, made on a lease's model (loraAdapters).
type loRAScaleAPI interface {
	SetLoRAScales(context.Context, []modelapi.LoRAScale) error
}

// speculativeDraftAPI declares the tokens a speculative verify span drafts
// from the served model's draft head, or zero without one, and whether its
// greedy decoding speculates unless a request decodes plainly.
type speculativeDraftAPI interface {
	SpeculativeDraftTokens() int
	SpeculatesByDefault() bool
}

// admitSpeculation holds a speculative request to the served model's draft
// head and decides whether the request speculates: as it asks, else as the
// served model does by default. A greedy request keeps a draft its window
// selects, a sampled one a draft its window's row draws (Strata's verify.cpp
// run), so any sampling speculates.
func (h *Handler) admitSpeculation(requested *bool) (bool, error) {
	switch {
	case requested == nil:
		return h.speculatesByDefault(), nil
	case !*requested:
		return false, nil
	case h.speculativeDraftTokens() == 0:
		return false, errors.New("speculative decoding needs a served model that declares a draft head")
	}
	return true, nil
}

// speculatesByDefault reports whether the served model speculates a request that does not say.
func (h *Handler) speculatesByDefault() bool {
	return h.speculativeDraftTokens() > 0 && h.host.speculatesByDefault
}

// speculativeDraftTokens is the served model's declared draft span; context
// shifting rules speculation out, since its spans only append.
func (h *Handler) speculativeDraftTokens() int {
	if h.config.ContextShift {
		return 0
	}
	return h.host.draftTokens
}

type deviceMemoryAPI interface {
	DeviceMemoryStats() (devicestats.MemoryStats, error)
}

// deviceMemoryOwnersAPI reports the device's total and free memory and the
// runner's live bytes by owner, for the header's memory bar.
type deviceMemoryOwnersAPI interface {
	DeviceMemory(context.Context) (devicestats.DeviceMemory, error)
}

type deviceExecutionAPI interface {
	DeviceExecutionStats() (devicestats.ExecutionStats, error)
}

// cardReadingsAPI reads the served card's live load for /metrics.
type cardReadingsAPI interface {
	CardReadings(context.Context) ([]devicestats.CardReading, error)
}

type toolCallExecutor interface {
	ExecuteTool(context.Context, recipe.ToolCall) (recipe.ToolResult, error)
}

type capabilityBundleAPI interface {
	CapabilityBundles() []artifact.ID
	LoadCapabilityComponent(context.Context, artifact.ID, artifact.ComponentRole, string) (artifact.Content, error)
}

type Config struct {
	RuntimePolicy      modelrecipe.RuntimePolicy
	ModelID            string
	MaxTokens          int
	MaxConcurrent      int
	DefaultTemperature float32
	DefaultTopP        float32
	DefaultTopK        int
	MaxEmbeddingInputs int
	APIKey             string
	ContextShift       bool
	RequestTimeout     time.Duration
	SPMInfill          bool
	Qwen3VLProjector   modelapi.ProjectorSession
	ImageProjector     modelapi.ProjectorSession
	AudioProjector     modelapi.ProjectorSession
	RemoteMediaPolicy  *RemoteMediaPolicy
	ResponseFiles      responseFileResolver
	ToolProgram        recipe.Program
	ToolAdapter        func(context.Context, recipe.ToolCall) (recipe.ToolResult, error)
	MaxStoredResponses int
	ResponseStoreBytes int
	DatasetPreview     datasetPreviewAPI
	FFmpegPath         string
	VideoFPS           float64
	VideoMaxFrames     int
	// OvergoDBPath enables read-only catalog browsing (runs, artifacts,
	// datasets) when Repository is absent; the dataset catalog itself is
	// read from the store, never from a filesystem manifest.
	OvergoDBPath string
	Repository   *overgodb.Store
	// HubEndpoint and HubToken configure Hugging Face intake; an empty
	// endpoint means the public hub. Downloads write into Repository's
	// managed role folders (models or datasets).
	HubEndpoint string
	HubToken    string
	// WebUIDir serves the workbench client from this directory instead of the
	// embedded copy, with caching disabled; development only, empty in production.
	WebUIDir    string
	Environment runrecord.Environment
	Evaluation  EvaluationWorkspaceAPI
	Analysis    AnalysisPolicy
	// Workflows is the workflow workspace the launcher assembles beside the
	// generator (media generation, transcription, training, model building);
	// absent, the workflow and native media routes answer that it is
	// unavailable. The text generator never carries it.
	Workflows WorkflowWorkspaceAPI
	// LibraryIntake is the model intake the library routes drive, assembled
	// by the launcher; absent, those routes answer that they need it.
	LibraryIntake LibraryIntake
	// Loop reads and stops the unattended loop of the checkout the server
	// runs from, assembled by the launcher; absent, the loop routes answer
	// that no loop is here.
	Loop LoopControl
	// Scorecard reads the user scorecard from the store, assembled by the
	// launcher; absent, the scorecard route answers that it needs it.
	Scorecard ScorecardReader
	// ScorecardHistory reads what moved between the two newest published
	// scorecards, assembled by the launcher; absent, the scorecard carries
	// no history.
	ScorecardHistory ScorecardHistoryReader
	// ProviderKeys places a hosted provider's key in this process for the
	// model a reference names and returns the variable that holds it;
	// assembled by the launcher, absent the key route answers that it
	// needs it.
	ProviderKeys func(ctx context.Context, store *overgodb.Store, reference, key string) (string, error)
}

type slotRuntimeStats struct {
	promptTokens    atomic.Uint64
	cachedTokens    atomic.Uint64
	generatedTokens atomic.Uint64
	startedNanos    atomic.Int64
	promptNanos     atomic.Int64
	totalNanos      atomic.Int64
	// decodeNanos and lastTokenNanos are the wall times the prompt's evaluation ended and the last token came, which
	// bound the decode's time as llama.cpp's timings and Strata's decode clock do: the request's work before its prompt
	// (the template, the tokens) and after its last token (the cache kept, the response's end) is neither the prompt's
	// nor the decode's.
	decodeNanos    atomic.Int64
	lastTokenNanos atomic.Int64
	draftedTokens  atomic.Uint64
	acceptedDrafts atomic.Uint64

	textMu    sync.RWMutex
	prompt    string
	generated strings.Builder
	params    slotStatusParams
}

func (stats *slotRuntimeStats) reset(started time.Time) {
	stats.promptTokens.Store(0)
	stats.cachedTokens.Store(0)
	stats.generatedTokens.Store(0)
	stats.startedNanos.Store(started.UnixNano())
	stats.promptNanos.Store(0)
	stats.totalNanos.Store(0)
	stats.decodeNanos.Store(0)
	stats.lastTokenNanos.Store(0)
	stats.draftedTokens.Store(0)
	stats.acceptedDrafts.Store(0)
	stats.textMu.Lock()
	stats.prompt = ""
	stats.generated.Reset()
	stats.params = slotStatusParams{}
	stats.textMu.Unlock()
}

func (stats *slotRuntimeStats) beginGeneration(
	prompt string,
	options modelapi.GenerateOptions,
) {
	stats.textMu.Lock()
	stats.prompt = prompt
	if options.Sampler != nil {
		config := options.Sampler.Config()
		stats.params = slotStatusParams{
			Seed:             config.Seed,
			Temperature:      config.Temperature,
			DynatempRange:    config.DynatempRange,
			DynatempExponent: config.DynatempExponent,
			TopK:             config.TopK,
			TopP:             config.TopP,
			MinP:             config.MinP,
			TypicalP:         config.TypicalP,
			TopNSigma:        config.TopNSigma,
			XTCProbability:   config.XTCProbability,
			XTCThreshold:     config.XTCThreshold,
			MinKeep:          config.MinKeep,
			AdaptiveTarget:   config.AdaptiveTarget,
			AdaptiveDecay:    config.AdaptiveDecay,
			RepeatLastN:      config.RepeatLastN,
			RepeatPenalty:    config.RepeatPenalty,
			PresencePenalty:  config.PresencePenalty,
			FrequencyPenalty: config.FrequencyPenalty,
			DryMultiplier:    config.DryMultiplier,
			DryBase:          config.DryBase,
			DryAllowedLength: config.DryAllowedLength,
			DryPenaltyLastN:  config.DryPenaltyLastN,
			Mirostat:         config.Mirostat,
			MirostatTau:      config.MirostatTau,
			MirostatEta:      config.MirostatEta,
			MaxTokens:        options.MaxNewTokens,
			NPredict:         options.MaxNewTokens,
			Stop:             slices.Clone(options.StopSequences),
			Samplers:         slices.Clone(config.Samplers),
			CachePrompt:      options.CachePrompt,
			NKeep:            options.KeepTokens,
			NDiscard:         options.DiscardTokens,
			NCacheReuse:      options.MinCacheReuse,
			ContextShift:     options.ContextShift,
		}
	}
	stats.textMu.Unlock()
}

func (stats *slotRuntimeStats) appendGenerated(piece string) {
	stats.textMu.Lock()
	stats.generated.WriteString(piece)
	stats.textMu.Unlock()
}

func (stats *slotRuntimeStats) snapshot(includeText bool) (string, string, slotStatusParams) {
	stats.textMu.RLock()
	defer stats.textMu.RUnlock()
	params := stats.params
	params.Stop = slices.Clone(params.Stop)
	params.Samplers = slices.Clone(params.Samplers)
	if includeText {
		return stats.prompt, stats.generated.String(), params
	}
	return "", "", params
}

// servingWorkspace is the serving-protocol dependency set: the served model's
// description, its session director, sampling defaults, slot accounting, and the
// response-side helpers the OpenAI, native, and Anthropic protocols share.
type servingWorkspace struct {
	// host is the served model on the host: its tokenizer, template, properties, vocabulary and device readings. A
	// forward pass, a cache or adapter change and a park run on the resident a lease of sessions yields.
	host servedHost
	// sessions is the one admission and parking owner of the served model (servedModel).
	sessions        *capabilityruntime.ModelSessionDirector[struct{}, servedModel, struct{}]
	defaultSampling sampling.Config
	// thinkingOffSampling is the default a request with thinking off starts from, where the model declares a set for
	// that mode apart; none where defaultSampling serves both.
	thinkingOffSampling *sampling.Config
	defaultOutputTokens int
	slotBusy            []atomic.Bool
	slotTasks           []atomic.Uint64
	slotStats           []slotRuntimeStats
	nextTask            atomic.Uint64
	nextID              atomic.Uint64
	generatedTokens     atomic.Uint64
	mediaFetcher        *remoteMediaFetcher
	responseFiles       responseFileResolver
	thinkingSigner      *anthropicThinkingSigner
	// prefilledTokens counts the prompt tokens evaluated, the cached ones left out, and prefillNanos the time they took.
	prefilledTokens, prefillNanos atomic.Uint64
	// slotStates holds saved prompt states, nil without a writable store.
	slotStates *objectstore.Store
}

// operatorWorkspace is the operator and workflow API dependency set: durable
// operations, the workflow tool executor, and the issued-call registry.
type operatorWorkspace struct {
	operations  *operation.Manager
	tools       toolCallExecutor
	issuedCalls *issuedCallRegistry
}

// agentWorkspace is the agent API dependency set: the tool-step coordinator
// and its durable session registry.
type agentWorkspace struct {
	agentCoordinator *agentloop.Coordinator
	// agentUnavailable is why no agent coordinator was made (buildAgentRuntime), which the agent routes answer with.
	agentUnavailable error
	agentSessions    agentSessions
}

// hubWorkspace is the hub and download API dependency set: the supervised
// download registry with its one shutdown owner.
type hubWorkspace struct {
	downloads downloadRegistry
}

// workbenchWorkspace is the browse and analysis dependency set: the
// read-only store view and the catalog discovery memo.
type workbenchWorkspace struct {
	catalogMemo      *discovery.Memo
	browseRepository *overgodb.Store
	// publishMemo commits catalogMemo; memoWriting admits one publication at
	// a time and memoWrites holds Close until it ends.
	publishMemo func(context.Context) error
	memoWriting atomic.Bool
	memoWrites  sync.WaitGroup
	// tensorPasses holds each served inventory's measurement pass under the
	// configured policy, so the Tensors tab measures a model once per process.
	tensorPasses sync.Map
	// measureGGUF is the measuring pass the handler's tensor passes run (modelartifact.MeasureGGUF): a test counts the
	// passes through its own handler's, beside the other tests' handlers.
	measureGGUF func(modelartifact.TensorInventoryDocument, *gguf.File, modelartifact.MeasurementPolicy) (modelartifact.TensorMeasurementDocument, error)
	// tensorInventories holds each model file's inventory by the file's
	// identity on disk, so a request never hashes an unchanged model again.
	tensorInventories sync.Map
	// background ends when the handler closes: a background measurement or
	// memo publication then commits nothing, and Close waits out any commit
	// already running.
	background      context.Context
	stopBackground  context.CancelCauseFunc
	tensorPublishes sync.RWMutex
}

// modelVerificationHeader carries the served model's verification state on every routed answer.
const modelVerificationHeader = "X-Overgo-Model-Verification"

// Handler is the assembly root: the shared core (configuration, evidence
// store, runtime identity, and request accounting) beside one explicit
// dependency struct per workspace. Field promotion keeps call sites terse;
// the workspace-boundary audit holds each handler file to the workspaces it
// declares, so no workspace silently reaches the entire handler.
type Handler struct {
	config   Config
	inflight inflightRegistry
	// runs remembers the numbered workflow submissions, so a repeat starts nothing.
	runs    runLedger
	fantasi fantasiMetadata
	// keeping lets one kept example at a time write its file and register its dataset again (keepExample).
	keeping sync.Mutex
	// requests keeps the API requests the server answered, for the Requests tab.
	requests           requestMonitor
	started            time.Time
	requestsTotal      atomic.Uint64
	requestsActive     atomic.Int64
	generationRequests atomic.Uint64
	generationErrors   atomic.Uint64
	repository         *overgodb.Store
	environment        runrecord.Environment
	modelArtifact      artifact.ID
	modelState         modelrecipe.ModelState
	observationErrors  atomic.Uint64
	servingEvents      servingEvents
	events             *eventHub
	// templateReasoning: the chat template's reasoning control, found once by rendering.
	templateReasoning func() *workspaceReasoning
	servingWorkspace
	operatorWorkspace
	agentWorkspace
	hubWorkspace
	workbenchWorkspace
}

func New(config Config, generator modelapi.Generator) (*Handler, error) {
	if generator == nil {
		return nil, errors.New("server: generator is nil")
	}
	policy := config.RuntimePolicy
	if policy.ID == (artifact.ID{}) {
		provider, ok := generator.(runtimePolicyProvider)
		if !ok {
			return nil, errors.New("server: recipe runtime policy is required")
		}
		policy = provider.RuntimePolicy()
	}
	if err := policy.ValidateIdentity(); err != nil {
		return nil, fmt.Errorf("server: runtime policy: %w", err)
	}
	config.RuntimePolicy = policy
	defaults := policy.Serving
	if config.Analysis != (AnalysisPolicy{}) {
		if err := config.Analysis.validate(); err != nil {
			return nil, err
		}
	}
	if config.ModelID == "" {
		config.ModelID = defaults.ModelID
	}
	if config.MaxTokens == 0 {
		config.MaxTokens = defaults.MaxTokens
	}
	if config.MaxTokens < 0 {
		return nil, errors.New("server: max tokens must be positive")
	}
	if config.MaxConcurrent == 0 {
		config.MaxConcurrent = defaults.MaxConcurrent
	}
	if config.MaxConcurrent <= 0 {
		return nil, errors.New("server: max concurrent requests must be positive")
	}
	if config.MaxEmbeddingInputs == 0 {
		config.MaxEmbeddingInputs = defaults.MaxEmbeddingInputs
	}
	if config.MaxEmbeddingInputs < 0 {
		return nil, errors.New("server: max embedding inputs must be positive")
	}
	if config.DefaultTemperature == 0 {
		config.DefaultTemperature = defaults.Sampling.Temperature
	}
	if config.DefaultTopP == 0 {
		config.DefaultTopP = defaults.Sampling.TopP
	}
	if config.RequestTimeout < 0 {
		return nil, errors.New("server: request timeout must be non-negative")
	}
	if config.MaxStoredResponses == 0 {
		config.MaxStoredResponses = defaults.StoredResponses
	}
	if config.MaxStoredResponses <= 0 {
		return nil, errors.New("server: stored response count must be positive")
	}
	if config.ResponseStoreBytes == 0 {
		config.ResponseStoreBytes = defaults.ResponseStoreBytes
	}
	if config.ResponseStoreBytes <= 0 {
		return nil, errors.New("server: response store bytes must be positive")
	}
	if config.VideoFPS == 0 {
		config.VideoFPS = defaults.Video.FPS
	}
	if config.VideoFPS <= 0 || math.IsNaN(config.VideoFPS) || math.IsInf(config.VideoFPS, 0) {
		return nil, errors.New("server: video FPS must be finite and positive")
	}
	if config.VideoMaxFrames == 0 {
		config.VideoMaxFrames = defaults.Video.MaxFrames
	}
	if config.VideoMaxFrames <= 0 {
		return nil, errors.New("server: video frame limit must be positive")
	}
	mediaFetcher, err := newRemoteMediaFetcher(config.RemoteMediaPolicy)
	if err != nil {
		return nil, fmt.Errorf("server remote media policy: %w", err)
	}
	thinkingSigner, err := newAnthropicThinkingSigner()
	if err != nil {
		return nil, err
	}
	defaultSampling := defaults.Sampling.Config()
	defaultSampling.Temperature = config.DefaultTemperature
	if config.DefaultTopK != 0 {
		defaultSampling.TopK = config.DefaultTopK
	}
	defaultSampling.TopP = config.DefaultTopP
	defaultSampler, err := sampling.New(defaultSampling)
	if err != nil {
		return nil, fmt.Errorf("server defaults: %w", err)
	}
	var thinkingOffSampling *sampling.Config
	if defaults.ThinkingOff != nil {
		off, err := sampling.New(defaults.ThinkingOff.Config())
		if err != nil {
			return nil, fmt.Errorf("server thinking-off defaults: %w", err)
		}
		thinkingOffSampling = new(off.Config())
	}
	repository, environment, err := openServingRepository(config)
	if err != nil {
		return nil, err
	}
	var browseRepository *overgodb.Store
	if repository == nil && config.OvergoDBPath != "" {
		browseRepository, err = overgodb.OpenReadOnly(config.OvergoDBPath)
		if err != nil {
			return nil, fmt.Errorf("server browse repository: %w", err)
		}
	}
	var slotStates *objectstore.Store
	if repository != nil && config.OvergoDBPath != "" {
		if slotStates, err = objectstore.New(filepath.Join(config.OvergoDBPath, objectstore.Directory), repository); err != nil {
			return nil, fmt.Errorf("server slot states: %w", err)
		}
	}
	generation := generator
	if config.MaxConcurrent > 1 {
		if factory, ok := generator.(continuousGeneratorFactory); ok {
			candidate, schedulerErr := factory.NewContinuousGenerator(
				modelapi.ContinuousGeneratorOptions{
					MaxSequences: config.MaxConcurrent,
					ContextShift: config.ContextShift,
				},
			)
			if schedulerErr != nil {
				log.Printf("server: requests are served one at a time: the continuous generator cannot be made: %v", schedulerErr)
			} else {
				generation = candidate
			}
		}
	}
	sessions, err := capabilityruntime.NewResidentModelSessionDirector(
		"inference", "compiled", config.MaxConcurrent, newServedModel(generation, generator),
	)
	if err != nil {
		if browseRepository != nil {
			err = errors.Join(err, browseRepository.Close())
		}
		return nil, err
	}
	catalogMemo := discovery.NewMemo()
	if config.Repository != nil {
		// Seed from persisted identity evidence so the first catalog view
		// of this process answers from stat checks, not re-hashing.
		catalogMemo = discovery.LoadMemo(context.Background(), config.Repository)
	}
	// Each workspace receives exactly its dependencies; the handler is
	// their assembly beside the shared core.
	events := newEventHub()
	handler := &Handler{
		events:      events,
		config:      config,
		started:     time.Now(),
		repository:  repository,
		environment: environment,
		servingWorkspace: servingWorkspace{
			host:                newServedHost(generator, sessions),
			sessions:            sessions,
			defaultSampling:     defaultSampler.Config(),
			thinkingOffSampling: thinkingOffSampling,
			defaultOutputTokens: defaults.OutputTokens,
			slotBusy:            make([]atomic.Bool, config.MaxConcurrent),
			slotTasks:           make([]atomic.Uint64, config.MaxConcurrent),
			slotStats:           make([]slotRuntimeStats, config.MaxConcurrent),
			mediaFetcher:        mediaFetcher,
			responseFiles:       config.ResponseFiles,
			thinkingSigner:      thinkingSigner,
			slotStates:          slotStates,
		},
		operatorWorkspace: operatorWorkspace{
			issuedCalls: newIssuedCallRegistry(config.MaxTokens),
		},
		hubWorkspace: hubWorkspace{
			downloads: newDownloadRegistry(config.MaxConcurrent, config.MaxStoredResponses, events.publish),
		},
		workbenchWorkspace: workbenchWorkspace{
			catalogMemo:      catalogMemo,
			browseRepository: browseRepository,
			publishMemo: func(ctx context.Context) error {
				return discovery.PublishMemo(ctx, config.Repository, catalogMemo)
			},
			measureGGUF: modelartifact.MeasureGGUF,
		},
	}
	handler.templateReasoning = sync.OnceValue(handler.probeTemplateReasoning)
	handler.requests.changed = events.requestsMoved
	handler.background, handler.stopBackground = context.WithCancelCause(context.Background())
	if identity, ok := generator.(interface{ ModelID() artifact.ID }); ok {
		handler.modelArtifact = identity.ModelID()
	}
	if stated, ok := generator.(interface{ ModelState() modelrecipe.ModelState }); ok {
		handler.modelState = stated.ModelState()
	}
	if err := handler.seedResponseIdentifiers(context.Background()); err != nil {
		return nil, errors.Join(fmt.Errorf("server response identity seed: %w", err), handler.Close())
	}
	handler.buildAgentRuntime()
	handler.operations, err = operation.NewManager(config.MaxStoredResponses)
	if err != nil {
		return nil, errors.Join(err, handler.Close())
	}
	handler.operations.Notify(events.observeOperation)
	events.pump(handler.runtimeSessionsSnapshot)
	if config.ToolAdapter != nil {
		if repository == nil {
			return nil, errors.Join(errors.New("server: tool runtime requires a repository"), handler.Close())
		}
		handler.tools, err = workflowruntime.NewToolExecutor(
			repository, config.ToolProgram, config.MaxStoredResponses, config.ToolAdapter,
		)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("server tool runtime: %w", err), handler.Close())
		}
	}
	return handler, nil
}

// EndHeldStreams ends every subscription a page holds open (routeDescriptor.HeldOpen, the event hub's streams) and
// refuses new ones, and leaves every other request to finish. A held subscription ends only when its reader goes or the
// event hub closes, so a server that drains its requests before it closes the handler calls this as the drain begins:
// the drain otherwise waited on the page's activity stream for good (SQA-812). Close ends them too.
func (h *Handler) EndHeldStreams() { h.events.close() }

// Close: release serving session state.
func (h *Handler) Close() error {
	if h == nil {
		return nil
	}
	h.inflight.shutdown()
	// A background measurement or memo publication commits nothing once the
	// handler closes, and a memo publication unwinds before the store and the
	// sessions go.
	if h.stopBackground != nil {
		h.stopBackground(errHandlerClosed)
	}
	h.memoWrites.Wait()
	// A commit already past the lifetime check finishes before the store closes.
	h.tensorPublishes.Lock()
	defer h.tensorPublishes.Unlock()
	// Downloads shut down first: the registry cancels in-flight transfers,
	// records the interruption on each job, and waits for their goroutines,
	// so nothing below closes out from under a disk write.
	h.downloads.shutdown()
	if h.operations != nil {
		h.operations.Close()
	}
	// No attempt is measured after the requests and operations above, so an attempt whose record was lost and that no
	// later attempt of its recipe named is recorded now, before the store goes.
	h.recordLost(context.Background())
	// Every stream's queue closes after the last operation transition.
	h.events.close()
	if tools, ok := h.tools.(*workflowruntime.ToolExecutor); ok {
		tools.Close()
	}
	var closeErrors []error
	if h.sessions != nil {
		// Every request has ended above, so the director's wait for its
		// resident users is a wait for their release, not a bounded grace.
		closeErrors = append(closeErrors, h.sessions.Close(context.Background()))
	}
	if h.browseRepository != nil {
		closeErrors = append(closeErrors, h.browseRepository.Close())
	}
	return errors.Join(closeErrors...)
}

// keepMemo publishes what a read hashed, off its request: a GET writes nothing to the store, and the next process answers
// from stat checks instead of hashing again. What a read adds during a publication waits for the next.
func (h *Handler) keepMemo() {
	if !h.memoWriting.CompareAndSwap(false, true) {
		return
	}
	h.memoWrites.Go(func() {
		defer h.memoWriting.Store(false)
		if err := h.publishMemo(h.background); err != nil && !errors.Is(err, overgodb.ErrReadOnly) && h.background.Err() == nil {
			log.Printf("catalog: persist identity memo: %v", err)
		}
	})
}

type requestSession = capabilityruntime.SessionLease[servedModel]

func (h *Handler) activateSession(lease *requestSession) {
	id := lease.ID
	h.slotTasks[id].Store(h.nextTask.Add(counterStep))
	h.slotStats[id].reset(time.Now())
	h.slotBusy[id].Store(true)
}

func (h *Handler) acquireRequestSession(ctx context.Context, response http.ResponseWriter, requested int) (*requestSession, bool) {
	lease, err := h.leaseSession(ctx, requested)
	if err != nil {
		if errors.Is(err, capabilityruntime.ErrAdmissionQueueFull) || errors.Is(err, capabilityruntime.ErrSessionUnavailable) {
			writeError(response, http.StatusTooManyRequests, "server_busy", err.Error())
		} else {
			writeGenerationError(response, err)
		}
		return nil, false
	}
	return lease, true
}

// leaseSession is the one admission to the served model, for a request (acquireRequestSession) and for an operation
// that answers none of its own (evaluationRun): it waits for a slot, and for a parked model, within the director's bound.
func (h *Handler) leaseSession(ctx context.Context, requested int) (*requestSession, error) {
	waiting := processmeasure.NewStopwatch()
	lease, err := h.sessions.Lease(ctx, requested)
	h.requests.addWaits(ctx, sinceCounter(waiting), 0)
	if err != nil {
		return nil, err
	}
	h.activateSession(lease)
	return lease, nil
}

func (h *Handler) releaseSession(lease *requestSession) {
	if lease == nil {
		return
	}
	id := lease.ID
	if id < 0 || id >= len(h.slotBusy) {
		return
	}
	started := h.slotStats[id].startedNanos.Load()
	if started > 0 {
		h.slotStats[id].totalNanos.Store(max(time.Now().UnixNano()-started, 0))
	}
	h.slotBusy[id].Store(false)
	lease.Release()
}

func (h *Handler) ServeHTTP(response http.ResponseWriter, request *http.Request) {
	if h.config.RequestTimeout > 0 {
		ctx, cancel := context.WithTimeoutCause(request.Context(), h.config.RequestTimeout, errRequestTimeoutCause)
		defer cancel()
		request = request.WithContext(ctx)
	}
	h.requestsTotal.Add(counterStep)
	h.requestsActive.Add(counterStep)
	defer h.requestsActive.Add(-counterStep)
	route, routed := matchRoute(request.URL.Path, request)
	// A routed request is answered through the recorder that keeps its status: the inventory
	// change reads it, and the monitor shows it. The static page is no API request.
	var recorder *statusRecorder
	if routed {
		// Every answer says what the store records of the model behind it, before its body, so a stream says so too.
		if h.modelState.Verification != "" {
			response.Header().Set(modelVerificationHeader, string(h.modelState.Verification))
		}
		recorder = &statusRecorder{ResponseWriter: response, status: http.StatusOK}
		response = recorder
		if !route.Unrecorded {
			var finish func(*statusRecorder)
			request, finish = h.requests.begin(request, route.Path)
			defer finish(recorder)
		}
	}
	if routed && route.HeldOpen {
		response.Header().Set(apimanifest.HeldOpenHeader, "1")
	}
	if routed && route.Authentication == routeBearer && !h.authorized(request) {
		response.Header().Set("WWW-Authenticate", "Bearer")
		writeError(
			response,
			http.StatusUnauthorized,
			"invalid_api_key",
			"missing or invalid bearer token",
		)
		return
	}
	// The credential-less CLI only binds loopback; the admission the swap proxy shares refuses a foreign Host or origin.
	if h.config.APIKey == "" {
		if refusal := apimanifest.AdmitCredentialless(request); refusal != nil {
			writeError(response, http.StatusForbidden, refusal.Type, refusal.Message)
			return
		}
	}
	if routed && len(route.Methods) != 0 && !slices.Contains(route.Methods, request.Method) {
		response.Header().Set("Allow", strings.Join(route.Methods, ", "))
		writeError(response, http.StatusMethodNotAllowed, "method_not_allowed", strings.Join(route.Methods, " or ")+" required")
		return
	}
	if routed && route.Inventory {
		h.serveInventoryChange(route, recorder, request)
		return
	}
	if routed {
		route.Handler(h, response, request)
		return
	}
	h.serveWebUI(response, request)
}

// newSampler starts from the model's sampling for the request's mode, the thinking-off set where thinking is off and
// the model declares one, and the request's own values stand over it.
func (h *Handler) newSampler(body samplingParameters, thinking bool) (*sampling.Sampler, error) {
	// Pointer presence preserves explicit zero; the sampler validates its meaning.
	declared := h.defaultSampling
	if !thinking && h.thinkingOffSampling != nil {
		declared = *h.thinkingOffSampling
	}
	dryMultiplier := *cmp.Or(body.DryMultiplier, &declared.DryMultiplier)
	var dryBreakers [][]int
	breakerStrings := body.DryBreakers
	if dryMultiplier != 0 && breakerStrings == nil {
		breakerStrings = h.config.RuntimePolicy.SamplingFor(thinking).DryBreakers
	}
	if len(breakerStrings) > 0 {
		if h.host.tokenizeDryBreakers == nil {
			return nil, errors.New("server: generator does not support DRY string breakers")
		}
		var err error
		dryBreakers, err = h.host.tokenizeDryBreakers(breakerStrings)
		if err != nil {
			return nil, fmt.Errorf("server: tokenize DRY breakers: %w", err)
		}
	}
	var grammar *sampling.TokenGrammar
	if len(body.GrammarChoices) > 0 {
		if h.host.tokenizeGrammarChoices == nil {
			return nil, errors.New("server: generator does not support grammar choices")
		}
		var err error
		grammar, err = h.host.tokenizeGrammarChoices(body.GrammarChoices)
		if err != nil {
			return nil, fmt.Errorf("server: tokenize grammar choices: %w", err)
		}
	}
	var gbnf *sampling.GBNFGrammar
	if body.Grammar != "" {
		var err error
		if body.GrammarLazy {
			if h.host.compileLazyGBNF == nil {
				return nil, errors.New("server: generator does not support lazy GBNF")
			}
			triggerTokens := make([]tokenizer.TokenID, len(body.GrammarTriggerTokens))
			for index, token := range body.GrammarTriggerTokens {
				if token < 0 {
					return nil, errors.New("server: grammar trigger token is negative")
				}
				triggerTokens[index] = tokenizer.TokenID(token)
			}
			gbnf, err = h.host.compileLazyGBNF(
				body.Grammar,
				body.GrammarRoot,
				body.GrammarTriggerPatterns,
				triggerTokens,
			)
		} else {
			if len(body.GrammarTriggerPatterns) > 0 ||
				len(body.GrammarTriggerTokens) > 0 {
				return nil, errors.New("server: grammar triggers require grammar_lazy")
			}
			if h.host.compileGBNF == nil {
				return nil, errors.New("server: generator does not support GBNF")
			}
			gbnf, err = h.host.compileGBNF(body.Grammar, body.GrammarRoot)
		}
		if err != nil {
			return nil, fmt.Errorf("server: compile GBNF: %w", err)
		}
	} else if body.GrammarLazy ||
		len(body.GrammarTriggerPatterns) > 0 ||
		len(body.GrammarTriggerTokens) > 0 {
		return nil, errors.New("server: lazy grammar options require grammar")
	}
	// A request that names no chain runs the recipe's declared chain; a
	// named chain, even an empty one, is authoritative.
	samplerOrder := declared.Samplers
	if body.Samplers != nil {
		var err error
		samplerOrder, err = sampling.ParseSamplerNames(body.Samplers)
		if err != nil {
			return nil, fmt.Errorf("server: parse samplers: %w", err)
		}
	}
	var infillVocabulary *sampling.InfillVocabulary
	if slices.Contains(samplerOrder, sampling.SamplerInfill) {
		if h.host.samplingInfillVocabulary == nil {
			return nil, errors.New("server: generator does not expose infill vocabulary")
		}
		var err error
		infillVocabulary, err = h.host.samplingInfillVocabulary()
		if err != nil {
			return nil, fmt.Errorf("server: load infill vocabulary: %w", err)
		}
	}
	logitBiases, err := h.parseLogitBias(body.LogitBias)
	if err != nil {
		return nil, err
	}
	if body.IgnoreEOS {
		vocabulary := h.host.samplingVocabulary
		if vocabulary == nil {
			return nil, errors.New("server: generator does not expose EOG tokens")
		}
		for _, token := range vocabulary.eogTokens() {
			logitBiases = append(logitBiases, sampling.LogitBias{
				Token: int(token),
				Bias:  sampling.BannedLogit(),
			})
		}
	}
	return sampling.New(sampling.Config{
		Temperature:       *cmp.Or(body.Temperature, &declared.Temperature),
		DynatempRange:     *cmp.Or(body.DynatempRange, &declared.DynatempRange),
		DynatempExponent:  *cmp.Or(body.DynatempExponent, &declared.DynatempExponent),
		TopK:              *cmp.Or(body.TopK, &declared.TopK),
		TopP:              *cmp.Or(body.TopP, &declared.TopP),
		MinP:              *cmp.Or(body.MinP, &declared.MinP),
		TypicalP:          *cmp.Or(body.TypicalP, &declared.TypicalP),
		TopNSigma:         *cmp.Or(body.TopNSigma, &declared.TopNSigma),
		XTCProbability:    *cmp.Or(body.XTCProbability, &declared.XTCProbability),
		XTCThreshold:      *cmp.Or(body.XTCThreshold, &declared.XTCThreshold),
		MinKeep:           *cmp.Or(body.MinKeep, &declared.MinKeep),
		AdaptiveTarget:    *cmp.Or(body.AdaptiveTarget, &declared.AdaptiveTarget),
		AdaptiveDecay:     *cmp.Or(body.AdaptiveDecay, &declared.AdaptiveDecay),
		RepeatLastN:       *cmp.Or(body.RepeatLastN, &declared.RepeatLastN),
		RepeatPenalty:     *cmp.Or(body.RepeatPenalty, &declared.RepeatPenalty),
		PresencePenalty:   *cmp.Or(body.PresencePenalty, &declared.PresencePenalty),
		FrequencyPenalty:  *cmp.Or(body.FrequencyPenalty, &declared.FrequencyPenalty),
		DryMultiplier:     dryMultiplier,
		DryBase:           *cmp.Or(body.DryBase, &declared.DryBase),
		DryAllowedLength:  *cmp.Or(body.DryAllowedLength, &declared.DryAllowedLength),
		DryPenaltyLastN:   *cmp.Or(body.DryPenaltyLastN, &declared.DryPenaltyLastN),
		DryBreakers:       dryBreakers,
		NoRepeatNgramSize: declared.NoRepeatNgramSize,
		NgramWindow:       declared.NgramWindow,
		Mirostat:          *cmp.Or(body.Mirostat, &declared.Mirostat),
		MirostatTau:       *cmp.Or(body.MirostatTau, &declared.MirostatTau),
		MirostatEta:       *cmp.Or(body.MirostatEta, &declared.MirostatEta),
		Seed:              *cmp.Or(body.Seed, &declared.Seed),
		Grammar:           grammar,
		GBNF:              gbnf,
		Samplers:          samplerOrder,
		LogitBiases:       logitBiases,
		Infill:            infillVocabulary,
	})
}

func samplerForChoice(base *sampling.Sampler, index int) (*sampling.Sampler, error) {
	if index == 0 {
		return base, nil
	}
	config := base.Config()
	config.Seed += int64(index)
	return sampling.New(config)
}

func (h *Handler) parseLogitBias(raw json.RawMessage) ([]sampling.LogitBias, error) {
	if !strictjson.HasValue(raw) {
		return nil, nil
	}
	vocabulary := h.host.samplingVocabulary
	add := func(
		result []sampling.LogitBias,
		key json.RawMessage,
		value json.RawMessage,
	) ([]sampling.LogitBias, error) {
		bias, err := parseBiasValue(value)
		if err != nil {
			return nil, err
		}
		text, isText, err := strictjson.String(key)
		if err != nil {
			return nil, fmt.Errorf("server: logit-bias key: %w", err)
		}
		if !isText {
			var token int
			if err := json.Unmarshal(key, &token); err != nil {
				return nil, fmt.Errorf("server: logit-bias key must be a token ID or string: %w", err)
			}
			if token < 0 ||
				(vocabulary != nil && token >= vocabulary.size()) {
				return nil, fmt.Errorf("server: logit-bias token %d is out of range", token)
			}
			return append(result, sampling.LogitBias{Token: token, Bias: bias}), nil
		}
		if vocabulary == nil {
			return nil, errors.New("server: generator cannot tokenize logit-bias text")
		}
		tokens, err := vocabulary.tokenize(text)
		if err != nil {
			return nil, fmt.Errorf("server: tokenize logit-bias text: %w", err)
		}
		for _, id := range tokens {
			result = append(result, sampling.LogitBias{Token: int(id), Bias: bias})
		}
		return result, nil
	}

	if strictjson.Kind(raw) == strictjson.KindArray {
		var pairs []json.RawMessage
		if err := json.Unmarshal(raw, &pairs); err != nil {
			return nil, fmt.Errorf("server: logit_bias: %w", err)
		}
		result := make([]sampling.LogitBias, 0, len(pairs))
		for index, encodedPair := range pairs {
			var pair []json.RawMessage
			if err := json.Unmarshal(encodedPair, &pair); err != nil || len(pair) != 2 {
				return nil, errors.Join(fmt.Errorf("server: logit-bias pair %d must contain key and bias", index), err)
			}
			var err error
			result, err = add(result, pair[0], pair[1])
			if err != nil {
				return nil, fmt.Errorf("server: logit-bias pair %d: %w", index, err)
			}
		}
		return result, nil
	}

	var object map[string]json.RawMessage
	if err := json.Unmarshal(raw, &object); err != nil {
		return nil, errors.New("server: logit_bias must be an array or object")
	}
	keys := make([]string, 0, len(object))
	for key := range object {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	result := make([]sampling.LogitBias, 0, len(keys))
	for _, key := range keys {
		// A key of digits, signed or not, names a token; any other names text.
		encodedKey := strconv.Quote(key)
		if textcheck.Only(strings.TrimPrefix(key, "-"), textcheck.Digits) {
			token, err := strconv.Atoi(key)
			if err != nil {
				return nil, fmt.Errorf("server: logit-bias key %q: %w", key, err)
			}
			encodedKey = strconv.Itoa(token)
		}
		var err error
		result, err = add(result, json.RawMessage(encodedKey), object[key])
		if err != nil {
			return nil, fmt.Errorf("server: logit-bias key %q: %w", key, err)
		}
	}
	return result, nil
}

func parseBiasValue(raw json.RawMessage) (float32, error) {
	if strictjson.Kind(raw) == strictjson.KindBool {
		var enabled bool
		if err := json.Unmarshal(raw, &enabled); err != nil {
			return 0, fmt.Errorf("server: logit bias: %w", err)
		}
		if enabled {
			return 0, errors.New("server: true is not a valid logit bias")
		}
		return sampling.BannedLogit(), nil
	}
	var value float32
	if err := json.Unmarshal(raw, &value); err != nil || !checked.Finite32(value) {
		return 0, errors.Join(err, errors.New("server: logit bias must be a finite number or false"))
	}
	return value, nil
}

type completionChoice struct {
	Text         string `json:"text"`
	Index        int    `json:"index"`
	FinishReason string `json:"finish_reason"`
}

type completionUsage struct {
	PromptTokenDetails responseInputTokenDetails `json:"prompt_tokens_details"`
	PromptTokens       int                       `json:"prompt_tokens"`
	CompletionTokens   int                       `json:"completion_tokens"`
	TotalTokens        int                       `json:"total_tokens"`
}

type completionResponse struct {
	ID           string             `json:"id"`
	Object       string             `json:"object"`
	Created      int64              `json:"created"`
	Model        string             `json:"model"`
	Verification string             `json:"verification,omitzero"`
	Choices      []completionChoice `json:"choices"`
	Usage        completionUsage    `json:"usage"`
}

// runCompletionChoices runs n choices of each admitted turn in order; the
// choice index runs across turns and seeds each choice's sampler.
func runCompletionChoices(
	turns []*protocolGenerationPlan,
	n int,
	emit func(int, string) error,
	accept func(*protocolGenerationPlan, int, int, protocolGenerationResult) error,
) error {
	var index int
	for _, turn := range turns {
		for choice := range n {
			var emitChoice func(string) error
			if emit != nil {
				current := index
				emitChoice = func(piece string) error { return emit(current, piece) }
			}
			result, err := turn.runChoice(index, emitChoice)
			if err != nil {
				return err
			}
			if err := accept(turn, choice, index, result); err != nil {
				return err
			}
			index++
		}
	}
	return nil
}

func (h *Handler) complete(
	response http.ResponseWriter,
	turns []*protocolGenerationPlan,
	id string,
	n int,
) {
	choices := make([]completionChoice, 0, len(turns)*n)
	promptTokens := 0
	totalCompletionTokens := 0
	err := runCompletionChoices(turns, n, nil, func(
		turn *protocolGenerationPlan, promptChoice, choiceIndex int,
		result protocolGenerationResult,
	) error {
		if promptChoice == 0 {
			promptTokens += result.promptTokens()
		}
		finishReason := chatFinish(result.end(turn.maxTokens, modelapi.ChatMessage{}))
		totalCompletionTokens += result.completionTokens()
		choices = append(choices, completionChoice{
			Text:         result.pump.text(),
			Index:        choiceIndex,
			FinishReason: finishReason,
		})
		return nil
	})
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	writeJSON(response, http.StatusOK, completionResponse{
		ID:           id,
		Object:       "text_completion",
		Created:      time.Now().Unix(),
		Model:        h.config.ModelID,
		Verification: string(h.modelState.Verification),
		Choices:      choices,
		Usage: completionUsage{
			PromptTokens:     promptTokens,
			CompletionTokens: totalCompletionTokens,
			TotalTokens:      promptTokens + totalCompletionTokens,
		},
	})
}

type streamChoice struct {
	Text         string  `json:"text"`
	Index        int     `json:"index"`
	FinishReason *string `json:"finish_reason"`
}

type streamResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []streamChoice `json:"choices"`
}

func (h *Handler) streamCompletion(
	response http.ResponseWriter,
	request *http.Request,
	turns []*protocolGenerationPlan,
	id string,
	n int,
) {
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	created := time.Now().Unix()
	err := runCompletionChoices(
		turns,
		n,
		func(choiceIndex int, piece string) error {
			if piece == "" {
				return request.Context().Err()
			}
			chunk := streamResponse{
				ID:      id,
				Object:  "text_completion",
				Created: created,
				Model:   h.config.ModelID,
				Choices: []streamChoice{{
					Text:  piece,
					Index: choiceIndex,
				}},
			}
			stream.write(chunk)
			return cmp.Or(request.Context().Err(), stream.stopped())
		},
		func(turn *protocolGenerationPlan, _ int, choiceIndex int, result protocolGenerationResult) error {
			reason := chatFinish(result.end(turn.maxTokens, modelapi.ChatMessage{}))
			stream.write(streamResponse{
				ID:      id,
				Object:  "text_completion",
				Created: created,
				Model:   h.config.ModelID,
				Choices: []streamChoice{{
					Index:        choiceIndex,
					FinishReason: &reason,
				}},
			})
			return nil
		},
	)
	if err != nil {
		emitGenerationError(stream.write, err)
	}
	stream.done()
}
