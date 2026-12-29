package modelapi

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"overgo/internal/controlvector"
	"overgo/internal/sampling"
	"overgo/internal/strataspec"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// ContinuousGeneratorOptions bound a fused continuous scheduler: its concurrent sequences and its context shift.
type ContinuousGeneratorOptions struct {
	// PackCellRows opts qualified concurrent text rows into one cell attention graph.
	PackCellRows  bool
	MaxSequences  int
	ContextShift  bool
	KeepTokens    uint32
	DiscardTokens int
}

// EmbeddingPooling is how an embedding reduces its tokens' vectors to one.
type EmbeddingPooling string

const (
	// EmbeddingPoolingMean averages the tokens' vectors.
	EmbeddingPoolingMean EmbeddingPooling = "mean"
	// EmbeddingPoolingLast takes the last token's vector.
	EmbeddingPoolingLast EmbeddingPooling = "last"
	// EmbeddingPoolingNone keeps every token's vector.
	EmbeddingPoolingNone EmbeddingPooling = "none"
)

// EmbeddingOptions are an embedding's pooling and normalization.
type EmbeddingOptions struct {
	Pooling   EmbeddingPooling
	Normalize int
}

// EmbeddingResult is an embedding's vectors and the tokens it read.
type EmbeddingResult struct {
	Vectors [][]float32
	Tokens  int
}

// Text, exact tokens and projected media can be embedded independently.
// The basic methods return one mean-pooled, L2-normalized vector.
type Embedder interface {
	Embed(context.Context, string) ([]float32, int, error)
}

type TokenEmbedder interface {
	EmbedTokens(context.Context, []tokenizer.TokenID) ([]float32, int, error)
}

type AdvancedEmbedder interface {
	EmbedAdvanced(context.Context, string, EmbeddingOptions) (EmbeddingResult, error)
}

type AdvancedTokenEmbedder interface {
	EmbedTokensAdvanced(context.Context, []tokenizer.TokenID, EmbeddingOptions) (EmbeddingResult, error)
}

type ProjectedEmbedder interface {
	EmbedTokensWithProjectedInputs(context.Context, []tokenizer.TokenID, *ProjectedInputs, EmbeddingOptions) (EmbeddingResult, error)
}

type EmbeddingPrompter interface {
	EmbeddingPrompt(string, []tokenizer.TokenID) (string, bool, error)
}

// InfillExtra is a file of context an infill prompt carries beside its prefix and suffix.
type InfillExtra struct {
	Filename string
	Tokens   []tokenizer.TokenID
}

// InfillFormatOptions shape an infill prompt: its generation budget, and the suffix placed before the prefix.
type InfillFormatOptions struct {
	MaxNewTokens int
	SuffixPrefix bool
}

// AttentionCapture is the exact input of one attention layer, captured for a host replay.
type AttentionCapture struct {
	Layer   int
	Tokens  int
	Heads   int
	KVHeads int
	HeadDim int
	Scale   float32
	Query   reference.Value
	Key     reference.Value
}

// LoRAScale is an adapter's id and the scale a request asks for.
type LoRAScale struct {
	ID    int     `json:"id"`
	Scale float32 `json:"scale"`
}

// LoRAAdapterInfo is a loaded adapter's control-plane state.
type LoRAAdapterInfo struct {
	ID                    int      `json:"id"`
	Path                  string   `json:"path"`
	Scale                 float32  `json:"scale"`
	ALoRAInvocationTokens []uint32 `json:"alora_invocation_tokens,omitempty"`
}

// ErrPromptStateRefused marks a prompt state the runner refuses to save or restore.
//   - an empty pool has nothing to save
//   - an entry computed under other LoRA scales is refused because the payload binds the current ones
//   - a projected entry is refused because its state depends on inputs its tokens do not name
//   - an encoder-only entry and a context-shifted cache are refused because their tokens do not name their cache
//   - a malformed payload, or one bound to another model, recipe or LoRA scale set, is refused because its cache would decode wrong tokens.
var ErrPromptStateRefused = errors.New("inference: prompt state refused")

// ModelProperties is a model's immutable metadata, as llama.cpp's /props endpoint reports it: GGUF and runtime facts,
// and no generation state.
type ModelProperties struct {
	Path              string
	Name              string
	Architecture      string
	FileType          string
	ContextLength     uint32
	EmbeddingLength   uint32
	FeedForwardLength uint32
	BlockCount        uint32
	HeadCount         uint32
	HeadCountKV       uint32
	VocabularySize    uint32
	VocabularyType    string
	ParameterCount    uint64
	ModelSize         uint64
	ChatTemplate      string
	ChatTools         bool // The selected tool-use template declares a supported call syntax.
	BOSToken          string
	EOSToken          string
}

// RankResult is a ranking's scores, their labels and the tokens it read.
type RankResult struct {
	Scores []float32
	Labels []string
	Tokens int
}

// TokenEvent is one generated token: its id, text and index, and the logits and probabilities it was sampled from.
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

// PromptEvaluation is a prompt's evaluation: its tokens, those read from cache and the time it took.
type PromptEvaluation struct {
	// RequestState identifies the effective control and indexed adapter scales used by the prompt cache.
	RequestState string `json:",omitempty"`
	Tokens       int
	Cached       int
	Duration     time.Duration
}

// Usage is the token accounting a generator that tokenizes elsewhere (a
// hosted provider) reports for one generation; a local runner reports
// none, its counts being the caller's own token ids.
type Usage struct {
	PromptTokens     int
	CompletionTokens int
}

// LoopProfile describes the loop counts and cache policy in the loaded file.
type LoopProfile struct {
	Default, Maximum uint32
	Cache            string
}

// Resolve keeps the checkpoint defaults when a request omits either choice.
func (p LoopProfile) Resolve(count uint32, cache string) (uint32, string, error) {
	if p.Maximum == 0 {
		if count != 0 || cache != "" {
			return 0, "", errors.New("this model has no recurrent loop schedule")
		}
		return 0, "", nil
	}
	if count == 0 {
		count = p.Default
	}
	if count < 1 || count > p.Maximum {
		return 0, "", fmt.Errorf("loop_count must be between 1 and %d", p.Maximum)
	}
	if cache == "" {
		cache = p.Cache
	}
	if cache != "per_loop" && cache != "last_loop" {
		return 0, "", errors.New("loop_cache must be per_loop or last_loop")
	}
	return count, cache, nil
}

// GenerateOptions are a generation's budget, sampler and callbacks, and the inputs a projected prompt carries.
type GenerateOptions struct {
	LoopCount uint32
	LoopCache string
	// Control is one request's residual map, resolved before generation.
	Control      *controlvector.Program
	StateEdit    *StateEdit `json:"-"`
	MaxNewTokens int
	// ReasoningBudget limits tokens before the template's closing marker.
	// Zero leaves generation unchanged. The marker and answer share MaxNewTokens.
	ReasoningBudget int
	reasoning       *reasoningLimit
	Sampler         *sampling.Sampler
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
	// Lookup is a request's isolated suffix-window comparison on a prepared runner.
	Lookup *strataspec.LookupTrial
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

// EmbeddingOverride is a projected embedding that replaces one chunk-local token's.
type EmbeddingOverride struct {
	TokenIndex uint32
	Embedding  []float32
}

// MultiAxisPositions are a prompt's temporal, height, width and extra MRoPE coordinates.
type MultiAxisPositions [4][]uint32

// AttentionBlock is a half-open prompt range whose tokens attend to each other both ways.
type AttentionBlock struct {
	Start uint32 `json:"start"`
	End   uint32 `json:"end"`
}

// ProjectedInputs are a projected prompt's streams, positions and attention blocks.
type ProjectedInputs struct {
	EmbeddingOverrides           []EmbeddingOverride
	MultiAxisPositions           *MultiAxisPositions
	DeepstackEmbeddings          []reference.Value
	BidirectionalAttentionBlocks []AttentionBlock
	VisualExpertBlocks           []AttentionBlock
	// continues marks the inputs of a chunk after a prompt's first (Span): its cache is the prompt's own, read so far.
	continues bool
	// blocksSplit marks a chunk (Span) that does not hold every bidirectional block of its prompt whole, which no
	// device prompt reads: a block cut by a chunk would attend only backwards across the cut.
	blocksSplit bool
}

// Continues reports the inputs of a chunk after a prompt's first (Span): its cache is the prompt's own, read so far.
func (inputs ProjectedInputs) Continues() bool { return inputs.continues }

// BlocksSplit reports a chunk (Span) that does not hold every bidirectional block of its prompt whole, which no device
// prompt reads.
func (inputs ProjectedInputs) BlocksSplit() bool { return inputs.blocksSplit }

// Span gives the projected inputs of count tokens from start, each indexed from start: a chunk of a prompt the
// device reads in parts. Visual expert blocks, which no device prompt reads, are not carried, and bidirectional
// blocks only by a chunk that holds every one whole.
func (inputs ProjectedInputs) Span(start, count int) *ProjectedInputs {
	result := &ProjectedInputs{continues: inputs.continues || start > 0, blocksSplit: inputs.blocksSplit}
	for _, override := range inputs.EmbeddingOverrides {
		if index := int(override.TokenIndex) - start; index >= 0 && index < count {
			result.EmbeddingOverrides = append(result.EmbeddingOverrides, EmbeddingOverride{TokenIndex: uint32(index), Embedding: override.Embedding})
		}
	}
	if inputs.MultiAxisPositions != nil {
		var positions MultiAxisPositions
		for axis, values := range inputs.MultiAxisPositions {
			positions[axis] = values[start : start+count]
		}
		result.MultiAxisPositions = &positions
	}
	for _, stream := range inputs.DeepstackEmbeddings {
		width, _, _ := stream.MatrixExtents()
		shape := tensor.MustShape(uint64(width), uint64(count))
		result.DeepstackEmbeddings = append(result.DeepstackEmbeddings, reference.Value{Shape: shape, Data: stream.Data[start*width : (start+count)*width]})
	}
	// Bidirectional blocks are carried by the one chunk that holds the prompt from its start and every block whole;
	// any other chunk of such a prompt is marked, and refused where it is read.
	if len(inputs.BidirectionalAttentionBlocks) > 0 {
		if start == 0 && !slices.ContainsFunc(inputs.BidirectionalAttentionBlocks, func(block AttentionBlock) bool { return int(block.End) > count }) {
			result.BidirectionalAttentionBlocks = slices.Clone(inputs.BidirectionalAttentionBlocks)
		} else {
			result.blocksSplit = true
		}
	}
	return result
}

// TokenRenderMode is how tokens render to text.
type TokenRenderMode uint8

const (
	// RenderText renders tokens as text, without their control spellings.
	RenderText TokenRenderMode = iota
	// RenderPrompt renders tokens as the prompt holds them, control spellings included.
	RenderPrompt
)

// A runtime that implements an operation for only some models can decline it
// for the loaded model through the corresponding capability.
type Ranker interface {
	RankPair(context.Context, string, string) (RankResult, error)
}

type RankCapability interface {
	SupportsRank() bool
}

// HiddenStateCapture reads residual-stream inputs in token, layer, embedding order.
type HiddenStateCapture interface {
	ExtractLayerInputs(context.Context, []tokenizer.TokenID, []int32) (reference.Value, error)
}

// LayerReadout scores the final head's greedy next token after each prompt
// position. The control changes only which position supplied the layer state.
type LayerReadout struct {
	Emitted          []tokenizer.TokenID `json:"emitted"`
	ControlPositions []int               `json:"control_positions"`
	Visits           int                 `json:"visits"`
	Layers           []LayerPrediction   `json:"layers"`
}

// LayerPrediction identifies a zero-based block and its one-based visit.
// Tokens are in prompt order. Rank starts at one and breaks ties by lower id.
type LayerPrediction struct {
	Layer            int               `json:"layer"`
	Pass             int               `json:"pass"`
	Agreement        float64           `json:"agreement"`
	ControlAgreement float64           `json:"control_agreement"`
	Tokens           []TokenPrediction `json:"tokens"`
}

type TokenPrediction struct {
	Top            tokenizer.TokenID `json:"top"`
	Rank           int               `json:"rank"`
	LogProbability float64           `json:"log_probability"`
}

// LayerReadoutProvider projects each residual through the served output head.
type LayerReadoutProvider interface {
	ExtractLayerReadout(context.Context, []tokenizer.TokenID, int32) (reference.Value, *LayerReadout, error)
}

type HiddenStateCapability interface {
	SupportsHiddenStateCapture() bool
}

type AttentionCaptureProvider interface {
	AttentionCaptureLayers() []int32
	ExtractAttention(context.Context, []tokenizer.TokenID, int32) (AttentionCapture, error)
}

// Generator generates a prompt's continuation under the options: the generated tokens and their text. The served
// runner, its continuous scheduler, a remote relay and a refusing stand-in each are one.
type Generator interface {
	Generate(context.Context, string, GenerateOptions) ([]tokenizer.TokenID, string, error)
}
