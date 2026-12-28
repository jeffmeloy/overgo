package server

import (
	"context"
	"errors"

	"overgo/internal/capabilityruntime"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/tokenizer"
)

// servedModel is the served model as the session director holds it, which only a lease yields (requestSession):
// requests generate on its Generator, the ContinuousGenerator where MaxConcurrent > 1 and model itself otherwise, and
// attention and state analysis, adapter scales, embeddings, ranking, slot state and evaluation runs run on model. A
// park parks the Generator, the object requests run on.
type servedModel struct {
	modelapi.Generator
	model modelapi.Generator
	park  capabilityruntime.ResidentPark
	// owned is whether the Generator was made over model (the ContinuousGenerator), which its Close closes.
	owned bool
}

// newServedModel holds generation, what requests run on, over model; it parks where generation parks, and closes
// generation where owned says it was made over model.
func newServedModel(generation, model modelapi.Generator, owned bool) servedModel {
	park, _ := generation.(capabilityruntime.ResidentPark)
	return servedModel{Generator: generation, model: model, park: park, owned: owned}
}

// Park is the release and restore of what requests run on, nil where it cannot be parked (capabilityruntime.Parkable).
func (served servedModel) Park() capabilityruntime.ResidentPark { return served.park }

// Close closes what requests generate on where it was made over the model; the model's own owner closes the model.
func (served servedModel) Close() error {
	if closer, ok := served.Generator.(interface{ Close() error }); ok && served.owned {
		return closer.Close()
	}
	return nil
}

// servedHost is the handler's view of the served model on the host, built once from the model by newServedHost: what
// the model declares, and its tokenizer, template, properties and vocabulary as method values, each nil where the
// model has none. It holds no reference through which the model can be reached, so no request starts a forward pass, a
// cache or adapter change or a park through it: those run on the servedModel a lease yields. Its device readings are
// taken on the card under the session director (onCard), so none reads a model parked off it.
type servedHost struct {
	// Model features are fixed at load, before the served model can be parked.
	refusesText, embeds, ranks, hiddenStates, attention bool
	controlVectors                                      bool
	// draftTokens and speculatesByDefault are the draft head the model declared at load (speculativeDraftAPI), which
	// a park does not change; read live, a parked runner would declare none.
	loops               modelapi.LoopProfile
	draftTokens         int
	speculatesByDefault bool

	// promptTokenizer is the tokenizer a projector builds a media prompt with, set with tokenization.
	promptTokenizer modelapi.ImageTokenizer

	modelProperties           func() modelapi.ModelProperties
	tokenization              *tokenizationView
	samplingVocabulary        *samplingVocabularyView
	vocabulary                *vocabularyView
	tokenPiece                func(tokenizer.TokenID) (string, error)
	formatChat                func([]modelapi.ChatMessage) (string, error)
	formatChatWithOptions     func([]modelapi.ChatMessage, modelapi.ChatFormatOptions) (string, error)
	parseChatOutput           chatOutputParse
	newChatOutputStream       func([]modelapi.ChatTool) (modelapi.ChatOutputStream, error)
	newPromptChatOutputStream func(string, []tokenizer.TokenID, []modelapi.ChatTool) (modelapi.ChatOutputStream, error)
	chatToolGrammar           func([]modelapi.ChatTool, bool, bool, bool) (string, string, []string, error)
	formatInfillTokens        func([]tokenizer.TokenID, []tokenizer.TokenID, []tokenizer.TokenID, []modelapi.InfillExtra, modelapi.InfillFormatOptions) ([]tokenizer.TokenID, error)
	tokenizeDryBreakers       func([]string) ([][]int, error)
	tokenizeGrammarChoices    func([]string) (*sampling.TokenGrammar, error)
	compileGBNF               func(string, string) (*sampling.GBNFGrammar, error)
	compileLazyGBNF           func(string, string, []string, []tokenizer.TokenID) (*sampling.GBNFGrammar, error)
	samplingInfillVocabulary  func() (*sampling.InfillVocabulary, error)
	loraAdapters              func() []modelapi.LoRAAdapterInfo
	recipeRuntimeDescription  func(recipe.Task) (modelrecipe.RuntimeDescription, error)
	realizedResidency         func() recipe.RealizedResidency
	runtimePolicy             func() modelrecipe.RuntimePolicy

	deviceMemoryStats    memoryStatsReading
	deviceMemory         func(context.Context) (devicestats.DeviceMemory, error)
	cardReadings         func(context.Context) ([]devicestats.CardReading, error)
	deviceExecutionStats func() (devicestats.ExecutionStats, error)
}

// chatOutputParse separates a generated turn's content, reasoning and tool calls (modelapi.ChatOutputParser).
type chatOutputParse func(string, []modelapi.ChatTool) (modelapi.ChatMessage, error)

// memoryStatsReading reads the served model's device allocations (deviceMemoryAPI).
type memoryStatsReading func() (devicestats.MemoryStats, error)

// DeviceMemoryStats takes the reading (deviceMemoryAPI).
func (read memoryStatsReading) DeviceMemoryStats() (devicestats.MemoryStats, error) {
	return read()
}

// tokenizationView is the model's text tokenizer (tokenizationAPI).
type tokenizationView struct {
	tokenizeText   func(string, bool, bool) ([]tokenizer.TokenID, error)
	detokenize     func([]tokenizer.TokenID, modelapi.TokenRenderMode) (string, error)
	vocabularySize func() int
}

// textTokenizer is the model's text tokenizer as a projector takes it.
type textTokenizer func(string, bool, bool) ([]tokenizer.TokenID, error)

// TokenizeText tokenizes text (modelapi.ImageTokenizer).
func (tokenize textTokenizer) TokenizeText(text string, addSpecial, parseSpecial bool) ([]tokenizer.TokenID, error) {
	return tokenize(text, addSpecial, parseSpecial)
}

// placeholderRuns is a tokenizer that places a media prompt's placeholder runs itself, which a projector asks for.
type placeholderRuns interface {
	TokenizeTextRuns(string, string, []int, bool) ([]tokenizer.TokenID, []int, error)
	TokenizeTextMarkers(string, string, []int, bool) ([]tokenizer.TokenID, []int, error)
}

// runTokenizer is a model's text tokenizer with its placeholder runs.
type runTokenizer struct {
	textTokenizer
	runs, markers func(string, string, []int, bool) ([]tokenizer.TokenID, []int, error)
}

// TokenizeTextRuns tokenizes a media prompt with verified placeholder runs (placeholderRuns).
func (t runTokenizer) TokenizeTextRuns(text, placeholder string, counts []int, addSpecial bool) ([]tokenizer.TokenID, []int, error) {
	return t.runs(text, placeholder, counts, addSpecial)
}

// TokenizeTextMarkers tokenizes a media prompt with compact run markers (placeholderRuns).
func (t runTokenizer) TokenizeTextMarkers(text, placeholder string, counts []int, addSpecial bool) ([]tokenizer.TokenID, []int, error) {
	return t.markers(text, placeholder, counts, addSpecial)
}

// samplingVocabularyView is the vocabulary sampling reads (samplingVocabulary).
type samplingVocabularyView struct {
	tokenize  func(string) ([]tokenizer.TokenID, error)
	eogTokens func() []tokenizer.TokenID
	size      func() int
}

// vocabularyView lists the model's vocabulary (vocabularyInspectionAPI).
type vocabularyView struct {
	length func() int
	token  func(tokenizer.TokenID) (tokenizer.Token, bool)
}

// errServedModelOffCard answers a device reading while no served model is on the card to read: parked, closed, or
// lost by a restore that failed.
var errServedModelOffCard = errors.New("server: the served model is off the card")

// residentReader holds the served model on the card for a reading (capabilityruntime.ModelSessionDirector.ReadResident).
type residentReader interface {
	ReadResident(func()) bool
}

// onCard is read taken with the served model held on the card by sessions, or errServedModelOffCard where none is.
func onCard[T any](sessions residentReader, read func(context.Context) (T, error)) func(context.Context) (T, error) {
	return func(ctx context.Context) (T, error) {
		return heldOnCard(sessions, func() (T, error) { return read(ctx) })()
	}
}

// heldOnCard is a reading of the served model that takes no context, an accounting read (device.Worker), taken only
// while sessions hold the model on the card, as onCard takes one that does.
func heldOnCard[T any](sessions residentReader, read func() (T, error)) func() (T, error) {
	return func() (value T, err error) {
		if !sessions.ReadResident(func() { value, err = read() }) {
			return value, errServedModelOffCard
		}
		return value, err
	}
}

// newServedHost takes the host view of model once, with its device readings held on the card by sessions.
func newServedHost(model, generation modelapi.Generator, sessions residentReader) servedHost {
	var host servedHost
	host.controlVectors = acceptsControl(generation)
	if declared, ok := generation.(interface{ LoopProfile() modelapi.LoopProfile }); ok {
		host.loops = declared.LoopProfile()
	}
	_, host.refusesText = model.(interface{ textGenerationRefused() })
	_, host.ranks = model.(modelapi.Ranker)
	if capability, ok := model.(modelapi.RankCapability); ok && host.ranks {
		host.ranks = capability.SupportsRank()
	}
	if declared, ok := model.(speculativeDraftAPI); ok {
		host.draftTokens, host.speculatesByDefault = declared.SpeculativeDraftTokens(), declared.SpeculatesByDefault()
	}
	if api, ok := model.(modelPropertiesAPI); ok {
		host.modelProperties = api.ModelProperties
	}
	if api, ok := model.(tokenizationAPI); ok {
		host.tokenization = &tokenizationView{api.TokenizeText, api.Detokenize, api.SamplingVocabularySize}
		host.promptTokenizer = textTokenizer(api.TokenizeText)
		if runs, ok := model.(placeholderRuns); ok {
			host.promptTokenizer = runTokenizer{textTokenizer(api.TokenizeText), runs.TokenizeTextRuns, runs.TokenizeTextMarkers}
		}
	}
	switch model.(type) {
	case modelapi.Embedder, modelapi.AdvancedEmbedder:
		host.embeds = true
	case modelapi.TokenEmbedder, modelapi.AdvancedTokenEmbedder, modelapi.ProjectedEmbedder:
		host.embeds = host.tokenization != nil
	}
	if api, ok := model.(samplingVocabulary); ok {
		host.samplingVocabulary = &samplingVocabularyView{api.TokenizeSamplingText, api.SamplingEOGTokens, api.SamplingVocabularySize}
	}
	if api, ok := model.(vocabularyInspectionAPI); ok {
		host.vocabulary = &vocabularyView{api.VocabularyLen, api.VocabularyToken}
	}
	if api, ok := model.(tokenPieceAPI); ok {
		host.tokenPiece = api.TokenPiece
	}
	if api, ok := model.(modelapi.ChatFormatter); ok {
		host.formatChat = api.FormatChat
	}
	if api, ok := model.(modelapi.ChatTemplate); ok {
		host.formatChatWithOptions = api.FormatChatWithOptions
	}
	if api, ok := model.(modelapi.ChatOutputParser); ok {
		host.parseChatOutput = api.ParseChatOutput
	}
	if api, ok := model.(modelapi.ChatOutputStreamProvider); ok {
		host.newChatOutputStream = api.NewChatOutputStream
	}
	if api, ok := model.(modelapi.PromptChatOutputStreamProvider); ok {
		host.newPromptChatOutputStream = api.NewChatOutputStreamForPrompt
	}
	if api, ok := model.(modelapi.ChatToolGrammarProvider); ok {
		host.chatToolGrammar = api.ChatToolGrammar
	}
	if api, ok := model.(infillFormatter); ok {
		host.formatInfillTokens = api.FormatInfillTokens
	}
	if api, ok := model.(dryBreakerTokenizer); ok {
		host.tokenizeDryBreakers = api.TokenizeDryBreakers
	}
	if api, ok := model.(grammarChoiceTokenizer); ok {
		host.tokenizeGrammarChoices = api.TokenizeGrammarChoices
	}
	if api, ok := model.(gbnfCompiler); ok {
		host.compileGBNF = api.CompileGBNF
	}
	if api, ok := model.(lazyGBNFCompiler); ok {
		host.compileLazyGBNF = api.CompileLazyGBNF
	}
	if api, ok := model.(infillVocabularyProvider); ok {
		host.samplingInfillVocabulary = api.SamplingInfillVocabulary
	}
	if api, ok := model.(loRAAdaptersAPI); ok {
		host.loraAdapters = api.LoRAAdapters
	}
	if api, ok := model.(recipeInspectionAPI); ok {
		host.recipeRuntimeDescription = api.RecipeRuntimeDescription
	}
	if api, ok := model.(interface {
		RealizedResidency() recipe.RealizedResidency
	}); ok {
		host.realizedResidency = api.RealizedResidency
	}
	if api, ok := model.(runtimePolicyProvider); ok {
		host.runtimePolicy = api.RuntimePolicy
	}
	_, host.hiddenStates = model.(modelapi.HiddenStateCapture)
	if capability, ok := model.(modelapi.HiddenStateCapability); ok && host.hiddenStates {
		host.hiddenStates = capability.SupportsHiddenStateCapture()
	}
	if api, ok := model.(modelapi.AttentionCaptureProvider); ok {
		host.attention = len(api.AttentionCaptureLayers()) > 0
	}
	if api, ok := model.(deviceMemoryAPI); ok {
		host.deviceMemoryStats = heldOnCard(sessions, api.DeviceMemoryStats)
	}
	if api, ok := model.(deviceMemoryOwnersAPI); ok {
		host.deviceMemory = onCard(sessions, api.DeviceMemory)
	}
	if api, ok := model.(cardReadingsAPI); ok {
		host.cardReadings = onCard(sessions, api.CardReadings)
	}
	if api, ok := model.(deviceExecutionAPI); ok {
		host.deviceExecutionStats = heldOnCard(sessions, api.DeviceExecutionStats)
	}
	return host
}

// properties are the model's properties, none where it states none.
func (host servedHost) properties() modelapi.ModelProperties {
	if host.modelProperties == nil {
		return modelapi.ModelProperties{}
	}
	return host.modelProperties()
}

func (host servedHost) canFormatChat() bool {
	return host.formatChat != nil || host.formatChatWithOptions != nil
}

// formatChatRequest renders a chat request through the model's template: plainly where it asks for nothing more, and
// with its tools, generation prompt, thinking and template arguments otherwise.
func (host servedHost) formatChatRequest(
	messages []modelapi.ChatMessage,
	tools []modelapi.ChatTool,
	addGenerationPrompt *bool,
	kwargs map[string]any,
) (string, error) {
	addPrompt := true
	if addGenerationPrompt != nil {
		addPrompt = *addGenerationPrompt
	}
	enableThinking, extras, err := chatTemplateKwargs(kwargs)
	if err != nil {
		return "", err
	}
	if host.formatChat != nil && len(tools) == 0 && addPrompt && enableThinking && len(extras) == 0 {
		return host.formatChat(messages)
	}
	if host.formatChatWithOptions == nil {
		return "", errors.New("tool-aware chat formatting is unavailable")
	}
	return host.formatChatWithOptions(messages, modelapi.ChatFormatOptions{
		Tools:               tools,
		AddGenerationPrompt: addPrompt,
		EnableThinking:      enableThinking,
		TemplateKwargs:      extras,
	})
}
