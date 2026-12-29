package apimanifest

import "net/http"

// Bearer requires the server's bearer credential.
const Bearer = "bearer"

// CapabilityMCP is the stateless MCP endpoint shared by the server and connect.
const CapabilityMCP = "/mcp"

// Endpoint describes an HTTP route with its runtime binding or an empty placeholder.
type Endpoint[H any] struct {
	Path           string
	Authentication string
	Methods        []string
	Handler        H
	// Inventory: a successful call other than a GET changes the inventory its
	// path's first segment names, and the event hub tells every workspace.
	Inventory bool
	// Unrecorded: the request monitor leaves the route out, the monitor's own reads, the health
	// probes and metrics the page and any supervisor repeat every few seconds, and a subscription
	// that is held open for as long as a page listens.
	Unrecorded bool
	// HeldOpen: the answer is a subscription a page holds open for as long as it listens. The response says so, so a swap
	// proxy in front of the server does not wait for it to end when the model changes.
	HeldOpen bool
}

// Handlers supplies one binding per operation, shared by all its route aliases.
type Handlers[H any] struct {
	Health, Metrics, Models, Completions, NativeCompletions, Infill, ChatCompletions, Responses  H
	ChatInputTokens, ResponsesInputTokens, AnthropicInputTokens, AnthropicMessages, Embeddings   H
	NativeImageGeneration, NativeVideoGeneration, NativeAudioGeneration                          H
	NativeAudioSpeech, NativeAudioTranscriptions                                                 H
	FantasiModels, FantasiCapabilities, FantasiStatus, FantasiImage, FantasiVideo                H
	FantasiJob, FantasiCancel                                                                    H
	FantasiPlan, FantasiSynth, FantasiSongJob                                                    H
	LiveTranscription, NativeEmbeddings, Rerank, ApplyTemplate, Tokenize, Detokenize, Properties H
	AnalyzeModel, AnalyzeVocab, AnalyzeStates, ExtractControl, AnalyzeAttention, AnalyzeTensors  H
	AnalyzeTensorsSimilar, BrowseDatasets, PreviewDataset, DraftDataset, KeepExample             H
	CaptionDataset, BrowseRuns, StoreDeltas, InteractionReplay, CapabilityBundles, ActiveRecipe  H
	CompositionInventory, ActivateComposition, OperationStatus, OperationInbox                   H
	OperatorDecisions, OperatorTimeline, OperationDAG, OperationCancel, OperationDecision        H
	OperationWait, EvaluationCapabilities, EvaluationRun, EvaluationHistory, EvaluationReport    H
	EvaluationFailures, EvaluationCompare, GenerationCapabilities, GenerationRun                 H
	GenerationCommands, PromptEnhance, GenerationPreview, TrainingCapabilities, TrainingRun      H
	TrainingCommands, TrainingPreview, ModelBuildCapabilities, ModelBuildRun, ModelBuildCommands H
	ExportCapabilities, ExportRun, ExportCommands, ArtifactGallery, ArtifactContent              H
	ArtifactIntake, ArtifactLineage, ProviderKey, LibraryProviderModels, LibraryProviderRetire   H
	RuntimeSessions, ScorecardView, LoopStatus, LoopStop, RuntimeActivity, RuntimeActivityStream H
	RequestLog, RemotePeerAuthority, SlotStatus, SlotAction, LoraAdapters, CatalogModels         H
	HubSearch, HubDownloads, LibraryRegister, LibraryValidate, AgentTools, AgentProvenance       H
	AgentSessionList, AgentThread, WorkspaceManifest, WorkspaceSchema, WorkspaceRoutes           H
	Conversations, ConversationMessages, ConversationLabel, ConversationFollow, VoiceTurn        H
	ConversationCancel, ConversationInspect, OperationEvidence, AgentList, AgentSimpleCreate     H
	AgentDefine, AgentActivate, AgentTransition, AgentStep, AgentApprovalPreview, AgentChat      H
	AgentObservables, StudioQuestion, StudioOperation, StudioTools, StudioFile, CapabilityTools  H
}

// Catalog binds the HTTP interface to the supplied operations.
func Catalog[H any](h Handlers[H]) []Endpoint[H] {
	routes := []Endpoint[H]{
		{Path: "/health", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Health, Unrecorded: true},
		{Path: "/healthz", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Health, Unrecorded: true},
		{Path: "/v1/health", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Health, Unrecorded: true},
		{Path: "/metrics", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Metrics, Unrecorded: true},
		{Path: "/v1/models", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Models},
		{Path: "/models", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.Models},
		{Path: "/v1/completions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Completions},
		{Path: "/completion", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeCompletions},
		{Path: "/completions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeCompletions},
		{Path: "/infill", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Infill},
		{Path: "/v1/chat/completions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ChatCompletions},
		{Path: "/chat/completions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ChatCompletions},
		{Path: "/responses", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Responses},
		{Path: "/v1/responses", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Responses},
		{Path: "/chat/completions/input_tokens", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ChatInputTokens},
		{Path: "/v1/chat/completions/input_tokens", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ChatInputTokens},
		{Path: "/responses/input_tokens", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ResponsesInputTokens},
		{Path: "/v1/responses/input_tokens", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ResponsesInputTokens},
		{Path: "/v1/messages/count_tokens", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AnthropicInputTokens},
		{Path: "/v1/messages", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AnthropicMessages},
		{Path: "/v1/embeddings", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Embeddings},
		{Path: "/v1/images/generations", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeImageGeneration},
		{Path: "/v1/videos/generations", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeVideoGeneration},
		{Path: "/v1/audio/generations", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeAudioGeneration},
		{Path: "/v1/audio/speech", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeAudioSpeech},
		{Path: "/v1/audio/transcriptions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeAudioTranscriptions},
		{Path: "/v1/audio/transcriptions/live", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LiveTranscription},
		{Path: "/embedding", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeEmbeddings},
		{Path: "/embeddings", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.NativeEmbeddings},
		{Path: "/rerank", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Rerank},
		{Path: "/reranking", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Rerank},
		{Path: "/v1/rerank", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Rerank},
		{Path: "/v1/reranking", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Rerank},
		{Path: "/apply-template", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ApplyTemplate},
		{Path: "/tokenize", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Tokenize},
		{Path: "/detokenize", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.Detokenize},
		{Path: "/props", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.Properties},
		{Path: "/analyze/model", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AnalyzeModel},
		{Path: "/analyze/vocab", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AnalyzeVocab},
		{Path: "/analyze/states", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AnalyzeStates},
		{Path: "/analyze/control-vector", Authentication: Bearer, Methods: []string{http.MethodGet, http.MethodPost}, Handler: h.ExtractControl},
		{Path: "/analyze/attention", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AnalyzeAttention},
		{Path: "/analyze/tensors", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AnalyzeTensors},
		{Path: "/analyze/tensors/similar", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AnalyzeTensorsSimilar},
		{Path: "/datasets", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.BrowseDatasets},
		{Path: "/datasets/preview", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.PreviewDataset},
		{Path: "/datasets/draft", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.DraftDataset, Inventory: true},
		{Path: "/datasets/keep", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.KeepExample, Inventory: true},
		{Path: "/datasets/captions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.CaptionDataset, Inventory: true},
		{Path: "/runs", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.BrowseRuns},
		{Path: "/store/deltas", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.StoreDeltas},
		{Path: "/interactions/replay", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.InteractionReplay},
		{Path: "/capabilities/bundles", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.CapabilityBundles},
		{Path: "/recipes/active", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ActiveRecipe},
		{Path: "/compositions", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.CompositionInventory},
		{Path: "/compositions/activate", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ActivateComposition, Inventory: true},
		{Path: "/operations", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperationStatus},
		{Path: "/operations/inbox", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperationInbox},
		{Path: "/operations/decisions", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperatorDecisions},
		{Path: "/operations/timeline", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperatorTimeline},
		{Path: "/operations/dag", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperationDAG},
		{Path: "/operations/cancel", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.OperationCancel},
		{Path: "/operations/decision", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.OperationDecision, Inventory: true},
		{Path: "/operations/wait", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperationWait},
		{Path: "/evaluations/capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.EvaluationCapabilities},
		{Path: "/evaluations/run", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.EvaluationRun},
		{Path: "/evaluations/history", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.EvaluationHistory},
		{Path: "/evaluations/report", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.EvaluationReport},
		{Path: "/evaluations/failures", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.EvaluationFailures},
		{Path: "/evaluations/compare", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.EvaluationCompare},
		{Path: "/generation/capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.GenerationCapabilities},
		{Path: "/generation/run", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.GenerationRun},
		{Path: CapabilityMCP, Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.CapabilityTools},
		{Path: "/generation/command", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.GenerationCommands},
		{Path: "/generation/enhance", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.PromptEnhance},
		{Path: "/generation/preview", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.GenerationPreview},
		{Path: "/training/capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.TrainingCapabilities},
		{Path: "/training/run", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.TrainingRun},
		{Path: "/training/command", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.TrainingCommands},
		{Path: "/training/preview", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.TrainingPreview},
		{Path: "/model-builder/capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ModelBuildCapabilities},
		{Path: "/model-builder/run", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ModelBuildRun},
		{Path: "/model-builder/command", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ModelBuildCommands},
		{Path: "/export/capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ExportCapabilities},
		{Path: "/export/run", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ExportRun},
		{Path: "/export/command", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ExportCommands},
		{Path: "/artifacts", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ArtifactGallery},
		{Path: "/artifacts/content", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ArtifactContent},
		{Path: "/artifacts/intake", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ArtifactIntake, Inventory: true},
		{Path: "/artifacts/lineage", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ArtifactLineage},
		{Path: "/providers/key", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ProviderKey},
		{Path: "/library/providers/models", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LibraryProviderModels},
		{Path: "/library/providers/retire", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LibraryProviderRetire, Inventory: true},
		{Path: "/runtime/sessions", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.RuntimeSessions},
		{Path: "/scorecard", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ScorecardView},
		{Path: "/loop/status", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.LoopStatus},
		{Path: "/loop/stop", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LoopStop},
		{Path: "/runtime/activity", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.RuntimeActivity},
		{Path: "/runtime/activity/stream", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.RuntimeActivityStream, Unrecorded: true, HeldOpen: true},
		{Path: "/requests", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.RequestLog, Unrecorded: true},
		{Path: "/runtime/peers", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.RemotePeerAuthority},
		{Path: "/slots", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.SlotStatus},
		{Path: "/slots/{id_slot}", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.SlotAction},
		{Path: "/lora-adapters", Authentication: Bearer, Methods: []string{http.MethodGet, http.MethodPost}, Handler: h.LoraAdapters, Inventory: true},
		{Path: "/catalog/models", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.CatalogModels},
		// Hub search reaches outward and downloads mutate local disk; agent
		// routes execute tools and expose session transcripts; the catalog shows
		// disk paths. All of them require the bearer credential -- only the served
		// model's own listing and the health/metrics probes stay public.
		{Path: "/hub/search", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.HubSearch},
		{Path: "/hub/downloads", Authentication: Bearer, Methods: []string{http.MethodGet, http.MethodPost, http.MethodDelete}, Handler: h.HubDownloads},
		{Path: "/library/register", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LibraryRegister, Inventory: true},
		{Path: "/library/validate", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.LibraryValidate, Inventory: true},
		{Path: "/agents/tools", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentTools},
		{Path: "/agents/provenance", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentProvenance},
		{Path: "/agents/sessions", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentSessionList},
		{Path: "/agents/thread", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentThread},
		// The workbench's own routes: the manifest, schema and route table are
		// public like the shell they feed; the operations evidence and the
		// agent workspace take the bearer credential. They
		// were a prefix chain in front of the asset handler with five copies of
		// the authorization block; the table owns them like every other route.
		{Path: "/workspace/manifest", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.WorkspaceManifest},
		{Path: "/workspace/schema", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.WorkspaceSchema},
		{Path: "/workspace/routes", Authentication: "public", Methods: []string{http.MethodGet}, Handler: h.WorkspaceRoutes},
		{Path: "/interactions", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.Conversations},
		{Path: "/interactions/messages", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ConversationMessages},
		{Path: "/interactions/label", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ConversationLabel, Inventory: true},
		{Path: "/interactions/follow", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ConversationFollow},
		{Path: "/interactions/voice", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.VoiceTurn, HeldOpen: true, Unrecorded: true},
		{Path: "/interactions/cancel", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.ConversationCancel},
		{Path: "/interactions/inspect", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.ConversationInspect},
		{Path: "/operations/evidence", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.OperationEvidence},
		{Path: "/agents", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentList},
		{Path: "/agents/create", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentSimpleCreate, Inventory: true},
		{Path: "/agents/definitions", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentDefine, Inventory: true},
		{Path: "/agents/activate", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentActivate, Inventory: true},
		{Path: "/agents/state", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentTransition, Inventory: true},
		{Path: "/agents/step", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentStep},
		{Path: "/agents/approval", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentApprovalPreview},
		{Path: "/agents/chat", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.AgentChat},
		{Path: "/agents/evidence", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.AgentObservables},
		{Path: "/bookstudio/mcp", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.StudioTools},
		{Path: "/bookstudio/file", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.StudioFile},
		{Path: "/local-ai/models.json", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.FantasiModels},
	}
	// What BookStudio does with films (bookstudio.Operations). A film changes in the background too, so BookStudio tells
	// the event hub itself.
	for _, question := range []string{"films", "film", "progress"} {
		routes = append(routes, Endpoint[H]{Path: "/bookstudio/" + question, Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.StudioQuestion})
	}
	for _, operation := range []string{"create", "edit", "undo", "rewrite", "make", "stop", "alternate", "depth-mask", "difference-mask", "finish-clip", "finish-still"} {
		routes = append(routes, Endpoint[H]{Path: "/bookstudio/" + operation, Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.StudioOperation})
	}
	for _, base := range []string{"/", "/local-ai/{recipe}/"} {
		routes = append(routes,
			Endpoint[H]{Path: base + "lm", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.FantasiPlan},
			Endpoint[H]{Path: base + "synth", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.FantasiSynth},
			Endpoint[H]{Path: base + "job", Authentication: Bearer, Methods: []string{http.MethodGet, http.MethodPost}, Handler: h.FantasiSongJob},
		)
		base += "sdcpp/v1/"
		routes = append(routes,
			Endpoint[H]{Path: base + "capabilities", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.FantasiCapabilities},
			Endpoint[H]{Path: base + "models/status", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.FantasiStatus},
			Endpoint[H]{Path: base + "img_gen", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.FantasiImage},
			Endpoint[H]{Path: base + "vid_gen", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.FantasiVideo},
			Endpoint[H]{Path: base + "jobs/{id}", Authentication: Bearer, Methods: []string{http.MethodGet}, Handler: h.FantasiJob},
			Endpoint[H]{Path: base + "jobs/{id}/cancel", Authentication: Bearer, Methods: []string{http.MethodPost}, Handler: h.FantasiCancel},
		)
	}
	return routes
}

// Routes projects the catalog into release metadata without linking the server.
func Routes() []Route {
	descriptors := Catalog(Handlers[struct{}]{})
	routes := make([]Route, 0, len(descriptors))
	for _, route := range descriptors {
		for _, method := range route.Methods {
			routes = append(routes, Route{Path: route.Path, Method: method, Authentication: route.Authentication})
		}
	}
	return routes
}
