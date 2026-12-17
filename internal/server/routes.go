package server

import (
	"net/http"
	"strings"
	"sync"

	"overgo/internal/apimanifest"
)

const routeBearer = apimanifest.Bearer

type routeHandler func(*Handler, http.ResponseWriter, *http.Request)
type routeDescriptor = apimanifest.Endpoint[routeHandler]

var routeCatalog = sync.OnceValue(func() []routeDescriptor {
	return apimanifest.Catalog(apimanifest.Handlers[routeHandler]{
		Health:                    (*Handler).health,
		Metrics:                   (*Handler).metrics,
		Models:                    (*Handler).models,
		Completions:               (*Handler).completions,
		NativeCompletions:         (*Handler).nativeCompletions,
		Infill:                    (*Handler).infill,
		ChatCompletions:           (*Handler).chatCompletions,
		Responses:                 (*Handler).responses,
		ChatInputTokens:           (*Handler).chatInputTokens,
		ResponsesInputTokens:      (*Handler).responsesInputTokens,
		AnthropicInputTokens:      (*Handler).anthropicInputTokens,
		AnthropicMessages:         (*Handler).anthropicMessages,
		Embeddings:                (*Handler).embeddings,
		NativeImageGeneration:     (*Handler).nativeImageGeneration,
		NativeVideoGeneration:     (*Handler).nativeVideoGeneration,
		NativeAudioSpeech:         (*Handler).nativeAudioSpeech,
		NativeAudioTranscriptions: (*Handler).nativeAudioTranscriptions,
		LiveTranscription:         (*Handler).liveTranscription,
		NativeEmbeddings:          (*Handler).nativeEmbeddings,
		Rerank:                    (*Handler).rerank,
		ApplyTemplate:             (*Handler).applyTemplate,
		Tokenize:                  (*Handler).tokenize,
		Detokenize:                (*Handler).detokenize,
		Properties:                (*Handler).properties,
		AnalyzeModel:              (*Handler).analyzeModel,
		AnalyzeVocab:              (*Handler).analyzeVocab,
		AnalyzeStates:             (*Handler).analyzeStates,
		AnalyzeAttention:          (*Handler).analyzeAttention,
		AnalyzeTensors:            (*Handler).analyzeTensors,
		AnalyzeTensorsSimilar:     (*Handler).analyzeTensorsSimilar,
		BrowseDatasets:            (*Handler).browseDatasets,
		PreviewDataset:            (*Handler).previewDataset,
		DraftDataset:              (*Handler).draftDataset,
		KeepExample:               (*Handler).keepExample,
		CaptionDataset:            (*Handler).captionDataset,
		BrowseRuns:                (*Handler).browseRuns,
		StoreDeltas:               (*Handler).storeDeltas,
		InteractionReplay:         (*Handler).interactionReplay,
		CapabilityBundles:         (*Handler).capabilityBundles,
		ActiveRecipe:              (*Handler).activeRecipe,
		CompositionInventory:      (*Handler).compositionInventory,
		ActivateComposition:       (*Handler).activateComposition,
		OperationStatus:           (*Handler).operationStatus,
		OperationInbox:            (*Handler).operationInbox,
		OperatorDecisions:         (*Handler).operatorDecisions,
		OperatorTimeline:          (*Handler).operatorTimeline,
		OperationDAG:              (*Handler).operationDAG,
		OperationCancel:           (*Handler).operationCancel,
		OperationDecision:         (*Handler).operationDecision,
		OperationWait:             (*Handler).operationWait,
		EvaluationCapabilities:    (*Handler).evaluationCapabilities,
		EvaluationRun:             (*Handler).evaluationRun,
		EvaluationHistory:         (*Handler).evaluationHistory,
		EvaluationReport:          (*Handler).evaluationReport,
		EvaluationFailures:        (*Handler).evaluationFailures,
		EvaluationCompare:         (*Handler).evaluationCompare,
		GenerationCapabilities:    workflowRoute(workflowGeneration, (*Handler).workflowCapabilities),
		GenerationRun:             workflowRoute(workflowGeneration, (*Handler).workflowRun),
		GenerationCommands:        workflowRoute(workflowGeneration, (*Handler).workflowCommands),
		PromptEnhance:             (*Handler).promptEnhance,
		GenerationPreview:         workflowRoute(workflowGeneration, (*Handler).workflowPreview),
		TrainingCapabilities:      workflowRoute(WorkflowTraining, (*Handler).workflowCapabilities),
		TrainingRun:               workflowRoute(WorkflowTraining, (*Handler).workflowRun),
		TrainingCommands:          workflowRoute(WorkflowTraining, (*Handler).workflowCommands),
		TrainingPreview:           workflowRoute(WorkflowTraining, (*Handler).workflowPreview),
		ModelBuildCapabilities:    workflowRoute(workflowModelBuild, (*Handler).workflowCapabilities),
		ModelBuildRun:             workflowRoute(workflowModelBuild, (*Handler).workflowRun),
		ModelBuildCommands:        workflowRoute(workflowModelBuild, (*Handler).workflowCommands),
		ExportCapabilities:        workflowRoute(workflowExport, (*Handler).workflowCapabilities),
		ExportRun:                 workflowRoute(workflowExport, (*Handler).workflowRun),
		ExportCommands:            workflowRoute(workflowExport, (*Handler).workflowCommands),
		ArtifactGallery:           (*Handler).artifactGallery,
		ArtifactContent:           (*Handler).artifactContent,
		ArtifactIntake:            (*Handler).artifactIntake,
		ArtifactLineage:           (*Handler).artifactLineage,
		ProviderKey:               (*Handler).providerKey,
		LibraryProviderModels:     (*Handler).libraryProviderModels,
		LibraryProviderRetire:     (*Handler).libraryProviderRetire,
		RuntimeSessions:           (*Handler).runtimeSessions,
		ScorecardView:             (*Handler).scorecardView,
		LoopStatus:                (*Handler).loopStatus,
		LoopStop:                  (*Handler).loopStop,
		RuntimeActivity:           (*Handler).runtimeActivity,
		RuntimeActivityStream:     (*Handler).runtimeActivityStream,
		RequestLog:                (*Handler).requestLog,
		RemotePeerAuthority:       (*Handler).remotePeerAuthority,
		SlotStatus:                (*Handler).slotStatus,
		SlotAction:                (*Handler).slotAction,
		LoraAdapters:              (*Handler).loraAdapters,
		CatalogModels:             (*Handler).catalogModels,
		HubSearch:                 (*Handler).hubSearch,
		HubDownloads:              (*Handler).hubDownloads,
		LibraryRegister:           (*Handler).libraryRegister,
		LibraryValidate:           (*Handler).libraryValidate,
		AgentTools:                agentRoute((*Handler).agentTools),
		AgentProvenance:           agentRoute((*Handler).agentProvenance),
		AgentSessionList:          agentRoute((*Handler).agentSessionList),
		AgentThread:               agentRoute((*Handler).agentThread),
		WorkspaceManifest:         (*Handler).workspaceManifest,
		WorkspaceSchema:           (*Handler).workspaceSchema,
		WorkspaceRoutes: func(h *Handler, response http.ResponseWriter, request *http.Request) {
			h.workspaceRoutes(response, request, apimanifest.Routes())
		},
		Conversations:        (*Handler).conversations,
		ConversationMessages: (*Handler).conversationMessages,
		ConversationLabel:    (*Handler).conversationLabel,
		ConversationFollow:   (*Handler).conversationFollow,
		ConversationCancel:   (*Handler).conversationCancel,
		ConversationInspect:  (*Handler).conversationInspect,
		OperationEvidence:    (*Handler).operationEvidence,
		AgentList:            agentRoute((*Handler).agentList),
		AgentSimpleCreate:    agentRoute((*Handler).agentSimpleCreate),
		AgentDefine:          agentRoute((*Handler).agentDefine),
		AgentActivate:        agentRoute((*Handler).agentActivate),
		AgentTransition:      agentRoute((*Handler).agentTransition),
		AgentStep:            agentRoute((*Handler).agentStep),
		AgentApprovalPreview: agentRoute((*Handler).agentApprovalPreview),
		AgentChat:            agentRoute((*Handler).agentChat),
		AgentObservables:     agentRoute((*Handler).agentObservables),
	})
})

// routeIndex is routeCatalog by path, and by parent where a route's last segment is a parameter.
var routeIndex = sync.OnceValues(func() (map[string]routeDescriptor, map[string]routeDescriptor) {
	return compileRouteIndex(routeCatalog())
})
var versionedRouteFallback = routeDescriptor{Path: "/v1/", Authentication: routeBearer, Handler: (*Handler).serveWebUI}

// routeParameter opens a route's last segment as a parameter (/slots/{id_slot}).
//   - such a route serves every path of one more segment under its parent
//   - the manifest keeps the template, as llama-server documents the route
const routeParameter = "{"

func compileRouteIndex(routes []routeDescriptor) (map[string]routeDescriptor, map[string]routeDescriptor) {
	index := make(map[string]routeDescriptor, len(routes))
	parents := make(map[string]routeDescriptor)
	for _, route := range routes {
		if route.Path == "" || len(route.Methods) == 0 || route.Handler == nil || index[route.Path].Path != "" {
			panic("server: invalid or duplicate route")
		}
		index[route.Path] = route
		if parent, segment := splitRoutePath(route.Path); strings.HasPrefix(segment, routeParameter) {
			parents[parent] = route
		}
	}
	return index, parents
}

func resolveRoute(path string) (routeDescriptor, bool) {
	routesByPath, routesByParent := routeIndex()
	if route, found := routesByPath[path]; found {
		return route, true
	}
	if parent, segment := splitRoutePath(path); segment != "" {
		if route, found := routesByParent[parent]; found {
			return route, true
		}
	}
	return versionedRouteFallback, strings.HasPrefix(path, versionedRouteFallback.Path)
}

// splitRoutePath parts a path at its last slash into the parent, slash included, and the last segment.
func splitRoutePath(path string) (string, string) {
	slash := strings.LastIndex(path, "/") + 1
	return path[:slash], path[slash:]
}
