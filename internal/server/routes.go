package server

import (
	"net/http"
	"strings"
	"sync"

	"overgo/internal/apimanifest"
	"overgo/internal/artifact"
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
		FantasiModels:             fantasiRoute((*Handler).fantasiModels),
		FantasiCapabilities:       fantasiRoute((*Handler).fantasiCapabilities),
		FantasiStatus:             fantasiRoute((*Handler).fantasiStatus),
		FantasiImage:              fantasiRoute((*Handler).fantasiImage),
		FantasiVideo:              fantasiRoute((*Handler).fantasiVideo),
		FantasiJob:                fantasiRoute((*Handler).fantasiJob),
		FantasiCancel:             fantasiRoute((*Handler).fantasiCancel),
		FantasiPlan:               fantasiRoute((*Handler).fantasiPlan),
		FantasiSynth:              fantasiRoute((*Handler).fantasiSynth),
		FantasiSongJob:            fantasiRoute((*Handler).fantasiSongJob),
		NativeVideoGeneration:     (*Handler).nativeVideoGeneration,
		NativeAudioSpeech:         (*Handler).nativeAudioSpeech,
		NativeAudioGeneration:     (*Handler).nativeAudioGeneration,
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
		ExtractControl:            (*Handler).extractControl,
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
		EvaluationHistory:         evaluationRead("model", artifact.KindModel, EvaluationWorkspaceAPI.EvaluationHistory),
		EvaluationReport:          evaluationRead("id", artifact.KindEvaluation, EvaluationWorkspaceAPI.EvaluationReport),
		EvaluationFailures:        evaluationRead("id", artifact.KindEvaluation, EvaluationWorkspaceAPI.EvaluationFailures),
		EvaluationCompare:         (*Handler).evaluationCompare,
		GenerationCapabilities:    workflowRoute(workflowGeneration, (*Handler).workflowCapabilities),
		GenerationRun:             workflowRoute(workflowGeneration, (*Handler).workflowRun),
		CapabilityTools:           (*Handler).capabilityTools,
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
		VoiceTurn:            (*Handler).voiceTurn,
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
		StudioQuestion:       studioRoute((*Handler).studioQuestion),
		StudioOperation:      studioRoute((*Handler).studioOperation),
		StudioTools:          studioRoute((*Handler).studioTools),
		StudioFile:           studioRoute((*Handler).studioFile),
	})
})

type routeTemplate struct {
	route routeDescriptor
	parts []string
}

// routeIndex keeps exact paths on the fast path and compiles templates with one or more whole-segment parameters.
var routeIndex = sync.OnceValues(func() (map[string]routeDescriptor, []routeTemplate) {
	index := make(map[string]routeDescriptor)
	var templates []routeTemplate
	for _, route := range routeCatalog() {
		if route.Path == "" || len(route.Methods) == 0 || route.Handler == nil || index[route.Path].Path != "" {
			panic("server: invalid or duplicate route")
		}
		index[route.Path] = route
		if strings.Contains(route.Path, "{") {
			templates = append(templates, routeTemplate{route, strings.Split(route.Path, "/")})
		}
	}
	return index, templates
})
var versionedRouteFallback = routeDescriptor{Path: "/v1/", Authentication: routeBearer, Handler: (*Handler).serveWebUI}

func matchRoute(path string, request *http.Request) (routeDescriptor, bool) {
	routes, templates := routeIndex()
	if route, found := routes[path]; found && !strings.Contains(path, "{") {
		return route, true
	}
	parts := strings.Split(path, "/")
next:
	for _, template := range templates {
		if len(parts) != len(template.parts) {
			continue
		}
		for i, part := range template.parts {
			if strings.HasPrefix(part, "{") {
				if parts[i] == "" || parts[i] == "." || parts[i] == ".." {
					continue next
				}
			} else if parts[i] != part {
				continue next
			}
		}
		if request != nil {
			for i, part := range template.parts {
				if strings.HasPrefix(part, "{") {
					request.SetPathValue(part[1:len(part)-1], parts[i])
				}
			}
		}
		return template.route, true
	}
	return versionedRouteFallback, strings.HasPrefix(path, versionedRouteFallback.Path)
}
