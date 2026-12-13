package server

import (
	"net/http"
	"slices"
	"strings"
	"sync"

	"overgo/internal/apimanifest"
)

type routeAuthentication string

const (
	routePublic routeAuthentication = "public"
	routeBearer routeAuthentication = "bearer"
)

type routeHandler func(*Handler, http.ResponseWriter, *http.Request)

type routeDescriptor struct {
	Path           string
	Authentication routeAuthentication
	Methods        []string
	Handler        routeHandler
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

var routeCatalog = sync.OnceValue(func() []routeDescriptor {
	// The route table names its own handler, which reads the table it is in: the handler reads the descriptors
	// built here (manifestRoutes), so naming APIManifestRoutes in it is no initialization cycle.
	var descriptors []routeDescriptor
	descriptors = []routeDescriptor{
		{Path: "/health", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).health, Unrecorded: true},
		{Path: "/healthz", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).health, Unrecorded: true},
		{Path: "/v1/health", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).health, Unrecorded: true},
		{Path: "/metrics", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).metrics, Unrecorded: true},
		{Path: "/v1/models", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).models},
		{Path: "/models", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).models},
		{Path: "/v1/completions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).completions},
		{Path: "/completion", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeCompletions},
		{Path: "/completions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeCompletions},
		{Path: "/infill", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).infill},
		{Path: "/v1/chat/completions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).chatCompletions},
		{Path: "/chat/completions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).chatCompletions},
		{Path: "/responses", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).responses},
		{Path: "/v1/responses", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).responses},
		{Path: "/chat/completions/input_tokens", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).chatInputTokens},
		{Path: "/v1/chat/completions/input_tokens", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).chatInputTokens},
		{Path: "/responses/input_tokens", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).responsesInputTokens},
		{Path: "/v1/responses/input_tokens", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).responsesInputTokens},
		{Path: "/v1/messages/count_tokens", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).anthropicInputTokens},
		{Path: "/v1/messages", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).anthropicMessages},
		{Path: "/v1/embeddings", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).embeddings},
		{Path: "/v1/images/generations", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeImageGeneration},
		{Path: "/v1/videos/generations", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeVideoGeneration},
		{Path: "/v1/audio/speech", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeAudioSpeech},
		{Path: "/v1/audio/transcriptions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeAudioTranscriptions},
		{Path: "/v1/audio/transcriptions/live", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).liveTranscription},
		{Path: "/embedding", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeEmbeddings},
		{Path: "/embeddings", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).nativeEmbeddings},
		{Path: "/rerank", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).rerank},
		{Path: "/reranking", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).rerank},
		{Path: "/v1/rerank", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).rerank},
		{Path: "/v1/reranking", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).rerank},
		{Path: "/apply-template", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).applyTemplate},
		{Path: "/tokenize", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).tokenize},
		{Path: "/detokenize", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).detokenize},
		{Path: "/props", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).properties},
		{Path: "/analyze/model", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).analyzeModel},
		{Path: "/analyze/vocab", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).analyzeVocab},
		{Path: "/analyze/states", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).analyzeStates},
		{Path: "/analyze/attention", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).analyzeAttention},
		{Path: "/analyze/tensors", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).analyzeTensors},
		{Path: "/analyze/tensors/similar", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).analyzeTensorsSimilar},
		{Path: "/datasets", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).browseDatasets},
		{Path: "/datasets/preview", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).previewDataset},
		{Path: "/datasets/draft", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).draftDataset, Inventory: true},
		{Path: "/datasets/keep", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).keepExample, Inventory: true},
		{Path: "/datasets/captions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).captionDataset, Inventory: true},
		{Path: "/runs", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).browseRuns},
		{Path: "/store/deltas", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).storeDeltas},
		{Path: "/interactions/replay", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).interactionReplay},
		{Path: "/capabilities/bundles", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).capabilityBundles},
		{Path: "/recipes/active", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).activeRecipe},
		{Path: "/compositions", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).compositionInventory},
		{Path: "/compositions/activate", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).activateComposition, Inventory: true},
		{Path: "/operations", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operationStatus},
		{Path: "/operations/inbox", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operationInbox},
		{Path: "/operations/decisions", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operatorDecisions},
		{Path: "/operations/timeline", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operatorTimeline},
		{Path: "/operations/dag", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operationDAG},
		{Path: "/operations/cancel", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).operationCancel},
		{Path: "/operations/decision", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).operationDecision, Inventory: true},
		{Path: "/operations/wait", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operationWait},
		{Path: "/evaluations/capabilities", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).evaluationCapabilities},
		{Path: "/evaluations/run", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).evaluationRun},
		{Path: "/evaluations/history", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).evaluationHistory},
		{Path: "/evaluations/report", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).evaluationReport},
		{Path: "/evaluations/failures", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).evaluationFailures},
		{Path: "/evaluations/compare", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).evaluationCompare},
		{Path: "/generation/capabilities", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: workflowRoute(workflowGeneration, (*Handler).workflowCapabilities)},
		{Path: "/generation/run", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowGeneration, (*Handler).workflowRun)},
		{Path: "/generation/command", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowGeneration, (*Handler).workflowCommands)},
		{Path: "/generation/enhance", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).promptEnhance},
		{Path: "/generation/preview", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowGeneration, (*Handler).workflowPreview)},
		{Path: "/training/capabilities", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: workflowRoute(WorkflowTraining, (*Handler).workflowCapabilities)},
		{Path: "/training/run", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(WorkflowTraining, (*Handler).workflowRun)},
		{Path: "/training/command", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(WorkflowTraining, (*Handler).workflowCommands)},
		{Path: "/training/preview", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(WorkflowTraining, (*Handler).workflowPreview)},
		{Path: "/model-builder/capabilities", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: workflowRoute(workflowModelBuild, (*Handler).workflowCapabilities)},
		{Path: "/model-builder/run", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowModelBuild, (*Handler).workflowRun)},
		{Path: "/model-builder/command", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowModelBuild, (*Handler).workflowCommands)},
		{Path: "/export/capabilities", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: workflowRoute(workflowExport, (*Handler).workflowCapabilities)},
		{Path: "/export/run", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowExport, (*Handler).workflowRun)},
		{Path: "/export/command", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: workflowRoute(workflowExport, (*Handler).workflowCommands)},
		{Path: "/artifacts", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).artifactGallery},
		{Path: "/artifacts/content", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).artifactContent},
		{Path: "/artifacts/intake", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).artifactIntake, Inventory: true},
		{Path: "/artifacts/lineage", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).artifactLineage},
		{Path: "/providers/key", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).providerKey},
		{Path: "/library/providers/models", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).libraryProviderModels},
		{Path: "/library/providers/retire", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).libraryProviderRetire, Inventory: true},
		{Path: "/runtime/sessions", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).runtimeSessions},
		{Path: "/scorecard", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).scorecardView},
		{Path: "/loop/status", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).loopStatus},
		{Path: "/loop/stop", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).loopStop},
		{Path: "/runtime/activity", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).runtimeActivity},
		{Path: "/runtime/activity/stream", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).runtimeActivityStream, Unrecorded: true, HeldOpen: true},
		{Path: "/requests", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).requestLog, Unrecorded: true},
		{Path: "/runtime/peers", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).remotePeerAuthority},
		{Path: "/slots", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).slotStatus},
		{Path: "/slots/{id_slot}", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).slotAction},
		{Path: "/lora-adapters", Authentication: routeBearer, Methods: []string{http.MethodGet, http.MethodPost}, Handler: (*Handler).loraAdapters, Inventory: true},
		{Path: "/catalog/models", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).catalogModels},
		// Hub search reaches outward and downloads mutate local disk; agent
		// routes execute tools and expose session transcripts; the catalog shows
		// disk paths. All of them require the bearer credential -- only the served
		// model's own listing and the health/metrics probes stay public.
		{Path: "/hub/search", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).hubSearch},
		{Path: "/hub/downloads", Authentication: routeBearer, Methods: []string{http.MethodGet, http.MethodPost, http.MethodDelete}, Handler: (*Handler).hubDownloads},
		{Path: "/library/register", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).libraryRegister, Inventory: true},
		{Path: "/library/validate", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).libraryValidate, Inventory: true},
		{Path: "/agents/tools", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentTools)},
		{Path: "/agents/provenance", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentProvenance)},
		{Path: "/agents/sessions", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentSessionList)},
		{Path: "/agents/thread", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentThread)},
		// The workbench's own routes: the manifest, schema and route table are
		// public like the shell they feed; the operations evidence and the
		// agent workspace take the bearer credential. They
		// were a prefix chain in front of the asset handler with five copies of
		// the authorization block; the table owns them like every other route.
		{Path: "/workspace/manifest", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).workspaceManifest},
		{Path: "/workspace/schema", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: (*Handler).workspaceSchema},
		{Path: "/workspace/routes", Authentication: routePublic, Methods: []string{http.MethodGet}, Handler: func(h *Handler, response http.ResponseWriter, request *http.Request) {
			h.workspaceRoutes(response, request, manifestRoutes(descriptors))
		}},
		{Path: "/interactions", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).conversations},
		{Path: "/interactions/messages", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).conversationMessages},
		{Path: "/interactions/label", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).conversationLabel, Inventory: true},
		{Path: "/interactions/follow", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).conversationFollow},
		{Path: "/interactions/cancel", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: (*Handler).conversationCancel},
		{Path: "/interactions/inspect", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).conversationInspect},
		{Path: "/operations/evidence", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: (*Handler).operationEvidence},
		{Path: "/agents", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentList)},
		{Path: "/agents/create", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentSimpleCreate), Inventory: true},
		{Path: "/agents/definitions", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentDefine), Inventory: true},
		{Path: "/agents/activate", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentActivate), Inventory: true},
		{Path: "/agents/state", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentTransition), Inventory: true},
		{Path: "/agents/step", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentStep)},
		{Path: "/agents/approval", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentApprovalPreview)},
		{Path: "/agents/chat", Authentication: routeBearer, Methods: []string{http.MethodPost}, Handler: agentRoute((*Handler).agentChat)},
		{Path: "/agents/evidence", Authentication: routeBearer, Methods: []string{http.MethodGet}, Handler: agentRoute((*Handler).agentObservables)},
	}
	return descriptors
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

// APIManifestRoutes projects the runtime route authority into release metadata.
func APIManifestRoutes() []apimanifest.Route {
	return manifestRoutes(routeCatalog())
}

// manifestRoutes projects descriptors into the routes release metadata names, a route a method.
func manifestRoutes(descriptors []routeDescriptor) []apimanifest.Route {
	routes := make([]apimanifest.Route, 0, len(descriptors))
	for _, route := range descriptors {
		for _, method := range route.Methods {
			routes = append(routes, apimanifest.Route{
				Path: route.Path, Method: method, Authentication: string(route.Authentication),
			})
		}
	}
	return routes
}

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

func (r routeDescriptor) accepts(method string) bool {
	return slices.Contains(r.Methods, method)
}
