package server

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/hfhub"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
)

// The hub workspace is the workbench's discovery surface: the local catalog
// with its evidence state, hub search over models and datasets, and verified
// download jobs that fill the data root. Every route is JSON over the same
// mux as the rest of the workbench.

// catalogModels lists every model the store activates for any task, as
// the discovery capability catalog proves them: activation aliases drive
// enumeration, presence is a stat of recorded bytes, and each task
// carries its own tier or defect. The inference activation also fills
// the flat recipe/tier fields so existing consumers keep their shape.
func (h *Handler) catalogModels(response http.ResponseWriter, request *http.Request) {
	if h.config.Repository == nil {
		writeError(response, http.StatusServiceUnavailable, "hub_unavailable", "no artifact repository is configured")
		return
	}
	entries, truncated, err := discovery.ModelCatalog(request.Context(), h.config.Repository, h.catalogMemo)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "catalog_error", err.Error())
		return
	}
	h.keepMemo()
	suiteNames, err := h.workspaceSuiteNames(request.Context())
	if err != nil {
		writeError(response, http.StatusInternalServerError, "catalog_error", err.Error())
		return
	}
	evidence := h.catalogEvidence(request.Context(), suiteNames)
	writeJSON(response, http.StatusOK, map[string]any{
		"models": catalogListing(entries, evidence), "truncated": truncated, "coverage": h.catalogCoverage(request.Context()),
	})
}

// catalogListing: the wire rows for catalogued entries with their evidence; the idle shell lists the same rows without evidence.
func catalogListing(entries []discovery.CatalogEntry, evidence evaluation.EvidenceIndex) []catalogModel {
	listed := make([]catalogModel, 0, len(entries))
	for _, entry := range entries {
		model := catalogModel{
			Model: idText(entry.Model), Location: entry.Location, Present: entry.Present, KeyEnvironment: entry.KeyEnvironment,
			Verification: string(entry.State.Verification), VerificationReason: entry.State.Reason,
		}
		if summary, measured := evidence.BenchmarksByLocation[entry.Location]; measured {
			model.Benchmark = &summary
		}
		for _, candidate := range entry.Candidates {
			if !slices.Contains(model.Candidates, candidate.Task) {
				model.Candidates = append(model.Candidates, candidate.Task)
			}
		}
		for _, capability := range entry.Capabilities {
			model.Capabilities = append(model.Capabilities, catalogCapability{
				Task: string(capability.Task), Recipe: idText(capability.Recipe),
				Tier: string(capability.Tier), Stale: capability.Stale,
			})
			if capability.Task == recipe.TaskInference {
				model.Recipe, model.Tier, model.Stale = idText(capability.Recipe), string(capability.Tier), capability.Stale
				model.Evals = evidence.EvaluationsByRecipe[capability.Recipe]
			}
		}
		guard, guarded := evidence.GuardsByLocation[entry.Location]
		// A guard that names no commit states none to have passed or failed at, though its rungs still measure memory.
		model.Support = catalogSupport(model, guard, guarded && guard.Commit != "")
		model.Memory = catalogMemory(model.Benchmark, guard)
		listed = append(listed, model)
	}
	return listed
}

// catalogCoverage reports the registered denominators beside the
// activation listing: how many architecture profiles and datasets the
// store SHOULD hold against how many it publishes. Coverage that cannot
// be derived reports its defect instead of vanishing.
func (h *Handler) catalogCoverage(ctx context.Context) map[string]any {
	coverage := map[string]any{}
	profiles, err := modelrecipe.InspectArchitectureProfileCatalog(ctx, h.config.Repository)
	if err != nil {
		coverage["profiles"] = map[string]any{"error": err.Error()}
	} else {
		coverage["profiles"] = map[string]any{
			"registered": profiles.Registered, "published": profiles.Published, "complete": profiles.Complete,
		}
	}
	datasets, err := dataset.InspectCatalog(ctx, h.config.Repository)
	if err != nil {
		coverage["datasets"] = map[string]any{"error": err.Error()}
	} else {
		coverage["datasets"] = map[string]any{
			"registered": datasets.Registered, "published": datasets.Published,
			"available": datasets.Available, "complete": datasets.Complete,
		}
	}
	return coverage
}

// catalogModel is the catalog's wire shape. A stale entry can carry invalid
// artifact identities; the codec refuses to marshal those, and one broken
// activation must not blank the whole catalog, so identities render as text
// with absence rendered empty. The flat recipe/tier/stale fields mirror the
// inference capability for consumers of the original inference-only shape.
type catalogModel struct {
	Model    string `json:"model"`
	Recipe   string `json:"recipe"`
	Tier     string `json:"tier,omitzero"`
	Location string `json:"location"`
	Present  bool   `json:"present"`
	Stale    string `json:"stale,omitzero"`
	// Verification is the model's state, what the store records of it, and VerificationReason what stands in its way.
	Verification       string `json:"verification"`
	VerificationReason string `json:"verification_reason,omitzero"`
	// KeyEnvironment names the variable a hosted model's provider key
	// lives in, so the page can take the key when the entry is refused.
	KeyEnvironment string              `json:"key_environment,omitzero"`
	Capabilities   []catalogCapability `json:"capabilities,omitempty"`
	// Candidates names the tasks the recipes a registration published run, for a model nothing has activated: what it
	// would run, unverified, so the chooser offers one that runs as text.
	Candidates []recipe.Task `json:"candidates,omitempty"`
	// Benchmark and Evals surface the model's committed evidence beside
	// its entry: perf from the latest benchmark claim, quality from the
	// latest evaluation per derived suite.
	Benchmark *evaluation.BenchmarkSummary `json:"benchmark,omitempty"`
	Evals     []evaluation.EvalSummary     `json:"evals,omitempty"`
	// Support grades how far the store's evidence trusts the model.
	Support modelSupport `json:"support"`
	// Memory is the device memory the model's runs measured, before it serves.
	Memory *modelMemory `json:"memory,omitempty"`
}

// modelMemory is a model's measured device memory: the bytes after load and
// the peak from its latest benchmark, the peak at each prompt length its
// latest long-form run climbed (cumulative since the model opened), and the
// device total each ran on. Nothing here extrapolates to a length no run
// measured.
type modelMemory struct {
	LoadBytes          uint64        `json:"load_bytes,omitzero"`
	PeakBytes          uint64        `json:"peak_bytes,omitzero"`
	DeviceBytes        uint64        `json:"device_bytes,omitzero"`
	Residency          string        `json:"residency,omitzero"`
	Context            []contextPeak `json:"context,omitempty"`
	ContextDeviceBytes uint64        `json:"context_device_bytes,omitzero"`
}

type contextPeak struct {
	PromptTokens int    `json:"prompt_tokens"`
	PeakBytes    uint64 `json:"peak_bytes"`
}

// catalogMemory gathers a model's measured device memory, or nil when no
// benchmark or long-form run measured any.
func catalogMemory(benchmark *evaluation.BenchmarkSummary, guard evaluation.GuardSummary) *modelMemory {
	var memory modelMemory
	if benchmark != nil {
		memory.LoadBytes, memory.PeakBytes = benchmark.DeviceAfterLoadBytes, benchmark.PeakDeviceBytes
		memory.DeviceBytes, memory.Residency = benchmark.DeviceTotalBytes, benchmark.RealizedResidency
	}
	for _, rung := range guard.Rungs {
		if rung.Measure.Memory.PeakBytes > 0 {
			memory.Context = append(memory.Context, contextPeak{PromptTokens: rung.Measure.PromptTokens, PeakBytes: rung.Measure.Memory.PeakBytes})
		}
	}
	if len(memory.Context) > 0 {
		memory.ContextDeviceBytes = guard.Device.TotalMemoryBytes
	}
	if memory.LoadBytes == 0 && memory.PeakBytes == 0 && len(memory.Context) == 0 {
		return nil
	}
	return &memory
}

// modelSupport is a model's support ladder: each rung held or not with the
// evidence behind it, and the tier, the highest trust rung held (registered,
// execution-verified, parity-checked); guarded and trainable stand beside it.
type modelSupport struct {
	Tier  string        `json:"tier"`
	Rungs []supportRung `json:"rungs"`
}

type supportRung struct {
	Name   string `json:"name"`
	Held   bool   `json:"held"`
	Detail string `json:"detail"`
}

// catalogSupport grades one catalogued model from its activations and its
// latest long-form record. Verification establishes successful execution.
// Parity requires a separate reference comparison.
func catalogSupport(model catalogModel, guard evaluation.GuardSummary, guarded bool) modelSupport {
	verified := model.Tier != "" && model.Stale == ""
	executed := supportRung{Name: "execution-verified", Held: verified,
		Detail: "a candidate execution produced valid evidence; quality depends on the verification's scope"}
	switch {
	case model.Stale != "":
		executed.Detail = "unservable: " + model.Stale
	case model.Tier == "":
		executed.Detail = "no verified inference activation"
	}
	tier := recipe.EvidenceTier(model.Tier)
	parity := supportRung{Name: "parity-checked", Held: verified && (tier == recipe.EvidenceParity || tier == recipe.EvidenceProduction),
		Detail: "no evidence matching a reference implementation"}
	if parity.Held {
		parity.Detail = "its output matched a reference implementation exactly"
	}
	long := supportRung{Name: "guarded", Held: guarded && guard.Verdict.Passed, Detail: "no long-form record"}
	switch {
	case long.Held:
		long.Detail = fmt.Sprintf("long-form guard passed at commit %.12s on inference surface %.12s; a later code change can expire it", guard.Commit, guard.Surface)
	case guarded:
		long.Detail = fmt.Sprintf("long-form guard failed its floors at commit %.12s", guard.Commit)
	}
	trainable := supportRung{Name: "trainable", Detail: "no training activation"}
	for _, capability := range model.Capabilities {
		if capability.Task == string(recipe.TaskTraining) && capability.Stale == "" {
			trainable.Held, trainable.Detail = true, "training recipe "+capability.Recipe+" is active"
		}
	}
	rungs := []supportRung{{Name: "registered", Held: true, Detail: "the store registers its weights at " + model.Location}, executed, parity, long, trainable}
	support := modelSupport{Tier: "registered", Rungs: rungs}
	for _, rung := range []supportRung{executed, parity} {
		if rung.Held {
			support.Tier = rung.Name
		}
	}
	return support
}

// catalogCapability is one task activation on a catalogued model.
type catalogCapability struct {
	Task   string `json:"task"`
	Recipe string `json:"recipe"`
	Tier   string `json:"tier,omitzero"`
	Stale  string `json:"stale,omitzero"`
}

func idText(id artifact.ID) string {
	if !id.Valid() {
		return ""
	}
	return id.String()
}

// hubSearch proxies one bounded discovery query to the configured hub.
func (h *Handler) hubSearch(response http.ResponseWriter, request *http.Request) {
	client, err := h.hubClient()
	if err != nil {
		writeError(response, http.StatusServiceUnavailable, "hub_unavailable", err.Error())
		return
	}
	query := hfhub.SearchQuery{
		Kind:   hfhub.KindModel,
		Search: request.URL.Query().Get("q"),
		Filter: request.URL.Query().Get("filter"),
		Limit:  defaultHubSearchLimit,
	}
	if request.URL.Query().Get("kind") == string(hfhub.KindDataset) {
		query.Kind = hfhub.KindDataset
	}
	if raw := request.URL.Query().Get("limit"); raw != "" {
		parsed, parseErr := strconv.Atoi(raw)
		if parseErr != nil || parsed <= 0 || parsed > maxHubSearchLimit {
			writeError(response, http.StatusBadRequest, "invalid_request", "limit must be a positive integer within the search bound")
			return
		}
		query.Limit = parsed
	}
	listings, err := client.Search(request.Context(), query)
	if err != nil {
		writeError(response, http.StatusBadGateway, "hub_error", err.Error())
		return
	}
	writeJSON(response, http.StatusOK, map[string]any{"results": listings})
}

// downloadJob is one hub download's observable state.
type downloadJob struct {
	ID          uint64 `json:"id"`
	Kind        string `json:"kind"`
	Repository  string `json:"repository"`
	Revision    string `json:"revision,omitzero"`
	Destination string `json:"destination"`
	State       string `json:"state"`
	Error       string `json:"error,omitzero"`
	File        string `json:"file,omitzero"`
	Received    int64  `json:"received"`
	Total       int64  `json:"total"`
	Files       int    `json:"files"`
	// transferring is true from admission until the job's transfer goroutine has unwound: a cancel changes the
	// job's state at once, but the connection and the files stay live until then, so only then does the job free
	// its slot and its place in the history.
	transferring bool
}

const (
	// defaultHubSearchLimit sizes an uninstructed hub search page; the limit
	// parameter overrides it per request up to maxHubSearchLimit.
	defaultHubSearchLimit = 20
	// maxHubSearchLimit bounds one proxied hub search.
	maxHubSearchLimit = 100

	downloadStateRunning   = "running"
	downloadStateSucceeded = "succeeded"
	downloadStateFailed    = "failed"
	downloadStateCancelled = "cancelled"
)

// errDownloadsShutDown refuses admission once the registry owns shutdown.
var errDownloadsShutDown = errors.New("download workspace is shut down")

type downloadRegistry struct {
	mu                      sync.Mutex
	next                    atomic.Uint64
	jobs                    map[uint64]*downloadJob
	cancels                 map[uint64]context.CancelFunc
	maxRunning, maxRetained int
	// transfers tracks every running transfer goroutine so shutdown
	// returns only after the last one unwound; closed refuses new work.
	transfers sync.WaitGroup
	closed    bool
	// publish carries every job to the runtime streams when a job changes
	// as a reader shows it (its state, file or whole percent).
	publish func(string, any)
}

// observe records a transfer's progress; the jobs publish only when this one
// reads differently (another file, another whole percent), so a transfer
// publishes at most one change per percent of each file.
func (r *downloadRegistry) observe(job *downloadJob, progress hfhub.Progress) {
	r.mu.Lock()
	defer r.mu.Unlock()
	changed := job.File != progress.Path || wholePercent(job.Received, job.Total) != wholePercent(progress.Received, progress.Total)
	job.File, job.Received, job.Total = progress.Path, progress.Received, progress.Total
	if changed {
		r.changedLocked()
	}
}

// changedLocked publishes every job; the caller holds mu.
func (r *downloadRegistry) changedLocked() {
	if r.publish != nil {
		r.publish("hub.downloads", r.snapshotLocked())
	}
}

func newDownloadRegistry(maxRunning, maxRetained int, publish func(string, any)) downloadRegistry {
	return downloadRegistry{maxRunning: maxRunning, maxRetained: maxRetained, publish: publish}
}

// admit registers a new job under the concurrency and retention
// bounds; a full running set is a refusal, and the oldest finished
// jobs make room for history.
func (r *downloadRegistry) admit(job *downloadJob, cancel context.CancelFunc) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return errDownloadsShutDown
	}
	running := 0
	for _, existing := range r.jobs {
		if existing.transferring {
			running++
		}
	}
	if running >= r.maxRunning {
		return fmt.Errorf("download backlog is full: %d transfer(s) already running", running)
	}
	if r.jobs == nil {
		r.jobs, r.cancels = map[uint64]*downloadJob{}, map[uint64]context.CancelFunc{}
	}
	for len(r.jobs) >= r.maxRetained {
		oldest := uint64(0)
		for id, existing := range r.jobs {
			if !existing.transferring && (oldest == 0 || id < oldest) {
				oldest = id
			}
		}
		if oldest == 0 {
			break
		}
		delete(r.jobs, oldest)
		delete(r.cancels, oldest)
	}
	job.transferring = true
	r.jobs[job.ID] = job
	r.cancels[job.ID] = cancel
	r.transfers.Add(1)
	r.changedLocked()
	return nil
}

// unwound records that a job's transfer goroutine has returned, which frees its slot and its place in the history.
func (r *downloadRegistry) unwound(job *downloadJob) {
	r.mu.Lock()
	defer r.mu.Unlock()
	job.transferring = false
}

// shutdown is the one download lifecycle owner on the way out: it stops
// admission, cancels every running transfer with the interruption
// recorded on the job, and returns only after the last transfer
// goroutine has unwound -- so close never races a write to disk. The
// transfer path retains identity-bound progress when its context ends.
func (r *downloadRegistry) shutdown() {
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return
	}
	r.closed = true
	for id, job := range r.jobs {
		if job.State != downloadStateRunning {
			continue
		}
		if stop := r.cancels[id]; stop != nil {
			stop()
		}
		job.State, job.Error = downloadStateCancelled, "server shutdown interrupted the transfer"
	}
	r.changedLocked()
	r.mu.Unlock()
	r.transfers.Wait()
}

// cancel stops one running job; finished jobs report their state.
func (r *downloadRegistry) cancel(id uint64) (string, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	job, found := r.jobs[id]
	if !found {
		return "", false
	}
	if job.State == downloadStateRunning {
		if stop := r.cancels[id]; stop != nil {
			stop()
		}
		job.State = downloadStateCancelled
		r.changedLocked()
	}
	return job.State, true
}

func (r *downloadRegistry) snapshot() []downloadJob {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.snapshotLocked()
}

func (r *downloadRegistry) snapshotLocked() []downloadJob {
	listed := make([]downloadJob, 0, len(r.jobs))
	for _, job := range r.jobs {
		listed = append(listed, *job)
	}
	slices.SortFunc(listed, func(left, right downloadJob) int { return cmp.Compare(right.ID, left.ID) })
	return listed
}

type downloadRequestBody struct {
	Kind       string `json:"kind"`
	Repository string `json:"repository"`
	Revision   string `json:"revision"`
	// Directory names the destination inside the configured download root;
	// empty derives it from the repository name.
	Directory string `json:"directory"`
	// Timeout is an optional Go duration covering resolution and transfer.
	// Empty or zero keeps the existing policy: run until completion, DELETE,
	// or server shutdown. Browser disconnect alone does not cancel the job.
	Timeout string `json:"timeout"`
}

// hubDownloads starts a download job (POST), lists jobs (GET), or
// cancels one (DELETE with ?id=). Jobs write only under the configured
// download root, through the client's verified download path.
func (h *Handler) hubDownloads(response http.ResponseWriter, request *http.Request) {
	switch request.Method {
	case http.MethodGet:
		writeJSON(response, http.StatusOK, map[string]any{"downloads": h.downloads.snapshot()})
	case http.MethodPost:
		h.startHubDownload(response, request)
	case http.MethodDelete:
		h.cancelHubDownload(response, request)
	}
}

func (h *Handler) startHubDownload(response http.ResponseWriter, request *http.Request) {
	client, err := h.hubClient()
	if err != nil {
		writeError(response, http.StatusServiceUnavailable, "hub_unavailable", err.Error())
		return
	}
	if h.repository == nil {
		writeError(response, http.StatusServiceUnavailable, "hub_unavailable", "no store is configured for hub downloads")
		return
	}
	var body downloadRequestBody
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	var timeout time.Duration
	if body.Timeout != "" {
		var err error
		timeout, err = time.ParseDuration(body.Timeout)
		if err != nil || timeout < 0 {
			writeError(response, http.StatusBadRequest, "invalid_request", "timeout must be a non-negative duration")
			return
		}
	}
	kind := hfhub.KindModel
	roots := h.repository.DataRoots()
	root := roots.Models
	if body.Kind == string(hfhub.KindDataset) {
		kind = hfhub.KindDataset
		root = roots.Datasets
	}
	if root == "" {
		writeError(response, http.StatusServiceUnavailable, "hub_unavailable", "store data root is unavailable")
		return
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		writeError(response, http.StatusInternalServerError, "hub_unavailable", err.Error())
		return
	}
	directory := strings.TrimSpace(body.Directory)
	if directory == "" {
		segments := strings.Split(body.Repository, "/")
		directory = segments[len(segments)-1]
	}
	destination, err := hubDestination(root, directory)
	if err != nil {
		writeError(response, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	job := &downloadJob{
		ID: h.downloads.next.Add(1), Kind: string(kind), Repository: body.Repository,
		Revision: body.Revision, Destination: destination, State: downloadStateRunning,
	}
	// The transfer detaches from the request context deliberately --
	// closing the browser tab must not abort a multi-gigabyte pull --
	// but every job carries its own cancel, reachable over DELETE.
	var ctx context.Context
	var cancel context.CancelFunc
	if timeout > 0 {
		ctx, cancel = context.WithTimeoutCause(context.Background(), timeout, fmt.Errorf("hub download caller budget: %w", context.DeadlineExceeded))
	} else {
		ctx, cancel = context.WithCancel(context.Background())
	}
	admitted := *job
	if err := h.downloads.admit(job, cancel); err != nil {
		cancel()
		if errors.Is(err, errDownloadsShutDown) {
			writeError(response, http.StatusServiceUnavailable, "hub_unavailable", err.Error())
			return
		}
		writeError(response, http.StatusTooManyRequests, "download_backlog", err.Error())
		return
	}
	go func() {
		defer cancel()
		h.runHubDownload(ctx, client, kind, body, destination, job)
	}()
	writeJSON(response, http.StatusAccepted, admitted)
}

func (h *Handler) cancelHubDownload(response http.ResponseWriter, request *http.Request) {
	id, err := strconv.ParseUint(request.URL.Query().Get("id"), identifierRadix, identifierBits)
	if err != nil || id == 0 {
		writeError(response, http.StatusBadRequest, "invalid_request", "cancel requires a numeric job id")
		return
	}
	state, found := h.downloads.cancel(id)
	if !found {
		writeError(response, http.StatusNotFound, "unknown_download", "no such download job")
		return
	}
	writeJSON(response, http.StatusOK, map[string]any{"id": id, "state": state})
}

func (h *Handler) runHubDownload(ctx context.Context, client *hfhub.Client, kind hfhub.RepoKind, body downloadRequestBody, destination string, job *downloadJob) {
	defer h.downloads.transfers.Done()
	defer h.downloads.unwound(job)
	resolved, err := client.Download(ctx, hfhub.DownloadRequest{
		Kind: kind, Repository: body.Repository, Revision: body.Revision, Destination: destination,
		Observe: func(progress hfhub.Progress) { h.downloads.observe(job, progress) },
	})
	h.downloads.mu.Lock()
	defer h.downloads.mu.Unlock()
	if job.State == downloadStateCancelled {
		return
	}
	defer h.downloads.changedLocked()
	if err != nil {
		job.State, job.Error = downloadStateFailed, err.Error()
		return
	}
	job.State, job.Files, job.Revision = downloadStateSucceeded, len(resolved.Files), resolved.Revision
}

// wholePercent is the transferred share a reader shows, in whole percent;
// an unknown total shows none, as zero does.
func wholePercent(received, total int64) int64 {
	if total <= 0 {
		return 0
	}
	return received * 100 / total
}

// hubDestination confines job directories to the configured root.
func hubDestination(root, directory string) (string, error) {
	if directory == "" || strings.ContainsAny(directory, "/\\") || strings.Contains(directory, "..") {
		return "", errors.New("download directory must be one plain path segment")
	}
	return root + string('/') + directory, nil
}

func (h *Handler) hubClient() (*hfhub.Client, error) {
	return hfhub.New(h.config.HubEndpoint, h.config.HubToken)
}
