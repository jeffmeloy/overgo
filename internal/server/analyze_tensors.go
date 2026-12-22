package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/discovery"
	"overgo/internal/gguf"
	"overgo/internal/hfconvert"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/tensorstats"
)

type AnalysisPolicy struct {
	TensorSamples   uint64  `json:"tensor_samples"`
	TensorReadBytes uint64  `json:"tensor_read_bytes"`
	StatePositions  int     `json:"state_positions"`
	MDSIterations   int     `json:"mds_iterations"`
	MDSTolerance    float64 `json:"mds_tolerance"`
}

func (policy AnalysisPolicy) validate() error {
	if policy.TensorSamples == 0 || policy.TensorReadBytes == 0 || policy.StatePositions <= 0 ||
		policy.MDSIterations <= 0 || policy.MDSTolerance <= 0 || math.IsNaN(policy.MDSTolerance) || math.IsInf(policy.MDSTolerance, 0) {
		return errors.New("server: invalid analysis policy")
	}
	return nil
}

func (policy AnalysisPolicy) tensorMeasurementPolicy() modelartifact.MeasurementPolicy {
	return modelartifact.MeasurementPolicy{
		MaxSamplesPerTensor: policy.TensorSamples,
		MaxReadBytes:        policy.TensorReadBytes,
		SpectralMaxDim:      uint64(math.Sqrt(float64(policy.TensorReadBytes / binaryschema.Uint64Bytes))),
	}
}

// analyzeTensor is one tensor's storage identity plus its persisted measurement
// (name, characterization, and effective rank flatten into the JSON object).
// Model labels the owning model when the entry comes from the cross-model
// store catalog.
type analyzeTensor struct {
	Model   string   `json:"model,omitzero"`
	Storage string   `json:"storage"`
	Shape   []uint64 `json:"shape"`
	modelartifact.TensorMeasurement
}

// analyzeTensorsResponse returns a distribution-free value profile for every
// tensor in the loaded GGUF model. Each profile reports robust L-moments and
// energy descriptors of a bounded sample — measured functionals of the
// empirical distribution, never a fitted shape (see the workbench's
// distribution-free analysis principle).
type analyzeTensorsResponse struct {
	Model   string                          `json:"model"`
	Policy  modelartifact.MeasurementPolicy `json:"policy"`
	Count   int                             `json:"count"`
	Tensors []analyzeTensor                 `json:"tensors"`
	// Spectra is complete once the effective ranks are measured, pending while
	// the full pass runs (the profiles are the sampled ones), or failed.
	Spectra        string `json:"spectra"`
	SpectraFailure string `json:"spectra_failure,omitzero"`
}

// The full pass's states: the Tensors tab shows sampled profiles while pending.
const (
	spectraComplete = "complete"
	spectraPending  = "pending"
	spectraFailed   = "failed"
)

// analyzeTensors answers the sampled profiles at once while the full pass
// runs; ?wait=spectra holds the request until that pass ends.
func (h *Handler) analyzeTensors(response http.ResponseWriter, request *http.Request) {
	profiles, state, pass, ok := h.characterizeLoadedModel(request.Context(), response, request.URL.Query().Get("wait") == "spectra")
	if !ok {
		return
	}
	// The state is the one read with the profiles, so complete never labels sampled ones.
	result := analyzeTensorsResponse{
		Model:   h.config.ModelID,
		Policy:  h.config.Analysis.tensorMeasurementPolicy(),
		Count:   len(profiles),
		Tensors: profiles,
		Spectra: state,
	}
	if result.Spectra == spectraFailed {
		result.SpectraFailure = pass.failure.Error()
	}
	writeJSON(response, http.StatusOK, result)
}

// tensorSimilarNeighbor is one nearby tensor and its shape-feature distance.
type tensorSimilarNeighbor struct {
	Distance float64 `json:"distance"`
	analyzeTensor
}

// analyzeTensorsSimilarResponse returns the tensors whose value distributions
// are closest in shape to a named tensor, by exact distribution-free
// nearest-neighbor over scale-free descriptors. Pool names the retrieval
// source: "store-catalog" spans every measured model in OvergoDB;
// "loaded-model" is the single-model fallback when no catalog is committed.
type analyzeTensorsSimilarResponse struct {
	Target    analyzeTensor           `json:"target"`
	Metric    string                  `json:"metric"`
	Pool      string                  `json:"pool"`
	Neighbors []tensorSimilarNeighbor `json:"neighbors"`
}

func (h *Handler) analyzeTensorsSimilar(response http.ResponseWriter, request *http.Request) {
	name := request.URL.Query().Get("name")
	if name == "" {
		writeError(response, http.StatusBadRequest, "invalid_request", "name query parameter is required")
		return
	}
	k := 0
	if raw := request.URL.Query().Get("k"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 1 {
			writeError(response, http.StatusBadRequest, "invalid_request", "k must be a positive integer")
			return
		}
		k = parsed
	}
	profiles, source, err := h.storeComponentPool(request)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", "read the tensor catalog: "+err.Error())
		return
	}
	if len(profiles) == 0 {
		var ok bool
		profiles, _, _, ok = h.characterizeLoadedModel(request.Context(), response, false)
		if !ok {
			return
		}
		source = "loaded-model"
	}
	// Both pools name each profile's model by its inventory's owner, so the
	// served model is preferred by that name, never by its display name.
	targetIndex := -1
	served, err := h.servedTensorModel()
	if err != nil {
		writeError(response, http.StatusInternalServerError, "analysis_error", err.Error())
		return
	}
	targetModel := request.URL.Query().Get("model")
	pool := make([]tensorstats.Characterization, len(profiles))
	for i, profile := range profiles {
		pool[i] = profile.Characterization
		if profile.Name == name && (targetModel == "" || profile.Model == targetModel) &&
			(targetIndex < 0 || profile.Model == served) {
			targetIndex = i
		}
	}
	if targetIndex < 0 {
		writeError(response, http.StatusNotFound, "not_found", "tensor "+name+" is not in the "+source+" pool")
		return
	}
	if k == 0 {
		k = defaultNeighborCount(len(profiles))
	}
	k = min(k, len(profiles)-1)
	nearest := tensorstats.Nearest(pool, targetIndex, k)
	neighbors := make([]tensorSimilarNeighbor, len(nearest))
	for i, n := range nearest {
		neighbors[i] = tensorSimilarNeighbor{Distance: n.Distance, analyzeTensor: profiles[n.Index]}
	}
	writeJSON(response, http.StatusOK, analyzeTensorsSimilarResponse{
		Target:    profiles[targetIndex],
		Metric:    "rank-footrule",
		Pool:      source,
		Neighbors: neighbors,
	})
}

// storeComponentPool reads the retained cross-model tensor catalog: none where the server has no store, and a store
// that cannot be read fails rather than answering from another pool.
func (h *Handler) storeComponentPool(request *http.Request) ([]analyzeTensor, string, error) {
	store, err := h.browseStore(request.Context())
	if errors.Is(err, errBrowseRepositoryUnavailable) {
		return nil, "", nil
	}
	if err != nil {
		return nil, "", err
	}
	ctx := request.Context()
	var profiles []analyzeTensor
	err = visitTensorMeasurements(ctx, store, overgodb.DocumentOldestFirst, func(document modelartifact.TensorMeasurementDocument) error {
		inventory, ok, err := modelartifact.ReadTensorInventoryDocument(ctx, store, document.Inventory)
		if err != nil {
			return err
		}
		if !ok {
			return nil
		}
		model := inventory.Owner.String()
		for _, measurement := range document.Measurements {
			entry := analyzeTensor{Model: model, TensorMeasurement: measurement}
			if fact, ok := inventory.Tensor(measurement.Name); ok {
				entry.Storage, entry.Shape = fact.Storage, fact.Shape
			}
			profiles = append(profiles, entry)
		}
		return nil
	})
	if err != nil {
		return nil, "", err
	}
	return profiles, "store-catalog", nil
}

// characterizeLoadedModel opens the served model and profiles every tensor via
// the shared measurement pipeline, or writes an HTTP error and returns false.
func (h *Handler) characterizeLoadedModel(ctx context.Context, response http.ResponseWriter, wait bool) ([]analyzeTensor, string, *tensorPass, bool) {
	if h.config.Analysis == (AnalysisPolicy{}) {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "tensor analysis policy is unavailable")
		return nil, "", nil, false
	}
	if h.host.modelProperties == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "model properties are unavailable")
		return nil, "", nil, false
	}
	path := h.host.modelProperties().Path
	if path == "" {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "model path is unavailable for tensor analysis")
		return nil, "", nil, false
	}
	file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "model_read_failed", "open model: "+err.Error())
		return nil, "", nil, false
	}
	defer file.Close()
	profiles, state, pass, err := h.characterizeGGUF(ctx, path, file, h.config.Analysis.tensorMeasurementPolicy(), wait)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "tensor_characterization_failed", err.Error())
		return nil, "", nil, false
	}
	return profiles, state, pass, true
}

type tensorFile struct{ path, version string }

// servedTensorModel names the served model as the tensor pool names each
// model, by its inventory's owner, from the cached inventory; empty when no
// model file is served, and why its inventory cannot be read where it cannot.
func (h *Handler) servedTensorModel() (string, error) {
	path := h.host.properties().Path
	if path == "" {
		return "", nil
	}
	inventory, err := h.servedTensorInventory(context.Background(), path, nil)
	if err != nil {
		return "", fmt.Errorf("the served model's tensor inventory: %w", err)
	}
	return inventory.Owner.String(), nil
}

// servedTensorInventory answers the model file's tensor inventory, hashing
// the file only when its identity on disk changed; a nil file is opened only
// when the inventory must be built.
func (w *workbenchWorkspace) servedTensorInventory(ctx context.Context, path string, file *gguf.File) (modelartifact.TensorInventoryDocument, error) {
	version, err := discovery.ModelVersion(path)
	if err != nil {
		return modelartifact.TensorInventoryDocument{}, err
	}
	key := tensorFile{path: path, version: version}
	if held, ok := w.tensorInventories.Load(key); ok {
		return held.(modelartifact.TensorInventoryDocument), nil
	}
	if file == nil {
		if file, err = gguf.OpenThrough(path, hfconvert.OpenDirectory); err != nil {
			return modelartifact.TensorInventoryDocument{}, err
		}
		defer file.Close()
	}
	inventory, err := modelartifact.FromGGUFContext(ctx, file, artifact.KindModel, w.catalogMemo.Claim)
	if err != nil {
		return modelartifact.TensorInventoryDocument{}, err
	}
	after, err := discovery.ModelVersion(path)
	if err != nil || version == "" || version != after {
		return modelartifact.TensorInventoryDocument{}, errors.Join(err, errors.New("model changed during tensor inventory"))
	}
	w.tensorInventories.Store(key, inventory.TensorInventory)
	return inventory.TensorInventory, nil
}

// characterizeGGUF pairs each measurement of the model's tensors with its
// storage and shape facts and answers the full pass's state that goes with
// those profiles. A full measuring pass reads every tensor (minutes on a
// served model), so it runs once per inventory and policy: the handler keeps
// the document, and a store keeps it across restarts.
func (h *Handler) characterizeGGUF(ctx context.Context, path string, file *gguf.File, policy modelartifact.MeasurementPolicy, wait bool) ([]analyzeTensor, string, *tensorPass, error) {
	inventory, err := h.servedTensorInventory(ctx, path, file)
	if err != nil {
		return nil, "", nil, err
	}
	pass, err := h.tensorMeasurement(ctx, path, inventory, file, policy)
	if err != nil {
		return nil, "", nil, err
	}
	document, state, err := pass.document(ctx, wait)
	if err != nil {
		return nil, "", nil, err
	}
	model := inventory.Owner.String()
	profiles := make([]analyzeTensor, len(document.Measurements))
	for i, measurement := range document.Measurements {
		fact, _ := inventory.Tensor(measurement.Name)
		profiles[i] = analyzeTensor{
			Model:             model,
			Storage:           fact.Storage,
			Shape:             fact.Shape,
			TensorMeasurement: measurement,
		}
	}
	return profiles, state, pass, nil
}

// tensorPass is one inventory's measurement: the sampled profiles answer at
// once, and the full pass (minutes on a served model) runs once in the
// background; done closes when full or failure is set. A finished
// measurement answers whether or not its commit to the store has succeeded;
// published says it has, and publishing orders the attempts.
type tensorPass struct {
	sampled    modelartifact.TensorMeasurementDocument
	full       modelartifact.TensorMeasurementDocument
	failure    error
	done       chan struct{}
	publishing sync.Mutex
	published  bool
}

func (pass *tensorPass) state() string {
	select {
	case <-pass.done:
		if pass.failure != nil {
			return spectraFailed
		}
		return spectraComplete
	default:
		return spectraPending
	}
}

// document answers the full measurement once it exists, else the sampled one,
// with the state read once so the two always agree; wait holds the caller
// until the full pass ends.
func (pass *tensorPass) document(ctx context.Context, wait bool) (modelartifact.TensorMeasurementDocument, string, error) {
	if wait {
		select {
		case <-pass.done:
		case <-ctx.Done():
			return modelartifact.TensorMeasurementDocument{}, "", ctx.Err()
		}
	}
	state := pass.state()
	if state == spectraComplete {
		return pass.full, state, nil
	}
	return pass.sampled, state, nil
}

// tensorMeasurement answers an inventory's pass under policy: the handler's,
// then a committed full document, else a sampling pass at once while one full
// pass runs in the background and commits its document to the writable
// repository.
func (h *Handler) tensorMeasurement(ctx context.Context, path string, inventory modelartifact.TensorInventoryDocument, file *gguf.File, policy modelartifact.MeasurementPolicy) (*tensorPass, error) {
	if held, ok := h.tensorPasses.Load(inventory.ID); ok {
		pass := held.(*tensorPass)
		// A measurement whose commit failed is committed again by the next request.
		if pass.state() == spectraComplete {
			h.publishTensorPass(pass, inventory)
		}
		return pass, nil
	}
	pass := &tensorPass{done: make(chan struct{})}
	found := false
	// A server with no store to browse, or one closed, measures what no store holds.
	switch store, err := h.browseStore(ctx); {
	case errors.Is(err, errBrowseRepositoryUnavailable), errors.Is(err, overgodb.ErrClosed):
	case err != nil:
		return nil, err
	default:
		if pass.full, found, err = findTensorMeasurement(ctx, store, inventory.ID, policy); err != nil {
			return nil, err
		}
	}
	if found {
		pass.published = true
		close(pass.done)
	} else {
		// The sampling pass names no spectral extent, so it computes no spectra.
		sampling := modelartifact.MeasurementPolicy{MaxSamplesPerTensor: policy.MaxSamplesPerTensor, MaxReadBytes: policy.MaxReadBytes}
		sampled, err := h.measureGGUF(inventory, file, sampling)
		if err != nil {
			return nil, err
		}
		pass.sampled = sampled
	}
	held, loaded := h.tensorPasses.LoadOrStore(inventory.ID, pass)
	if !loaded && !found {
		go h.completeTensorPass(pass, path, inventory, policy)
	}
	return held.(*tensorPass), nil
}

// completeTensorPass runs the full measuring pass on its own handle of the
// model file, answers it, then commits it when the server can write.
func (h *Handler) completeTensorPass(pass *tensorPass, path string, inventory modelartifact.TensorInventoryDocument, policy modelartifact.MeasurementPolicy) {
	measure := func() {
		defer close(pass.done)
		file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
		if err != nil {
			pass.failure = err
			return
		}
		defer file.Close()
		pass.full, pass.failure = h.measureGGUF(inventory, file, policy)
	}
	measure()
	// A pass that failed answers its failure to every request that waits on it, and commits nothing.
	if pass.failure != nil {
		return
	}
	h.publishTensorPass(pass, inventory)
}

// publishTensorPass commits a finished measurement once. A failed commit
// leaves the measurement answering and is tried again on the next request;
// once the handler closes nothing is committed.
func (h *Handler) publishTensorPass(pass *tensorPass, inventory modelartifact.TensorInventoryDocument) {
	if h.repository == nil || h.background == nil {
		return
	}
	pass.publishing.Lock()
	defer pass.publishing.Unlock()
	h.tensorPublishes.RLock()
	defer h.tensorPublishes.RUnlock()
	if pass.published || h.background.Err() != nil {
		return
	}
	pass.published = publishTensorMeasurement(h.background, h.repository, inventory, pass.full) == nil
}

// visitTensorMeasurements visits every committed tensor measurement in order.
func visitTensorMeasurements(ctx context.Context, store *overgodb.Store, order overgodb.DocumentOrder, visit func(modelartifact.TensorMeasurementDocument) error) error {
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindTensorInventory, MediaType: modelartifact.TensorMeasurementMediaType,
			Schema: modelartifact.TensorMeasurementSchema,
		}}, Order: order,
	}, modelartifact.ParseTensorMeasurementDocument, func(_ overgodb.DocumentView, document modelartifact.TensorMeasurementDocument) error {
		return visit(document)
	})
	return err
}

// errHandlerClosed ends the handler's background lifetime.
var errHandlerClosed = errors.New("server: handler closed")

// errMeasurementFound ends a measurement visit at its match.
var errMeasurementFound = errors.New("server: tensor measurement found")

// findTensorMeasurement answers the newest committed measurement of the
// inventory under the policy, reading measurements newest first and stopping
// at the match: each one it reads is a whole document to decode.
func findTensorMeasurement(ctx context.Context, store *overgodb.Store, inventory artifact.ID, policy modelartifact.MeasurementPolicy) (modelartifact.TensorMeasurementDocument, bool, error) {
	var match modelartifact.TensorMeasurementDocument
	err := visitTensorMeasurements(ctx, store, overgodb.DocumentNewestFirst, func(stored modelartifact.TensorMeasurementDocument) error {
		if stored.Inventory != inventory || stored.Policy != policy {
			return nil
		}
		match = stored
		return errMeasurementFound
	})
	if errors.Is(err, errMeasurementFound) {
		return match, true, nil
	}
	return modelartifact.TensorMeasurementDocument{}, false, err
}

// publishTensorMeasurement commits the measurement with the inventory it names.
func publishTensorMeasurement(ctx context.Context, store *overgodb.Store, inventory modelartifact.TensorInventoryDocument, document modelartifact.TensorMeasurementDocument) error {
	batch, err := document.Batch("tensor-measurement/" + document.ID.String())
	if err != nil {
		return err
	}
	inventoryContent, err := inventory.Content()
	if err != nil {
		return err
	}
	batch.Artifacts = append(batch.Artifacts, inventoryContent.Descriptor)
	batch.Contents = append(batch.Contents, inventoryContent)
	// The inventory names its model; the link is recorded when the store
	// knows the model, as a registered one it serves always is.
	if _, known, err := store.Artifact(ctx, inventory.Owner); err != nil {
		return err
	} else if known {
		batch.Lineage = append(batch.Lineage, inventory.Lineage()...)
	}
	_, err = artifact.Publish(ctx, store, batch)
	return err
}
