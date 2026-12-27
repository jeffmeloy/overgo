package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/controlvector"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
)

// A client can select only a stored record bound to this serving recipe.
// Local GGUF paths belong to the operator, never to the HTTP request.
type controlSelection struct {
	ID       string  `json:"id"`
	Mode     string  `json:"mode"`
	Strength float32 `json:"strength"`
}

type controlExamples struct {
	Name     string                   `json:"name"`
	First    int                      `json:"first"`
	Last     int                      `json:"last"`
	Examples []controlvector.Contrast `json:"examples"`
	Preserve []controlvector.Contrast `json:"preserve,omitempty"`
}

type extractedControl struct {
	Name       string            `json:"name"`
	Model      artifact.ID       `json:"model"`
	Recipe     artifact.ID       `json:"recipe"`
	Source     string            `json:"source_sha256"`
	First      int               `json:"first"`
	Last       int               `json:"last"`
	Directions map[int][]float32 `json:"directions"`
}

var controlDocument = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: "application/json", Schema: "overgo.control-vector.v1"}

func acceptsControl(generator modelapi.Generator) bool {
	api, ok := generator.(interface{ SupportsControlVectors() bool })
	return ok && api.SupportsControlVectors()
}

// Read names only on demand. The workspace manifest must not load direction
// tensors, and generation still checks the full record against its live lease.
func (h *Handler) listControls(w http.ResponseWriter, req *http.Request, model, program artifact.ID) {
	cursor, err := parsePageCursor(req.URL.Query().Get("cursor"))
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	ctx := req.Context()
	read, err := h.repository.ReadAtCursor(ctx, cursor)
	if err != nil {
		writeReadError(w, err)
		return
	}
	type entry struct {
		ID    artifact.ID `json:"id"`
		Name  string      `json:"name"`
		First int         `json:"first"`
		Last  int         `json:"last"`
	}
	items := []entry{}
	page, err := read.VisitDocuments(ctx, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{controlDocument}, Order: overgodb.DocumentNewestFirst,
		MaxResults: h.config.MaxStoredResponses, Cursor: cursor,
	}, func(d overgodb.DocumentView) error {
		var metadata struct {
			entry
			Model, Recipe artifact.ID
		}
		if err := json.Unmarshal(d.Content.Data, &metadata); err != nil {
			return err
		}
		if metadata.Model == model && metadata.Recipe == program {
			metadata.ID = d.Content.Descriptor.ID
			items = append(items, metadata.entry)
		}
		return nil
	})
	if err != nil {
		writeReadError(w, err)
		return
	}
	next, err := encodeNextCursor(page.Next)
	if err != nil {
		writeReadError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"maps": items, "next": next})
}

func (h *Handler) extractControl(w http.ResponseWriter, req *http.Request) {
	model, program, ok := h.servingIdentity(recipe.TaskInference)
	if !ok || !h.host.controlVectors {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "control vectors need a compatible stored inference model")
		return
	}
	if req.Method == http.MethodGet {
		h.listControls(w, req, model, program)
		return
	}
	if !h.host.hiddenStates || h.host.tokenization == nil || h.config.Analysis.StatePositions < 1 {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "control extraction needs stored inference and state capture")
		return
	}
	var body controlExamples
	if !h.decodeBoundedJSON(w, req, &body) {
		return
	}
	if strings.TrimSpace(body.Name) == "" || body.Name != strings.TrimSpace(body.Name) {
		writeInvalidRequestMessage(w, "provide a name with no surrounding spaces")
		return
	}
	ctx := req.Context()
	lease, ok := h.acquireRequestSession(ctx, w, -1)
	if !ok {
		return
	}
	defer h.releaseSession(lease)
	capture, ok := lease.Model().model.(modelapi.HiddenStateCapture)
	if !ok || !acceptsControl(lease.Model().Generator) {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "this serving session cannot bind a control vector")
		return
	}
	props := h.host.properties()
	width := int(props.EmbeddingLength)
	limit := h.config.Analysis
	// Reject an oversized capture before allocating the stacked hidden rows.
	if n, valid := checked.ProductInt(width, body.Last-body.First+1, 4, 1+len(body.Preserve)); !valid || n <= 0 || uint64(n) > limit.TensorReadBytes {
		writeInvalidRequestMessage(w, "requested directions exceed the analysis byte budget")
		return
	}
	read := func(ctx context.Context, text string, taps []int32) ([]float32, error) {
		tokens, err := h.host.tokenization.tokenizeText(text, true, true)
		if err != nil {
			return nil, err
		}
		n, valid := checked.ProductInt(width, len(taps), len(tokens), 4)
		if len(tokens) == 0 || len(tokens) > limit.StatePositions || !valid || uint64(n) > limit.TensorReadBytes {
			return nil, errors.New("contrast prompt exceeds the analysis budget or is empty")
		}
		values, err := capture.ExtractLayerInputs(ctx, tokens, taps)
		if err != nil {
			return nil, err
		}
		cols, rows, valid := values.MatrixExtents()
		if !valid || cols != width*len(taps) || rows != len(tokens) {
			return nil, errors.New("unexpected shape for layer capture")
		}
		return values.LastRowView().Data, nil
	}
	m, err := controlvector.Extract(ctx, props.Architecture, int(props.BlockCount), width, body.First, body.Last, body.Examples, body.Preserve, read)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	// Store only the canonical source digest. Do not publish the private prompts.
	source, err := json.Marshal(body)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	record := extractedControl{Name: body.Name, Model: model, Recipe: program, Source: artifact.SHA256Hex(source), First: body.First, Last: body.Last, Directions: m.Directions}
	data, err := json.Marshal(record)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	content, err := controlDocument.OwnedContentBytes(data)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	id := content.Descriptor.ID
	if _, err := artifact.Publish(ctx, h.repository, artifact.Batch{Key: "control-vector/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, model, program)}); err != nil {
		writeError(w, http.StatusInternalServerError, "overgodb_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id.String(), "name": record.Name, "first": record.First, "last": record.Last})
}

func (h *Handler) resolveControl(ctx context.Context, lease *requestSession, choice *controlSelection, speculative bool) (*controlvector.Program, error) {
	if choice == nil {
		return nil, nil
	}
	model, program, ok := h.servingIdentity(recipe.TaskInference)
	if !ok || speculative || !acceptsControl(lease.Model().Generator) {
		return nil, errors.New("this generation session cannot apply a control vector")
	}
	id, err := artifact.ParseID(choice.ID)
	if err != nil {
		return nil, fmt.Errorf("control vector: %w", err)
	}
	if id.Kind() != controlDocument.Kind {
		return nil, errors.New("expected a control vector output")
	}
	content, found, err := artifact.ReadContent(ctx, h.repository, id)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, errors.New("unknown control vector")
	}
	if err := controlDocument.ValidateContent(content, id); err != nil {
		return nil, err
	}
	var record extractedControl
	if err := strictjson.DecodeBytes(content.Data, &record); err != nil {
		return nil, err
	}
	if record.Model != model || record.Recipe != program {
		return nil, errors.New("control vector belongs to another serving recipe")
	}
	props := h.host.properties()
	if record.Name == "" || strings.TrimSpace(record.Name) != record.Name || !artifact.ValidHexDigest(record.Source) ||
		record.First < 1 || record.Last >= int(props.BlockCount) || len(record.Directions) != record.Last-record.First+1 {
		return nil, errors.New("invalid stored control vector metadata")
	}
	m := controlvector.Map{Model: props.Architecture, Layers: int(props.BlockCount), Width: int(props.EmbeddingLength), Mode: choice.Mode, Directions: record.Directions}
	cfg := controlvector.Config{Maps: []controlvector.Map{m}, Mode: choice.Mode, Strength: choice.Strength, First: record.First, Last: record.Last}
	return controlvector.Compile(cfg, m.Model, m.Layers, m.Width)
}
