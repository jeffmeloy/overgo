package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
)

type nativeImageData struct {
	URL string `json:"url"`
}

type nativeImageResponse struct {
	Created int64             `json:"created"`
	Data    []nativeImageData `json:"data"`
}

func (h *Handler) nativeImageGeneration(response http.ResponseWriter, request *http.Request) {
	h.nativeVisualGeneration(response, request, recipe.TaskImageGen)
}

func (h *Handler) nativeVideoGeneration(response http.ResponseWriter, request *http.Request) {
	h.nativeVisualGeneration(response, request, recipe.TaskVideoGen)
}

// Both routes submit one operation and return URLs for its committed outputs.
func (h *Handler) nativeVisualGeneration(response http.ResponseWriter, request *http.Request, task recipe.Task) {
	started := time.Now()
	capability, fields, ok := h.nativeWorkflowRequest(response, request, task)
	if !ok {
		return
	}
	format, err := takeNativeString(fields, "response_format")
	if err != nil || format != "" && format != "url" {
		writeInvalidRequestMessage(response, "response_format must be url")
		return
	}
	accept := videoOutput
	if task == recipe.TaskImageGen {
		accept = func(kind string) bool { return strings.HasPrefix(kind, "image/") }
		err = h.nativeImageFields(request.Context(), capability.Controls, fields)
	} else {
		err = nativeVideoFields(capability.Controls, fields)
	}
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	input, err := marshalWorkflowInput(capability.Controls, fields)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	status, ok := h.runNativeWorkflow(response, request, capability, input)
	if !ok {
		return
	}
	store, ok := h.requireBrowseStore(response, request)
	if !ok {
		return
	}
	data := make([]nativeImageData, len(status.Outputs))
	for index, id := range status.Outputs {
		descriptor, found, err := store.Artifact(request.Context(), id)
		if err != nil || !found || !accept(descriptor.MediaType) {
			writeError(response, http.StatusInternalServerError, "invalid_output", "generation returned an unexpected media type")
			return
		}
		data[index].URL = "/artifacts/content?id=" + url.QueryEscape(id.String())
	}
	writeJSON(response, http.StatusOK, nativeImageResponse{Created: started.Unix(), Data: data})
}

// nativeImageFields translates the alternate spellings used by BookStudio
// before the ordinary workflow checks required fields and their types.
func (h *Handler) nativeImageFields(ctx context.Context, controls []workflowControl, fields map[string]json.RawMessage) error {
	if _, ok := fields["size"]; ok {
		size, err := takeNativeString(fields, "size")
		width, height, found := strings.Cut(size, "x")
		if err != nil || !found {
			return errors.Join(err, errors.New("size must be WIDTHxHEIGHT"))
		}
		for name, dim := range map[string]string{"width": width, "height": height} {
			n, err := strconv.Atoi(dim)
			if err != nil || n <= 0 || strconv.Itoa(n) != dim {
				return errors.Join(err, errors.New("size requires positive integer dimensions"))
			}
			if raw, ok := fields[name]; ok && string(raw) != dim {
				return fmt.Errorf("size conflicts with %s", name)
			}
			fields[name] = json.RawMessage(dim)
		}
	}
	if raw := fields["guidance"]; strictjson.Kind(raw) == strictjson.KindNumber {
		for _, c := range controls {
			if c.Role == "guidance" && c.Type == workflowControlNumber && c.Name != "guidance" {
				if _, ok := fields[c.Name]; ok {
					return fmt.Errorf("guidance conflicts with %s", c.Name)
				}
				fields[c.Name] = raw
				delete(fields, "guidance")
				break
			}
		}
	}
	raw, ok := fields["reference_images"]
	if !ok {
		return nil
	}
	delete(fields, "reference_images")
	var refs []struct {
		Role   string `json:"role"`
		Label  string `json:"label"`
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	}
	if err := strictjson.DecodeBytes(raw, &refs); err != nil {
		return err
	}
	for i, ref := range refs {
		slot := fmt.Sprintf("reference_%d", i+1)
		if ref.Role != "identity_ref" || !slices.ContainsFunc(controls, func(c workflowControl) bool {
			return c.Name == slot && c.Type == workflowControlArtifact && c.Media == "image"
		}) {
			return fmt.Errorf("unsupported image reference at position %d", i+1)
		}
		if _, ok := fields[slot]; ok {
			return fmt.Errorf("reference_images conflicts with %s", slot)
		}
		// Paths are local to the client. Bind only image bytes already in the store.
		id, err := artifact.ParseID("file:sha256:" + ref.SHA256)
		if err != nil || h.repository == nil {
			return errors.Join(err, fmt.Errorf("%s requires an uploaded image digest", slot))
		}
		desc, found, err := h.repository.Artifact(ctx, id)
		if err != nil {
			return err
		}
		if !found || !strings.HasPrefix(desc.MediaType, "image/") {
			return fmt.Errorf("%s image is unavailable", slot)
		}
		fields[slot], err = json.Marshal(id)
		if err != nil {
			return err
		}
	}
	return nil
}

// nativeVideoFields binds BookStudio's shot settings to the selected
// workflow. More specialized operations must have their own controls.
func nativeVideoFields(controls []workflowControl, fields map[string]json.RawMessage) error {
	if _, ok := fields["engine"]; !ok {
		return nil
	}
	engine, err := takeNativeString(fields, "engine")
	if err != nil {
		return err
	}
	mode, err := takeNativeString(fields, "mode")
	if err != nil {
		return err
	}
	var frames, format workflowControl
	var turbo, wan bool
	for _, c := range controls {
		switch c.Name {
		case "frames":
			frames = c
		case "turbo_adapter":
			turbo = len(c.Choices) == 1
		case "guide_scale":
			wan = c.Role == "guidance"
		}
		if c.Role == "format" {
			format = c
		}
	}
	switch engine {
	case "minimax-h3-fl2va":
		if !turbo {
			return errors.New("selected recipe has no FL2VA adapter")
		}
	case "overgo-wan":
		if !wan || turbo {
			return errors.New("selected recipe is not Wan")
		}
		// The Wan generator always produces a video-only clip.
		if raw := fields["silent_shot"]; strictjson.Kind(raw) == strictjson.KindBool {
			delete(fields, "silent_shot")
		}
	default:
		return errors.New("unsupported video engine")
	}
	if mode != "i2v" && mode != "t2v" {
		return fmt.Errorf("unsupported shot mode %q", mode)
	}
	if (mode == "i2v") != strictjson.HasValue(fields["start_image"]) || mode == "t2v" && strictjson.HasValue(fields["end_image"]) {
		return errors.New("shot mode and endpoint pictures disagree")
	}
	if raw, ok := fields["fps"]; ok {
		if frames.Bounds == nil || frames.Bounds.Rate <= 0 || string(raw) != strconv.Itoa(frames.Bounds.Rate) {
			return errors.New("shot fps differs from the selected recipe")
		}
		delete(fields, "fps")
	}
	if raw, ok := fields["format"]; ok && format.Name != "" && format.Name != "format" {
		if _, dup := fields[format.Name]; dup {
			return fmt.Errorf("format conflicts with %s", format.Name)
		}
		fields[format.Name] = raw
		delete(fields, "format")
	}
	return nil
}

// videoOutput accepts what the video executors publish: GIF-encoded video
// (mediacapability.OutputContent) beside any container video type.
func videoOutput(mediaType string) bool {
	return mediaType == media.GIFMediaType || strings.HasPrefix(mediaType, "video/")
}

func (h *Handler) nativeAudioSpeech(response http.ResponseWriter, request *http.Request) {
	capability, fields, ok := h.nativeWorkflowRequest(response, request, recipe.TaskSpeech)
	if !ok {
		return
	}
	input, err := marshalWorkflowInput(capability.Controls, fields)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	if request.Header.Get("Accept") == "text/event-stream" {
		h.speechOutputStream(response, request, capability, workflowRequest{Task: capability.Task, Recipe: capability.Recipe, Input: input})
		return
	}
	status, ok := h.runNativeWorkflow(response, request, capability, input)
	if !ok {
		return
	}
	if len(status.Outputs) != 1 {
		writeError(response, http.StatusInternalServerError, "invalid_output", "speech generation requires one audio artifact")
		return
	}
	store, ok := h.requireBrowseStore(response, request)
	if !ok {
		return
	}
	descriptor, reader, found, err := store.OpenContent(request.Context(), status.Outputs[0])
	if closer, ok := reader.(io.Closer); ok {
		defer closer.Close()
	}
	if err != nil || !found || !strings.HasPrefix(descriptor.MediaType, "audio/") {
		writeError(response, http.StatusInternalServerError, "invalid_output", "speech output is not an audio artifact")
		return
	}
	response.Header().Set("X-Overgo-Artifact", status.Outputs[0].String()) // the audio artifact, for provenance
	response.Header().Set("Content-Type", descriptor.MediaType)
	response.WriteHeader(http.StatusOK)
	_, _ = io.Copy(response, reader)
}

func (h *Handler) nativeWorkflowRequest(
	response http.ResponseWriter,
	request *http.Request,
	task recipe.Task,
) (WorkflowCapability, map[string]json.RawMessage, bool) {
	if h.config.Workflows == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "generation workspace is unavailable")
		return WorkflowCapability{}, nil, false
	}
	fields := make(map[string]json.RawMessage)
	if !h.decodeBoundedJSON(response, request, &fields) {
		return WorkflowCapability{}, nil, false
	}
	model, err := takeNativeString(fields, "model")
	if err != nil {
		writeInvalidRequest(response, err)
		return WorkflowCapability{}, nil, false
	}
	capabilities, err := h.config.Workflows.WorkflowCapabilities(request.Context(), workflowGeneration)
	if err != nil {
		writeGenerationError(response, err)
		return WorkflowCapability{}, nil, false
	}
	capability, err := h.selectNativeWorkflowCapability(capabilities, task, model)
	if err != nil {
		writeInvalidRequest(response, err)
		return WorkflowCapability{}, nil, false
	}
	return capability, fields, true
}

func marshalWorkflowInput[T any](controls []workflowControl, fields map[string]T) (json.RawMessage, error) {
	input, err := json.Marshal(fields)
	if err == nil {
		err = validateWorkflowInput(controls, input)
	}
	return input, err
}

func (h *Handler) selectNativeWorkflowCapability(
	capabilities []WorkflowCapability,
	task recipe.Task,
	model string,
) (WorkflowCapability, error) {
	if err := validateWorkflowCapabilities(capabilities); err != nil {
		return WorkflowCapability{}, err
	}
	if model == h.config.ModelID && h.modelArtifact.Valid() {
		model = h.modelArtifact.String()
	}
	for _, capability := range capabilities {
		if capability.Task == task && capability.Refusal == "" && (model == "" || model == capability.Recipe.String() || model == capability.model.String()) {
			return capability, nil
		}
	}
	return WorkflowCapability{}, errors.New("workflow workspace: active native media recipe is absent")
}

func (h *Handler) runNativeWorkflow(
	response http.ResponseWriter,
	request *http.Request,
	capability WorkflowCapability,
	input json.RawMessage,
) (operation.Status, bool) {
	status, err := h.waitNativeWorkflow(request.Context(), capability, input)
	if err != nil {
		writeGenerationError(response, err)
		return operation.Status{}, false
	}
	if status.State != operation.StateCompleted || len(status.Outputs) == 0 {
		writeError(response, http.StatusInternalServerError, "generation_failed", status.Failure)
		return operation.Status{}, false
	}
	return status, true
}

func (h *Handler) waitNativeWorkflow(ctx context.Context, capability WorkflowCapability, input json.RawMessage) (operation.Status, error) {
	id, err := h.submitWorkflow(ctx, workflowGeneration, capability, input, nil)
	if err != nil {
		return operation.Status{}, err
	}
	return h.operations.Wait(ctx, id)
}

func takeNativeString(fields map[string]json.RawMessage, name string) (string, error) {
	raw, ok := fields[name]
	if !ok {
		return "", nil
	}
	delete(fields, name)
	var value string
	if err := strictjson.DecodeBytes(raw, &value); err != nil {
		return "", err
	}
	return value, nil
}
