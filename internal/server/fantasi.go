package server

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"image/png"
	"math/rand/v2"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
)

// fantasiRoute requires a configured credential even on a loopback listener behind an HTTPS gateway.
func fantasiRoute(serve routeHandler) routeHandler {
	return func(h *Handler, w http.ResponseWriter, r *http.Request) {
		if h.config.APIKey == "" {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeError(w, http.StatusUnauthorized, "invalid_api_key", "the local AI gateway needs a configured bearer token")
			return
		}
		serve(h, w, r)
	}
}

type fantasiModel struct {
	Recipe     string `json:"recipe"`
	Name       string `json:"name"`
	Kind       string `json:"kind"`
	Unit       string `json:"unit"`
	Edit       bool   `json:"edit"`
	steps      int
	capability WorkflowCapability
}

// fantasiImages lists only active recipes accepting the controls Fantasi always sends.
// Omarchy accepts lowercase letters, digits, dots and hyphens in a recipe path.
func (h *Handler) fantasiImages(w http.ResponseWriter, r *http.Request) ([]fantasiModel, bool) {
	models := []fantasiModel{}
	if h.config.Workflows == nil || h.repository == nil {
		return models, true
	}
	caps, err := h.config.Workflows.WorkflowCapabilities(r.Context(), workflowGeneration)
	if err == nil {
		err = validateWorkflowCapabilities(caps)
	}
	if err != nil {
		writeGenerationError(w, err)
		return nil, false
	}
nextModel:
	for _, c := range caps {
		if c.Task != recipe.TaskImageGen || c.Verification != modelrecipe.StateVerified || c.Refusal != "" {
			continue
		}
		digest := c.Recipe.DigestHex()
		model := fantasiModel{Recipe: digest, Name: cmp.Or(c.Name, digest), Kind: "image", Unit: "active", capability: c}
		controls := map[string]workflowControlType{}
		for _, control := range c.Controls {
			switch control.Name {
			case "prompt", "width", "height", "seed":
				controls[control.Name] = control.Type
			case "steps":
				if control.Type == workflowControlInteger {
					if control.Bounds != nil {
						model.steps = control.Bounds.Default
					} else {
						model.steps, _ = control.Default.(int)
					}
				}
			default:
				if control.Required {
					continue nextModel
				}
				if control.Name == "reference_1" {
					model.Edit = control.Type == workflowControlArtifact && control.Media == "image"
				}
			}
		}
		if model.steps > 0 && controls["prompt"] == workflowControlText && controls["seed"] == workflowControlInteger &&
			controls["width"] == workflowControlInteger && controls["height"] == workflowControlInteger {
			models = append(models, model)
		}
	}
	return models, true
}

func (h *Handler) fantasiModels(w http.ResponseWriter, r *http.Request) {
	if models, ok := h.fantasiImages(w, r); ok {
		writeJSON(w, http.StatusOK, map[string]any{"schema": 1, "models": models})
	}
}

func (h *Handler) fantasiModel(w http.ResponseWriter, r *http.Request) (fantasiModel, bool) {
	models, ok := h.fantasiImages(w, r)
	if ok {
		scope := r.PathValue("recipe")
		for _, model := range models {
			if scope == model.Recipe || scope == "" && len(models) == 1 {
				return model, true
			}
		}
		writeError(w, http.StatusNotFound, "model_not_found", "select an active image recipe from /local-ai/models.json")
	}
	return fantasiModel{}, false
}

func (h *Handler) fantasiStatus(w http.ResponseWriter, r *http.Request) {
	if _, ok := h.fantasiModel(w, r); ok {
		writeJSON(w, http.StatusOK, map[string]string{"state": "ready"})
	}
}

func (h *Handler) fantasiCapabilities(w http.ResponseWriter, r *http.Request) {
	model, ok := h.fantasiModel(w, r)
	if !ok {
		return
	}
	// Fantasi copies img_gen defaults back into each request, and automatically attaches every listed LoRA.
	writeJSON(w, http.StatusOK, map[string]any{
		"defaults_by_mode":    map[string]any{"img_gen": map[string]any{"sample_params": map[string]int{"sample_steps": model.steps}}},
		"loras":               []string{},
		"preview_modes":       []string{"none"},
		"generation_features": map[string]bool{"preview": false},
	})
}

func (h *Handler) fantasiVideo(w http.ResponseWriter, r *http.Request) {
	writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "Fantasi video generation is unavailable")
}

type fantasiImageRequest struct {
	Prompt string `json:"prompt"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Seed   int64  `json:"seed"`
	Sample struct {
		Steps int `json:"sample_steps"`
	} `json:"sample_params"`
	Batch      int      `json:"batch_count"`
	Format     string   `json:"output_format"`
	Embed      bool     `json:"embed_image_metadata"`
	Preview    string   `json:"preview"`
	Interval   int      `json:"preview_interval"`
	References []string `json:"ref_images"`
	Init       string   `json:"init_image"`
	Strength   *float64 `json:"strength"`
}

func (body fantasiImageRequest) input(model fantasiModel) (json.RawMessage, []artifact.Content, error) {
	if strings.TrimSpace(body.Prompt) == "" || len(body.Prompt) > maxRequestBytes || strings.ContainsRune(body.Prompt, 0) ||
		body.Width <= 0 || body.Height <= 0 || body.Width > maxImageDimension || body.Height > maxImageDimension || int64(body.Width)*int64(body.Height) > maxImagePixels ||
		body.Seed < 0 || body.Sample.Steps < 1 {
		return nil, nil, errors.New("invalid image prompt, dimensions, seed or sample_steps")
	}
	// d68ae03 asks for proj even on a server offering no preview mode. Return progress alone.
	if body.Format != "png" || body.Batch != 1 || body.Preview != "" && body.Preview != "none" && body.Preview != "proj" || body.Interval < 0 || body.Interval > 1 {
		return nil, nil, errors.New("request a single PNG. Only progress is available during generation")
	}
	if strings.Contains(strings.ToLower(body.Prompt), "<lora:") {
		return nil, nil, errors.New("LoRA prompt tags are unsupported")
	}
	fields := map[string]any{"prompt": body.Prompt, "width": body.Width, "height": body.Height, "seed": body.Seed, "steps": body.Sample.Steps}
	pictures := body.References
	// Fantasi's Generator::maxBases allows four ordered references. An init image instead starts a denoising schedule.
	if len(pictures) > 4 || len(pictures) > 0 && body.Init != "" || (body.Init != "") != (body.Strength != nil) {
		return nil, nil, errors.New("send up to four ref_images or one init_image with strength")
	}
	if body.Init != "" {
		if *body.Strength <= 0 || *body.Strength > 1 {
			return nil, nil, errors.New("strength must be greater than zero and at most one")
		}
		pictures = []string{body.Init}
		fields["denoise"] = *body.Strength
	}
	var images [][]byte
	var contents []artifact.Content
	for i, picture := range pictures {
		data, err := decodeNativeImageData(picture)
		if err != nil || strings.HasPrefix(picture, "data:") || http.DetectContentType(data) != media.PNGMediaType {
			return nil, nil, errors.Join(err, errors.New("expected a base64 PNG"))
		}
		images = append(images, data)
		content, err := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: media.PNGMediaType, Schema: attachmentSchema}.OwnedContentBytes(data)
		if err != nil {
			return nil, nil, err
		}
		contents = append(contents, content)
		name := fmt.Sprintf("reference_%d", i+1)
		if body.Init != "" {
			name = "image"
		}
		fields[name] = content.Descriptor.ID
	}
	input, err := marshalWorkflowInput(model.capability.Controls, fields)
	if err == nil && len(images) > 0 {
		if _, err := decodeMultimodalImages(images); err != nil {
			return nil, nil, err
		}
	}
	return input, contents, err
}

// fantasiMetadata holds only wire settings for operations submitted here. The operation manager owns their lifetime,
// status, progress, cancellation and outputs. Never retain source pictures or result bytes between polls.
type fantasiMetadata struct {
	mu   sync.Mutex
	jobs map[artifact.ID]fantasiSettings
}

type fantasiSettings struct {
	scope      string
	parameters string
	steps      int
	created    int64
}

func (h *Handler) fantasiImage(w http.ResponseWriter, r *http.Request) {
	model, ok := h.fantasiModel(w, r)
	if !ok {
		return
	}
	body := fantasiImageRequest{Seed: -1, Batch: 1, Format: "png"}
	body.Sample.Steps = model.steps
	if !h.decodeMultimodalJSON(w, r, &body) {
		return
	}
	if body.Seed == -1 {
		body.Seed = int64(rand.Int32())
	}
	input, contents, err := body.input(model)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	var sources []artifact.ID
	for _, content := range contents {
		// Several slots may hold the same picture. A run cites each source only once.
		if slices.Contains(sources, content.Descriptor.ID) {
			continue
		}
		if err := h.publishAttachment(r.Context(), content); err != nil {
			writeGenerationError(w, err)
			return
		}
		sources = append(sources, content.Descriptor.ID)
	}
	id, err := h.submitWorkflow(context.WithoutCancel(r.Context()), workflowGeneration, model.capability, input, sources)
	if err != nil {
		writeGenerationError(w, err)
		return
	}
	settings := fantasiSettings{scope: r.PathValue("recipe"), steps: body.Sample.Steps, created: time.Now().UnixMilli()}
	if body.Embed {
		settings.parameters = fmt.Sprintf("%s\nSteps: %d, Seed: %d, Size: %dx%d", body.Prompt, body.Sample.Steps, body.Seed, body.Width, body.Height)
	}
	h.fantasi.mu.Lock()
	if h.fantasi.jobs == nil {
		h.fantasi.jobs = make(map[artifact.ID]fantasiSettings)
	}
	if len(h.fantasi.jobs) >= h.config.MaxStoredResponses {
		for key := range h.fantasi.jobs {
			if _, live := h.operations.Status(key); !live {
				delete(h.fantasi.jobs, key)
			}
		}
	}
	h.fantasi.jobs[id] = settings
	h.fantasi.mu.Unlock()
	poll := strings.TrimSuffix(r.URL.Path, "img_gen") + "jobs/" + id.String()
	writeJSON(w, http.StatusAccepted, map[string]any{"id": id, "kind": "img_gen", "created": settings.created, "status": "queued", "poll_url": poll})
}

func fantasiJob(cancel bool) routeHandler {
	return func(h *Handler, w http.ResponseWriter, r *http.Request) {
		id, err := artifact.ParseID(r.PathValue("id"))
		h.fantasi.mu.Lock()
		settings, found := h.fantasi.jobs[id]
		h.fantasi.mu.Unlock()
		status, live := h.operations.Status(id)
		if err != nil || !found || !live || settings.scope != r.PathValue("recipe") {
			writeError(w, http.StatusNotFound, "job_not_found", "unknown image job")
			return
		}
		progress := map[string]any{"unit": "steps", "stage": "conditioning", "completed": status.Progress.Completed, "total": settings.steps}
		if status.Progress.Total != nil {
			progress["total"] = *status.Progress.Total
			progress["stage"] = "sampling"
		}
		answer := map[string]any{"id": id, "kind": "img_gen", "created": settings.created, "status": "generating", "progress": progress}
		if cancel && h.operations.Cancel(id) {
			answer["cancel_requested"] = true
		}
		switch status.State {
		case operation.StateAdmitted:
			answer["status"], progress["stage"] = "queued", "queued"
		case operation.StatePublishing:
			progress["stage"] = "encoding"
		case operation.StateBlocked, operation.StateFailed:
			answer["status"], answer["error"] = "failed", status.Failure
		case operation.StateCancelled:
			answer["status"] = "cancelled"
		case operation.StateCompleted:
			data, err := h.fantasiPNG(r.Context(), status.Outputs, settings.parameters)
			if err != nil {
				writeError(w, http.StatusInternalServerError, "invalid_output", err.Error())
				return
			}
			answer["status"] = "completed"
			progress["completed"], progress["stage"] = progress["total"], "encoding"
			answer["result"] = map[string]any{"images": []map[string][]byte{{"b64_json": data}}}
		}
		writeJSON(w, http.StatusOK, answer)
	}
}

// fantasiPNG reads the final picture, skipping a run's prompt sidecar and any earlier unfinished picture.
func (h *Handler) fantasiPNG(ctx context.Context, outputs []artifact.ID, parameters string) ([]byte, error) {
	for _, output := range slices.Backward(outputs) {
		descriptor, found, err := h.repository.Artifact(ctx, output)
		if err != nil {
			return nil, err
		}
		if !found || descriptor.MediaType != media.PNGMediaType {
			continue
		}
		content, held, err := artifact.ReadContent(ctx, h.repository, output)
		if err != nil || !held {
			return nil, errors.Join(err, errors.New("image job has no stored PNG"))
		}
		data := content.Data
		if _, err := png.DecodeConfig(bytes.NewReader(data)); err != nil {
			return nil, err
		}
		if parameters == "" {
			return data, nil
		}
		// Fantasi history reads UTF-8 parameters before IDAT. Insert after the fixed PNG signature and IHDR,
		// keeping the stored artifact, existing metadata and compressed pixels intact.
		const header = 8 + 12 + 13
		chunk := []byte("tEXtparameters\x00" + parameters)
		out := make([]byte, 0, len(data)+len(chunk)+8)
		out = append(out, data[:header]...)
		out = binary.BigEndian.AppendUint32(out, uint32(len(chunk)-4))
		out = append(out, chunk...)
		out = binary.BigEndian.AppendUint32(out, crc32.ChecksumIEEE(chunk))
		return append(out, data[header:]...), nil
	}
	return nil, errors.New("image job returned no PNG")
}
