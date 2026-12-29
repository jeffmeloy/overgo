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
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/processmeasure"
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
	Vocals     bool   `json:"vocals,omitempty"`
	projection bool
	driven     bool
	mode       string
	steps      int
	adapter    string
	frames     workflowControlBounds
	capability WorkflowCapability
}

// fantasiRecipes lists only active recipes accepting the controls Fantasi always sends.
// The MP4 extension is available by explicit recipe only. Fantasi d68ae03's
// picker saves every video as WebM and cannot select a driving recording.
// Omarchy accepts lowercase letters, digits, dots and hyphens in a recipe path.
func (h *Handler) fantasiRecipes(w http.ResponseWriter, r *http.Request) ([]fantasiModel, bool) {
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
		video := c.Task == recipe.TaskVideoGen
		music := c.Task == recipe.TaskAudioGeneration
		if (!music && !video && c.Task != recipe.TaskImageGen) || c.Verification != modelrecipe.StateVerified || c.Refusal != "" {
			continue
		}
		digest := c.Recipe.DigestHex()
		model := fantasiModel{Recipe: digest, Name: cmp.Or(c.Name, digest), Kind: "image", Unit: "active", mode: "img_gen", capability: c}
		controls := map[string]workflowControl{}
		for _, control := range c.Controls {
			controls[control.Name] = control
			if control.Required {
				if music {
					if control.Name != "caption" && control.Name != "duration" && control.Name != "seed" {
						continue nextModel
					}
					continue
				}
				switch control.Name {
				case "prompt", "width", "height", "seed", "steps":
				case "frames", "turbo_adapter", "output_format":
					if !video {
						continue nextModel
					}
				default:
					continue nextModel
				}
			}
		}
		if music {
			if controls["caption"].Type != workflowControlText || controls["duration"].Type != workflowControlInteger ||
				controls["lyrics"].Type != workflowControlText || controls["vocal_language"].Type != workflowControlText ||
				controls["audio_codes"].Type != workflowControlText || controls["instrumental"].Type != workflowControlBoolean ||
				controls["seed"].Type != workflowControlInteger {
				continue
			}
			model.Kind, model.mode, model.Vocals = "music", "synth", true
			models = append(models, model)
			continue
		}
		steps := controls["steps"]
		model.steps, _ = steps.Default.(int)
		if steps.Bounds != nil {
			model.steps = steps.Bounds.Default
		}
		if steps.Type != workflowControlInteger || model.steps <= 0 || controls["prompt"].Type != workflowControlText ||
			controls["seed"].Type != workflowControlInteger || controls["width"].Type != workflowControlInteger || controls["height"].Type != workflowControlInteger {
			continue
		}
		imageSlot := func(c workflowControl) bool { return c.Type == workflowControlArtifact && c.Media == "image" }
		if video {
			adapter, format, frames := controls["turbo_adapter"], controls["output_format"], controls["frames"]
			audio := controls["driving_audio"]
			if format.Type != workflowControlText || frames.Type != workflowControlInteger || frames.Bounds == nil || frames.Bounds.Rate <= 0 {
				continue
			}
			model.Kind, model.mode, model.frames = "video", "vid_gen", *frames.Bounds
			switch {
			case adapter.Type == workflowControlText && len(adapter.Choices) == 1 && strings.HasSuffix(adapter.Choices[0], ".safetensors") &&
				!strings.ContainsAny(adapter.Choices[0], "/\\:\x00") && slices.Contains(format.Choices, "webm") &&
				model.frames.Step == 17 && model.frames.Default%17 == 5 && model.frames.Rate == 24 &&
				imageSlot(controls["start_image"]) && imageSlot(controls["end_image"]):
				model.adapter = adapter.Choices[0]
			case r.PathValue("recipe") == digest && imageSlot(controls["reference_1"]) && audio.Type == workflowControlArtifact && audio.Media == "audio" &&
				slices.Contains(format.Choices, "mp4") && controls["refine_width"].Bounds != nil && controls["refine_height"].Bounds != nil:
				model.driven = true
			default:
				continue
			}
		} else {
			model.Edit = imageSlot(controls["reference_1"])
			// Only the packed workflows offer references or the fixed-strength init pair without a schedule.
			model.projection = model.Edit || imageSlot(controls["image"]) && controls["denoise"].With == "image" && controls["schedule"].Name == ""
		}
		models = append(models, model)
	}
	return models, true
}

func (h *Handler) fantasiModels(w http.ResponseWriter, r *http.Request) {
	if models, ok := h.fantasiRecipes(w, r); ok {
		writeJSON(w, http.StatusOK, map[string]any{"schema": 1, "models": models})
	}
}

func (h *Handler) fantasiModel(w http.ResponseWriter, r *http.Request) (fantasiModel, bool) {
	return h.selectFantasiModel(w, r, false)
}

func (h *Handler) selectFantasiModel(w http.ResponseWriter, r *http.Request, music bool) (fantasiModel, bool) {
	models, ok := h.fantasiRecipes(w, r)
	if ok {
		models = slices.DeleteFunc(models, func(m fantasiModel) bool { return (m.Kind == "music") != music })
		scope := r.PathValue("recipe")
		for _, model := range models {
			if scope == model.Recipe || scope == "" && len(models) == 1 {
				return model, true
			}
		}
		writeError(w, http.StatusNotFound, "model_not_found", "select an active recipe from /local-ai/models.json")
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
	// Fantasi attaches every listed LoRA. Advertise only the recipe's installed adapter.
	modes := []string{"none"}
	if model.projection {
		modes = append(modes, "proj")
	}
	loras := []map[string]string{}
	if model.adapter != "" {
		loras = append(loras, map[string]string{"path": model.adapter})
	}
	features := map[string]bool{"preview": model.projection}
	defaults := map[string]any{"sample_params": map[string]int{"sample_steps": model.steps}}
	if model.driven {
		features["driving_audio"] = true
		defaults["output_format"] = "mp4"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"defaults_by_mode":    map[string]any{model.mode: defaults},
		"loras":               loras,
		"preview_modes":       modes,
		"generation_features": features,
	})
}

type fantasiRequest struct {
	Prompt string `json:"prompt"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Seed   int64  `json:"seed"`
	Format string `json:"output_format"`
	Init   string `json:"init_image"`

	fields   map[string]any
	pictures []fantasiPicture
	steps    int
	embed    bool
	project  bool
}

type fantasiPicture struct{ name, encoded string }

type fantasiImageRequest struct {
	fantasiRequest
	Sample struct {
		Steps int `json:"sample_steps"`
	} `json:"sample_params"`
	Batch      int      `json:"batch_count"`
	Embed      bool     `json:"embed_image_metadata"`
	Preview    string   `json:"preview"`
	Interval   int      `json:"preview_interval"`
	References []string `json:"ref_images"`
	Strength   *float64 `json:"strength"`
}

type fantasiVideoRequest struct {
	fantasiRequest
	FPS    int `json:"fps"`
	Tiling *struct {
		Enabled bool `json:"enabled"`
	} `json:"vae_tiling_params"`
	LoRA []struct {
		Path       string  `json:"path"`
		Multiplier float64 `json:"multiplier"`
	} `json:"lora"`
}

func (h *Handler) fantasiVideo(w http.ResponseWriter, r *http.Request) {
	model, ok := h.fantasiModel(w, r)
	if !ok {
		return
	}
	if model.mode != "vid_gen" {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "selected recipe does not generate video")
		return
	}
	if model.driven {
		h.fantasiAvatar(w, r, model)
		return
	}
	var body struct {
		fantasiVideoRequest
		End    string `json:"end_image"`
		Frames int    `json:"video_frames"`
	}
	body.Seed = -1
	if !h.decodeMultimodalJSON(w, r, &body) {
		return
	}
	if len(body.LoRA) != 1 || body.LoRA[0].Path != model.adapter || body.LoRA[0].Multiplier != 1 {
		writeInvalidRequestMessage(w, "request the listed video LoRA once at multiplier 1")
		return
	}
	// Generator::makeVideo at d68ae03 asks for up to 60 seconds. Round
	// up on the recipe's frame grid (56 mod 17 gives the first 5 frames).
	grid := model.frames
	if body.Format != "webm" || body.FPS != grid.Rate || body.Frames < 1 || body.Frames > 60*grid.Rate ||
		body.Width%32 != 0 || body.Height%32 != 0 || body.Tiling != nil && !body.Tiling.Enabled {
		writeInvalidRequestMessage(w, "request a tiled WebM at 24 fps, up to 60 seconds, with dimensions divisible by 32")
		return
	}
	first := grid.Default % grid.Step
	frames := first + (body.Frames-first+grid.Step-1)/grid.Step*grid.Step
	body.steps = model.steps
	body.fields = map[string]any{"frames": frames, "output_format": body.Format, "turbo_adapter": model.adapter}
	if body.Init != "" {
		body.pictures = append(body.pictures, fantasiPicture{"start_image", body.Init})
	}
	if body.End != "" {
		body.pictures = append(body.pictures, fantasiPicture{"end_image", body.End})
	}
	shape := media.MP4Shape{Frames: frames, FPS: body.FPS, Width: body.Width, Height: body.Height}
	h.submitFantasi(w, r, model, body.fantasiRequest, shape)
}

// Keep makeVideo's init_image PNG or reuse its stored identity. The line
// determines the duration, so this form takes neither video_frames nor an end image.
func (h *Handler) fantasiAvatar(w http.ResponseWriter, r *http.Request, model fantasiModel) {
	var body struct {
		fantasiVideoRequest
		Audio        artifact.ID `json:"driving_audio"`
		RefineWidth  int         `json:"refine_width"`
		RefineHeight int         `json:"refine_height"`
		PlatosKey    bool        `json:"platos_key"`
	}
	body.Seed = -1
	body.RefineWidth = nativeControl(model.capability.Controls, "refine_width").Bounds.Default
	body.RefineHeight = nativeControl(model.capability.Controls, "refine_height").Bounds.Default
	if !h.decodeMultimodalJSON(w, r, &body) {
		return
	}
	if body.Format != "mp4" || body.FPS != model.frames.Rate || body.RefineWidth <= 0 || body.RefineHeight <= 0 || body.Init == "" || !body.Audio.Valid() ||
		len(body.LoRA) != 0 || body.Tiling != nil && !body.Tiling.Enabled {
		writeInvalidRequestMessage(w, "request a tiled MP4 with init_image, driving_audio and no LoRA")
		return
	}
	refs := nativeReferences{h: h, ctx: r.Context()}
	stored := map[string]json.RawMessage{}
	if err := refs.store(stored, "driving_audio", body.Audio, "audio/"); err != nil {
		writeInvalidRequest(w, err)
		return
	}
	if strings.ContainsRune(body.Init, ':') {
		id, err := artifact.ParseID(body.Init)
		if err != nil {
			writeInvalidRequest(w, err)
			return
		}
		if err := refs.store(stored, "reference_1", id, "image/"); err != nil {
			writeInvalidRequest(w, err)
			return
		}
	} else {
		body.pictures = []fantasiPicture{{"reference_1", body.Init}}
	}
	body.steps = model.steps
	body.fields = map[string]any{"output_format": body.Format, "refine_width": body.RefineWidth, "refine_height": body.RefineHeight, "platos_key": body.PlatosKey}
	for name, raw := range stored {
		body.fields[name] = raw
	}
	shape := media.MP4Shape{FPS: body.FPS, Width: body.RefineWidth, Height: body.RefineHeight}
	h.submitFantasi(w, r, model, body.fantasiRequest, shape)
}

func (h *Handler) fantasiImage(w http.ResponseWriter, r *http.Request) {
	model, ok := h.fantasiModel(w, r)
	if !ok {
		return
	}
	if model.mode != "img_gen" {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "selected recipe does not generate images")
		return
	}
	body := fantasiImageRequest{Batch: 1}
	body.Seed, body.Format, body.Sample.Steps = -1, "png", model.steps
	if !h.decodeMultimodalJSON(w, r, &body) {
		return
	}
	if body.Format != "png" || body.Batch != 1 || body.Preview != "" && body.Preview != "none" && body.Preview != "proj" || body.Interval < 0 || body.Interval > 1 {
		writeInvalidRequestMessage(w, "request a single PNG with preview none or proj and interval 0 or 1")
		return
	}
	// Fantasi's Generator::maxBases allows four ordered references. An init image instead starts a denoising schedule.
	if len(body.References) > 4 || len(body.References) > 0 && body.Init != "" || (body.Init != "") != (body.Strength != nil) {
		writeInvalidRequestMessage(w, "send up to four ref_images or one init_image with strength")
		return
	}
	body.project = model.projection && body.Preview == "proj"
	body.steps, body.embed, body.fields = body.Sample.Steps, body.Embed, map[string]any{}
	for i, ref := range body.References {
		body.pictures = append(body.pictures, fantasiPicture{fmt.Sprintf("reference_%d", i+1), ref})
	}
	if body.Init != "" {
		if *body.Strength <= 0 || *body.Strength > 1 {
			writeInvalidRequestMessage(w, "strength must be greater than zero and at most one")
			return
		}
		body.pictures = append(body.pictures, fantasiPicture{"image", body.Init})
		body.fields["denoise"] = *body.Strength
	}
	h.submitFantasi(w, r, model, body.fantasiRequest, media.MP4Shape{})
}

func (body fantasiRequest) input(model fantasiModel) (json.RawMessage, []artifact.Content, error) {
	if strings.TrimSpace(body.Prompt) == "" || len(body.Prompt) > maxRequestBytes || strings.ContainsRune(body.Prompt, 0) ||
		body.Width <= 0 || body.Height <= 0 || body.Width > maxImageDimension || body.Height > maxImageDimension || int64(body.Width)*int64(body.Height) > maxImagePixels ||
		body.Seed < 0 || body.steps < 1 {
		return nil, nil, errors.New("invalid prompt, dimensions, seed or sample_steps")
	}
	if strings.Contains(strings.ToLower(body.Prompt), "<lora:") {
		return nil, nil, errors.New("LoRA prompt tags are unsupported")
	}
	fields := body.fields
	fields["prompt"], fields["width"], fields["height"] = body.Prompt, body.Width, body.Height
	fields["seed"], fields["steps"] = body.Seed, body.steps
	var images [][]byte
	var contents []artifact.Content
	for _, picture := range body.pictures {
		data, err := decodeNativeImageData(picture.encoded)
		if err != nil || strings.HasPrefix(picture.encoded, "data:") || http.DetectContentType(data) != media.PNGMediaType {
			return nil, nil, errors.Join(err, errors.New("expected a base64 PNG"))
		}
		images = append(images, data)
		content, err := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: media.PNGMediaType, Schema: attachmentSchema}.OwnedContentBytes(data)
		if err != nil {
			return nil, nil, err
		}
		contents = append(contents, content)
		fields[picture.name] = content.Descriptor.ID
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
	jobs map[artifact.ID]fantasiJob
}

// Each job binds only its wire settings to its response method. Check the recipe before serving or cancelling it.
type fantasiJob struct {
	scope string
	serve func(*Handler, http.ResponseWriter, *http.Request, operation.Status, bool)
}

type fantasiPreview struct {
	Pass  int    `json:"pass"`
	Step  int    `json:"step"`
	Total uint64 `json:"total_steps"`
	PNG   []byte `json:"b64_json"`
}

type fantasiSettings struct {
	preview         atomic.Pointer[fantasiPreview]
	cancelRequested atomic.Bool
	mode            string
	format          string
	video           media.MP4Shape
	parameters      string
	created         int64
}

func (h *Handler) submitFantasi(w http.ResponseWriter, r *http.Request, model fantasiModel, body fantasiRequest, video media.MP4Shape) {
	if body.Seed == -1 {
		body.Seed = int64(rand.Int32())
	}
	input, contents, err := body.input(model)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	for _, content := range contents {
		if err := h.publishAttachment(r.Context(), content); err != nil {
			writeGenerationError(w, err)
			return
		}
	}
	ctx := context.WithoutCancel(r.Context())
	settings := &fantasiSettings{mode: model.mode, format: body.Format, created: time.Now().UnixMilli(), video: video}
	if body.embed {
		settings.parameters = fmt.Sprintf("%s\nSteps: %d, Seed: %d, Size: %dx%d", body.Prompt, body.steps, body.Seed, body.Width, body.Height)
	}
	if body.project {
		ctx = processmeasure.WithPreview(ctx, func(step int, png []byte) {
			if png == nil {
				settings.preview.Store(nil)
				return
			}
			settings.preview.Store(&fantasiPreview{Pass: 1, Step: step, PNG: png})
		})
	}
	id, err := h.submitWorkflow(ctx, workflowGeneration, model.capability, input, nil)
	if err != nil {
		writeGenerationError(w, err)
		return
	}
	h.rememberFantasiJob(id, fantasiJob{scope: r.PathValue("recipe"), serve: settings.serve})
	poll := strings.TrimSuffix(r.URL.Path, settings.mode) + "jobs/" + id.String()
	writeJSON(w, http.StatusAccepted, map[string]any{"id": id, "kind": settings.mode, "created": settings.created, "status": "queued", "poll_url": poll})
}

func (h *Handler) rememberFantasiJob(id artifact.ID, job fantasiJob) {
	h.fantasi.mu.Lock()
	if h.fantasi.jobs == nil {
		h.fantasi.jobs = make(map[artifact.ID]fantasiJob)
	}
	if len(h.fantasi.jobs) >= h.config.MaxStoredResponses {
		for key := range h.fantasi.jobs {
			if _, live := h.operations.Status(key); !live {
				delete(h.fantasi.jobs, key)
			}
		}
	}
	h.fantasi.jobs[id] = job
	h.fantasi.mu.Unlock()
}

func (h *Handler) fantasiJob(w http.ResponseWriter, r *http.Request) {
	h.serveFantasiJob(w, r, false)
}

func (h *Handler) fantasiCancel(w http.ResponseWriter, r *http.Request) {
	h.serveFantasiJob(w, r, true)
}

func (h *Handler) serveFantasiJob(w http.ResponseWriter, r *http.Request, cancel bool) {
	job, status, ok := h.findFantasiJob(r, r.PathValue("id"), false)
	if !ok {
		writeError(w, http.StatusNotFound, "job_not_found", "unknown generation job")
		return
	}
	job.serve(h, w, r, status, cancel)
}

func (h *Handler) findFantasiJob(r *http.Request, raw string, music bool) (fantasiJob, operation.Status, bool) {
	id, err := artifact.ParseID(raw)
	h.fantasi.mu.Lock()
	job, found := h.fantasi.jobs[id]
	h.fantasi.mu.Unlock()
	status, live := h.operations.Status(id)
	return job, status, err == nil && found && live && job.scope == r.PathValue("recipe") && (status.Task == recipe.TaskAudioGeneration) == music
}

func (settings *fantasiSettings) serve(h *Handler, w http.ResponseWriter, r *http.Request, status operation.Status, cancel bool) {
	id := status.ID
	// 532d2c15 counts work within each stage. Only sampling has a step count.
	progress := map[string]any{"stage": "conditioning", "pass": 0, "unit": nil, "completed": nil, "total": nil}
	if status.Progress.Total != nil {
		progress["pass"] = 1
	}
	if status.State == operation.StatePublishing || status.State == operation.StateCompleted {
		progress["stage"] = "encoding"
		if settings.mode == "img_gen" {
			progress["detail"], progress["unit"] = "image", "images"
			progress["completed"], progress["total"] = 1, 1
		} else {
			progress["detail"] = "video"
		}
	} else if status.Progress.Total != nil {
		progress["stage"], progress["unit"] = "sampling", "steps"
		progress["completed"], progress["total"] = status.Progress.Completed, *status.Progress.Total
	}
	if cancel && h.operations.Cancel(id) {
		settings.cancelRequested.Store(true)
	}
	answer := map[string]any{
		"id": id, "kind": settings.mode, "created": settings.created,
		"status": "generating", "progress": progress, "cancel_requested": settings.cancelRequested.Load(),
	}
	switch status.State {
	case operation.StateRunning:
		// FlowDraw publishes the PNG before reporting its step. A poll can
		// straddle the two. Use the actual schedule, including init strength.
		if latest := settings.preview.Load(); !cancel && latest != nil && status.Progress.Total != nil && uint64(latest.Step) <= status.Progress.Completed {
			frame := *latest
			frame.Total = *status.Progress.Total
			answer["preview"] = frame
		}
	case operation.StateAdmitted:
		answer["status"], progress["stage"] = "queued", "queued"
	case operation.StateBlocked, operation.StateFailed:
		answer["status"], answer["error"] = "failed", status.Failure
	case operation.StateCancelled:
		answer["status"] = "cancelled"
	case operation.StateCompleted:
		result, err := h.fantasiResult(r.Context(), status.Outputs, settings)
		if err != nil {
			writeError(w, http.StatusInternalServerError, "invalid_output", err.Error())
			return
		}
		answer["status"] = "completed"
		answer["result"] = result
	}
	writeJSON(w, http.StatusOK, answer)
}

// Read the final output, skipping prompt sidecars and unfinished pictures.
func (h *Handler) fantasiResult(ctx context.Context, outputs []artifact.ID, settings *fantasiSettings) (any, error) {
	want := media.PNGMediaType
	switch settings.format {
	case "webm":
		want = media.WebMMediaType
	case "mp4":
		want = media.MP4MediaType
	}
	for _, output := range slices.Backward(outputs) {
		descriptor, found, err := h.repository.Artifact(ctx, output)
		if err != nil {
			return nil, err
		}
		if !found || descriptor.MediaType != want {
			continue
		}
		content, held, err := artifact.ReadContent(ctx, h.repository, output)
		if err != nil || !held {
			return nil, errors.Join(err, fmt.Errorf("job has no stored %s", want))
		}
		data := content.Data
		if want == media.MP4MediaType {
			shape, err := media.DecodeMP4Shape(data)
			if err != nil || shape.Width != settings.video.Width || shape.Height != settings.video.Height || shape.FPS != settings.video.FPS {
				return nil, errors.Join(err, errors.New("MP4 track differs from requested video"))
			}
			return map[string]any{"output_format": "mp4", "mime_type": want, "frame_count": shape.Frames, "fps": shape.FPS,
				"b64_json": data, "url": "/artifacts/content?id=" + url.QueryEscape(output.String())}, nil
		}
		if want == media.WebMMediaType {
			shape, err := media.DecodeWebMShape(data)
			if err != nil || shape != settings.video {
				return nil, errors.Join(err, errors.New("WebM track differs from requested video"))
			}
			return map[string]any{"output_format": "webm", "mime_type": want, "frame_count": shape.Frames, "fps": shape.FPS, "b64_json": data}, nil
		}
		data, err = fantasiPNG(data, settings.parameters)
		return map[string]any{"output_format": "png", "images": []map[string]any{{"index": 0, "b64_json": data}}}, err
	}
	return nil, fmt.Errorf("job returned no %s", want)
}

func fantasiPNG(data []byte, parameters string) ([]byte, error) {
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
