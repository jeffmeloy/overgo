package server

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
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
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
)

// nativeImageData is one picture or clip a route made and, for a reference shot that saved its tail, that tail's
// identity a continued hop names and a first hop's drift numbers.
type nativeImageData struct {
	URL        string          `json:"url"`
	TailLatent artifact.ID     `json:"tail_latent_id,omitzero"`
	DriftStats json.RawMessage `json:"drift_stats,omitempty"`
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

// Both routes submit one operation and return the URL of the picture or clip it made.
func (h *Handler) nativeVisualGeneration(response http.ResponseWriter, request *http.Request, task recipe.Task) {
	started := time.Now()
	capability, fields, ok := h.nativeWorkflowRequest(response, request, task)
	if !ok {
		return
	}
	if task == recipe.TaskVideoGen && request.Header.Get("Accept") == "text/event-stream" {
		h.avatarStream(response, request, capability, fields)
		return
	}
	format, err := takeNativeString(fields, "response_format")
	if err != nil || format != "" && format != "url" {
		writeInvalidRequestMessage(response, "response_format must be url")
		return
	}
	var number string
	accept := videoOutput
	refs := nativeReferences{h: h, ctx: request.Context()}
	if task == recipe.TaskImageGen {
		accept = func(kind string) bool { return strings.HasPrefix(kind, "image/") }
		if _, numbered := fields["request"]; numbered {
			number, err = takeNativeString(fields, "request")
			if err != nil || !validRequestID(number) {
				writeInvalidRequestMessage(response, "invalid image request number")
				return
			}
		}
		err = nativeImageFields(capability.Controls, fields)
	} else {
		err = refs.videoFields(capability.Controls, fields)
	}
	if err == nil {
		err = refs.visualFields(task, capability.Controls, fields)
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
	savesTail := string(bytes.TrimSpace(fields["save_tail"])) == "true"
	status, ok := h.runNativeWorkflow(response, request, capability, input, number)
	if !ok {
		return
	}
	store, ok := h.requireBrowseStore(response, request)
	if !ok {
		return
	}
	// Beside the picture a run publishes what it was drawn from, and before it the picture its finishing began with;
	// beside a clip, the tail it saved and its drift numbers.
	var made nativeImageData
	for _, id := range slices.Backward(status.Outputs) {
		descriptor, found, err := store.Artifact(request.Context(), id)
		if err == nil && found && descriptor.Schema == h3DriftContract.Schema {
			var drift artifact.Content
			drift, found, err = artifact.ReadContent(request.Context(), store, id)
			made.DriftStats = drift.Data
		}
		if err != nil {
			writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
			return
		}
		if found && descriptor.Schema == h3TailContract.Schema {
			made.TailLatent = id
		}
		if found && accept(descriptor.MediaType) {
			// A shot the store answers comes back with the tail its first run published (storedTail). One whose draw ended
			// before that run was recorded has none, and a next hop cannot continue from it.
			if savesTail && !made.TailLatent.Valid() {
				writeError(response, http.StatusConflict, "tail_unavailable", "the store holds this shot's clip and no tail for it, as its first run ended before it was recorded: draw it at another seed")
				return
			}
			made.URL = "/artifacts/content?id=" + url.QueryEscape(id.String())
			response.Header().Set("X-Overgo-Recipe", capability.Recipe.String())
			writeJSON(response, http.StatusOK, nativeImageResponse{Created: started.Unix(), Data: []nativeImageData{made}})
			return
		}
	}
	writeError(response, http.StatusInternalServerError, "invalid_output", "generation returned an unexpected media type")
}

// nativeImageFields translates the alternate spellings used by BookStudio
// before the ordinary workflow checks required fields and their types.
func nativeImageFields(controls []workflowControl, fields map[string]json.RawMessage) error {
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
	return nil
}

// videoOutput accepts what the video executors publish: GIF-encoded video
// (mediacapability.OutputContent) beside any container video type.
func videoOutput(mediaType string) bool {
	return mediaType == media.GIFMediaType || strings.HasPrefix(mediaType, "video/")
}

func (h *Handler) nativeAudioSpeech(response http.ResponseWriter, request *http.Request) {
	h.nativeAudioOutput(response, request, recipe.TaskSpeech)
}

func (h *Handler) nativeAudioGeneration(response http.ResponseWriter, request *http.Request) {
	h.nativeAudioOutput(response, request, recipe.TaskAudioGeneration)
}

func (h *Handler) nativeAudioOutput(response http.ResponseWriter, request *http.Request, task recipe.Task) {
	capability, fields, ok := h.nativeWorkflowRequest(response, request, task)
	if !ok {
		return
	}
	input, err := marshalWorkflowInput(capability.Controls, fields)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	if request.Header.Get("Accept") == "text/event-stream" {
		if task != recipe.TaskSpeech {
			writeInvalidRequestMessage(response, "music output is a complete stereo WAV")
			return
		}
		h.speechOutputStream(response, request, capability, workflowRequest{Task: capability.Task, Recipe: capability.Recipe, Input: input})
		return
	}
	status, ok := h.runNativeWorkflow(response, request, capability, input, "")
	if !ok {
		return
	}
	if len(status.Outputs) != 1 {
		writeError(response, http.StatusInternalServerError, "invalid_output", "audio generation requires one audio artifact")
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
		writeError(response, http.StatusInternalServerError, "invalid_output", "generation output is not an audio artifact")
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
	limit := int64(maxRequestBytes)
	if task == recipe.TaskVideoGen && request.Header.Get("Accept") == "text/event-stream" {
		// The browser keeps a microphone rehearsal private until insertion.
		limit += int64(base64.StdEncoding.EncodedLen(maxMediaBytes))
	}
	if !decodeJSONBounded(response, request, &fields, limit) {
		return WorkflowCapability{}, nil, false
	}
	model, err := takeNativeString(fields, "model")
	if err == nil && model == "" && task == recipe.TaskVideoGen && fields["engine"] != nil {
		err = strictjson.DecodeBytes(fields["engine"], &model)
	}
	if err != nil {
		writeInvalidRequest(response, err)
		return WorkflowCapability{}, nil, false
	}
	capabilities, err := h.config.Workflows.WorkflowCapabilities(request.Context(), workflowGeneration)
	if err != nil {
		writeGenerationError(response, err)
		return WorkflowCapability{}, nil, false
	}
	// BookStudio's project has one configured still model for both stages.
	// An explicit recipe or artifact identity always selects only itself.
	if task == recipe.TaskImageGen {
		switch strings.ToLower(model) {
		case "flux.1-krea-dev", "flux-krea-dev":
			model = "flux-krea-dev"
			if strictjson.HasValue(fields["reference_images"]) {
				model = "flux-kontext-dev"
			}
		case "flux.1-kontext-dev", "flux-kontext-dev":
			model = "flux-kontext-dev"
		}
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
		_, err = validateWorkflowInput(controls, input)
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
	var match WorkflowCapability
	for _, capability := range capabilities {
		if capability.Task != task || capability.Refusal != "" || (task == recipe.TaskAudioGeneration && capability.Verification != modelrecipe.StateVerified) {
			continue
		}
		if model == "" || model == capability.Recipe.String() || model == capability.model.String() {
			return capability, nil
		}
		if slices.ContainsFunc(capability.Controls, func(c workflowControl) bool { return c.NativeModel == model }) {
			if match.Recipe.Valid() {
				return WorkflowCapability{}, errors.New("multiple native media recipes match, specify a recipe ID")
			}
			match = capability
		}
	}
	if match.Recipe.Valid() {
		return match, nil
	}
	return WorkflowCapability{}, errors.New("workflow workspace: active native media recipe is absent")
}

func (h *Handler) runNativeWorkflow(
	response http.ResponseWriter,
	request *http.Request,
	capability WorkflowCapability,
	input json.RawMessage,
	number string,
) (operation.Status, bool) {
	status, err := h.waitNativeWorkflow(request.Context(), capability, input, number)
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

func (h *Handler) waitNativeWorkflow(ctx context.Context, capability WorkflowCapability, input json.RawMessage, number string) (operation.Status, error) {
	// Only a numbered submission can be recovered after the caller disconnects.
	run := ctx
	if number != "" {
		run = context.WithoutCancel(ctx)
	}
	id, _, err := h.startWorkflow(run, ctx, workflowGeneration, capability, workflowRequest{
		Task: capability.Task, Recipe: capability.Recipe, Input: input, Request: number,
	})
	if err != nil {
		return operation.Status{}, err
	}
	bookstudio.ReportOperation(ctx, id)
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

// The operation owns the writer until Wait joins it, including on disconnect.
// Its ID is the turn ID. A replacement joins the old handler before announcing
// its own clock, so neither a late callback nor a terminal write can cross turns.
func (h *Handler) avatarStream(w http.ResponseWriter, r *http.Request, c WorkflowCapability, fields map[string]json.RawMessage) {
	if h.repository == nil || c.avatar.Plan == nil || c.avatar.Stream == nil {
		writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, "live video requires a local video recipe with reference_1 and driving_audio")
		return
	}
	refs := nativeReferences{h: h, ctx: r.Context()}
	if err := refs.visualFields(c.Task, c.Controls, fields); err != nil {
		writeInvalidRequest(w, err)
		return
	}
	var input avatarInput
	raw, err := json.Marshal(fields)
	if err == nil {
		err = strictjson.DecodeBytes(raw, &input)
	}
	validSource := input.Audio.Valid() != (len(input.Microphone) > 0)
	if input.Speech != nil {
		validSource = !input.Audio.Valid() && len(input.Microphone) == 0 && !input.Record && input.Speech.Recipe.Valid()
	}
	if err != nil || strings.TrimSpace(input.Session) == "" || !input.Portrait.Valid() || !validSource {
		writeInvalidRequest(w, errors.Join(err, errors.New("live video requires session_id, reference_1 and one of driving_audio, microphone_wav or unrecorded speech")))
		return
	}
	r, leave := h.voices.join(w, r, false)
	if leave == nil {
		return
	}
	defer leave()
	if id := r.Header.Get(voiceHeader); id != "" {
		input.Session = id
	}
	ctx, release := h.avatars.begin(r.Context(), input.Session, h.config.MaxConcurrent)
	if release == nil {
		writeError(w, http.StatusTooManyRequests, "server_busy", "all live video sessions are busy")
		return
	}
	defer release()
	if ctx.Err() != nil {
		return
	}
	if input.Speech != nil {
		speech, stop, err := h.startAvatarSpeech(ctx, *input.Speech)
		if err != nil {
			writeInvalidRequest(w, err)
			return
		}
		defer stop()
		input.live = speech
	}
	turn, err := input.prepare(ctx, h.repository, c.avatar)
	if err != nil {
		if ctx.Err() == nil {
			writeInvalidRequest(w, err)
		}
		return
	}
	id, err := h.operations.Submit(ctx, operation.Request{Task: c.Task, Recipe: c.Recipe}, func(execution context.Context, reporter operation.Reporter) (operation.Completion, error) {
		return h.executeObservedOperation(execution, reporter, c.Task, c.Recipe, c.model, func(execution context.Context, reporter operation.Reporter) (operation.Completion, error) {
			return turn.serve(execution, w, reporter.OperationID(), h.repository, c)
		})
	})
	if err != nil {
		writeGenerationError(w, err)
		return
	}
	status, err := h.operations.Wait(context.WithoutCancel(ctx), id)
	if ctx.Err() != nil {
		return
	}
	if turn.stream == nil {
		if err == nil {
			err = errors.New(cmp.Or(status.Failure, "live video stopped before playback"))
		}
		writeGenerationError(w, err)
		return
	}
	defer interruptResponseWrite(ctx, w)()
	if err != nil {
		emitNamedGenerationError(turn.stream.named, "error", err)
		return
	}
	turn.stream.named(string(status.State), status)
}

// Invoke the same admitted speech workflow as the composer. Keep its
// operation independent so an aborted draw can also stop a blocked producer.
type avatarSpeechInput struct {
	Recipe artifact.ID     `json:"recipe"`
	Input  json.RawMessage `json:"input"`
}

type avatarSpeech struct {
	blocks    chan media.DecodedAudio
	done      chan struct{}
	recording []float32
	sound     artifact.ID
	err       error
}

func (s *avatarSpeech) read(ctx context.Context) (media.DecodedAudio, error) {
	select {
	case <-ctx.Done():
		return media.DecodedAudio{}, context.Cause(ctx)
	case block, ok := <-s.blocks:
		if !ok {
			return media.DecodedAudio{}, s.err
		}
		return block, nil
	}
}

func (h *Handler) startAvatarSpeech(parent context.Context, input avatarSpeechInput) (*avatarSpeech, func(), error) {
	listed, err := h.config.Workflows.WorkflowCapabilities(parent, workflowGeneration)
	if err != nil {
		return nil, nil, err
	}
	c, err := selectWorkflowCapability(listed, recipe.TaskSpeech, input.Recipe)
	if err != nil {
		return nil, nil, err
	}
	if _, err := validateWorkflowInput(c.Controls, input.Input); err != nil {
		return nil, nil, err
	}
	s := &avatarSpeech{blocks: make(chan media.DecodedAudio, 8), done: make(chan struct{})}
	ctx, cancel := context.WithCancel(parent)
	var emitted media.DecodedAudio
	producer := media.WithAudioOutput(ctx, func(exec context.Context, a media.DecodedAudio) error {
		if a.Format.Channels != 1 || a.Format.SampleRate < 7350 || a.Format.SampleRate > 96000 || len(emitted.Samples) > 0 && a.Format != emitted.Format || len(a.Samples) > media.AvatarSpeechSeconds*int(a.Format.SampleRate)-len(emitted.Samples) {
			return errors.New("avatar: expected consistent mono speech of at most one minute")
		}
		emitted.Format = a.Format
		start := len(emitted.Samples)
		for _, x := range a.Samples {
			emitted.Samples = append(emitted.Samples, media.StoredPCM16(x))
		}
		a.Samples = emitted.Samples[start:len(emitted.Samples):len(emitted.Samples)]
		select {
		case <-exec.Done():
			return context.Cause(exec)
		case s.blocks <- a:
			return nil
		}
	})
	id, err := h.submitWorkflow(producer, workflowGeneration, c, input.Input, nil)
	if err != nil {
		cancel()
		return nil, nil, err
	}
	go func() {
		defer close(s.blocks)
		defer close(s.done)
		status, err := h.operations.Wait(context.WithoutCancel(ctx), id)
		if err != nil {
			s.err = err
			return
		}
		if status.State != operation.StateCompleted || len(status.Outputs) != 1 {
			s.err = errors.New("avatar: speech did not complete: " + status.Failure)
			return
		}
		s.sound = status.Outputs[0]
		content, err := artifact.RequireTypedContent(ctx, h.repository, s.sound)
		if err != nil {
			s.err = err
			return
		}
		if len(content.Data) > maxMediaBytes || content.Descriptor.MediaType != media.WAVMediaType {
			s.err = errors.New("avatar: invalid speech recording")
			return
		}
		audio, _, err := media.DecodeAudio(ctx, content.Data, 4*uint64(len(content.Data)))
		if err != nil {
			s.err = err
			return
		}
		s.recording = audio.Samples
		if len(emitted.Samples) == 0 {
			// A replay supplies only the stored recording.
			select {
			case s.blocks <- audio:
			case <-ctx.Done():
				s.err = context.Cause(ctx)
			}
		} else if audio.Format.SampleRate != emitted.Format.SampleRate || audio.Format.Channels != emitted.Format.Channels || !slices.Equal(emitted.Samples, audio.Samples) {
			s.err = errors.New("avatar: speech differed from the published waveform")
		}
	}()
	return s, func() { cancel(); <-s.done }, nil
}
