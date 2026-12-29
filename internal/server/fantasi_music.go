package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log"
	"math/rand/v2"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"reflect"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/processcontrol"
)

// Fantasi sends [Instrumental] through /lm when the selected model
// also offers vocals. Instrumental-only clients go straight to /synth.
func (h *Handler) fantasiPlan(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Caption  string `json:"caption"`
		Duration int    `json:"duration"`
		Lyrics   string `json:"lyrics"`
		Language string `json:"vocal_language"`
	}
	if !h.decodeMultimodalJSON(w, r, &body) {
		return
	}
	m, ok := h.selectFantasiModel(w, r, true)
	if !ok {
		return
	}
	fields := map[string]any{"caption": body.Caption, "duration": body.Duration, "seed": rand.Int32()}
	if strings.TrimSpace(body.Lyrics) == "[Instrumental]" {
		fields["instrumental"] = true
	} else {
		fields["lyrics"], fields["vocal_language"] = body.Lyrics, body.Language
	}
	m.capability.planOnly = true
	h.submitSong(w, r, m, fields, nil)
}

func (h *Handler) fantasiSynth(w http.ResponseWriter, r *http.Request) {
	var fields map[string]any
	if !h.decodeMultimodalJSON(w, r, &fields) {
		return
	}
	m, ok := h.selectFantasiModel(w, r, true)
	if !ok {
		return
	}
	var sources []artifact.ID
	if ref, planned := fields["plan_id"]; planned {
		raw, _ := ref.(string)
		_, status, found := h.findFantasiJob(r, raw, true)
		if !found || status.Recipe != m.capability.Recipe || status.State != operation.StateCompleted {
			writeInvalidRequestMessage(w, "expected a completed plan from this recipe")
			return
		}
		content, err := h.songOutput(r.Context(), status, artifact.JSONMediaType)
		var original map[string]any
		delete(fields, "plan_id")
		if err != nil {
			writeInvalidRequest(w, err)
			return
		}
		if err := json.Unmarshal(content.Data, &original); err != nil {
			writeGenerationError(w, err)
			return
		}
		if !reflect.DeepEqual(original, fields) {
			writeInvalidRequestMessage(w, "return the song from /lm unchanged")
			return
		}
		sources = []artifact.ID{content.Descriptor.ID}
	} else {
		if len(fields) != 2 || fields["caption"] == nil || fields["duration"] == nil {
			writeInvalidRequestMessage(w, "send caption and duration or the song from /lm")
			return
		}
		fields["instrumental"], fields["seed"] = true, rand.Int32()
	}
	h.submitSong(w, r, m, fields, sources)
}

func (h *Handler) submitSong(w http.ResponseWriter, r *http.Request, m fantasiModel, fields map[string]any, sources []artifact.ID) {
	input, err := marshalWorkflowInput(m.capability.Controls, fields)
	if err != nil {
		writeInvalidRequest(w, err)
		return
	}
	id, err := h.submitWorkflow(context.WithoutCancel(r.Context()), workflowGeneration, m.capability, input, sources)
	if err != nil {
		writeGenerationError(w, err)
		return
	}
	settings := fantasiSong{plan: m.capability.planOnly}
	h.rememberFantasiJob(id, fantasiJob{scope: r.PathValue("recipe"), serve: settings.serve})
	writeJSON(w, http.StatusOK, map[string]any{"id": id})
}

func (h *Handler) fantasiSongJob(w http.ResponseWriter, r *http.Request) {
	q, err := url.ParseQuery(r.URL.RawQuery)
	cancel := r.Method == http.MethodPost
	valid := len(q) == 1 && !cancel
	if len(q) == 2 {
		action := "result"
		if cancel {
			action = "cancel"
		}
		valid = len(q[action]) == 1 && q.Get(action) == "1"
	}
	if err != nil || !valid || len(q["id"]) != 1 || q.Get("id") == "" {
		writeInvalidRequestMessage(w, "expected job id and optional GET result=1 or POST cancel=1")
		return
	}
	job, status, ok := h.findFantasiJob(r, q.Get("id"), true)
	if !ok {
		writeError(w, http.StatusNotFound, "job_not_found", "unknown music job")
		return
	}
	job.serve(h, w, r, status, cancel)
}

func (h *Handler) songOutput(ctx context.Context, status operation.Status, want string) (artifact.Content, error) {
	if len(status.Outputs) == 0 {
		return artifact.Content{}, errors.New("missing music result")
	}
	id := status.Outputs[0]
	desc, found, err := h.repository.Artifact(ctx, id)
	if err != nil || !found || desc.MediaType != want {
		return artifact.Content{}, errors.Join(errors.New("unexpected music result"), err)
	}
	return artifact.RequireTypedContent(ctx, h.repository, id)
}

type fantasiSong struct{ plan bool }

func (song fantasiSong) serve(h *Handler, w http.ResponseWriter, r *http.Request, status operation.Status, cancel bool) {
	if cancel {
		h.operations.Cancel(status.ID)
	}
	state := "pending"
	switch status.State {
	case operation.StateFailed, operation.StateBlocked:
		state = "failed"
	case operation.StateCancelled:
		state = "cancelled"
	case operation.StateCompleted:
		state = "done"
		if r.URL.Query().Get("result") == "1" {
			if err := song.result(h, w, r, status); err != nil {
				writeError(w, http.StatusInternalServerError, "invalid_output", err.Error())
			}
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": state})
}

func (song fantasiSong) result(h *Handler, w http.ResponseWriter, r *http.Request, status operation.Status) error {
	ctx := r.Context()
	if song.plan {
		content, err := h.songOutput(ctx, status, artifact.JSONMediaType)
		if err != nil {
			return err
		}
		var fields map[string]any
		if err := json.Unmarshal(content.Data, &fields); err != nil {
			return err
		}
		fields["plan_id"] = status.ID
		writeJSON(w, http.StatusOK, []map[string]any{fields})
		return nil
	}
	content, err := h.songOutput(ctx, status, media.WAVMediaType)
	if err != nil {
		return err
	}
	ffmpeg, err := media.ResolveFFmpeg(h.config.FFmpegPath, "libmp3lame")
	if err != nil {
		return err
	}
	mp3, err := processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Args: []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-codec:a", "libmp3lame", "-f", "mp3", "pipe:1"}, Stdin: bytes.NewReader(content.Data)})
	if err != nil || len(mp3) == 0 {
		return errors.Join(errors.New("could not encode song as MP3"), err)
	}
	// Fantasi extracts the first part by reading the initial boundary line.
	parts := multipart.NewWriter(w)
	w.Header().Set("Content-Type", "multipart/mixed; boundary="+parts.Boundary())
	part, err := parts.CreatePart(textproto.MIMEHeader{"Content-Type": {"audio/mpeg"}})
	// After the first write the response has begun. A broken connection
	// cannot take a second JSON error response.
	if err == nil {
		_, err = part.Write(mp3)
	}
	if err == nil {
		err = parts.Close()
	}
	if err != nil {
		log.Printf("writing Fantasi song: %v", err)
	}
	return nil
}
