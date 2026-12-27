package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"mime"
	"net/http"
	"net/http/httptest"
	"path"
	"path/filepath"
	"strings"

	"overgo/internal/bookstudio"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
)

// ownRequests answers what this process asks of itself, by every rule that holds for what others ask of it.
type ownRequests struct{ handler http.Handler }

// RoundTrip implements http.RoundTripper. A handler that panics fails its request, as it does under net/http, where
// this request's caller, which runs in the background, would otherwise end the server.
func (own ownRequests) RoundTrip(request *http.Request) (answer *http.Response, err error) {
	defer func() {
		if failed := recover(); failed != nil {
			answer, err = nil, fmt.Errorf("%s failed: %v", request.URL.Path, failed)
		}
	}()
	recorder := httptest.NewRecorder()
	own.handler.ServeHTTP(recorder, request)
	return recorder.Result(), nil
}

// newStudio makes films, and keeps them in the server's store. A server without one has none.
func newStudio(h *Handler, repository *overgodb.Store) *bookstudio.Studio {
	if repository == nil || h.config.OvergoDBPath == "" {
		return nil
	}
	models := h.config.FilmModels
	if models == nil {
		models = h
	}
	studio := &bookstudio.Studio{
		Store: repository, Client: &http.Client{Transport: ownRequests{models}}, Server: "http://127.0.0.1", Key: h.config.APIKey,
		Folder:    dataroot.Roots{Store: h.config.OvergoDBPath}.Films(),
		Resources: h.renderResources,
		Changed:   func() { h.events.publish("workspace.changed", workspaceChange{Inventory: "/bookstudio"}) },
	}
	finish := studioFinishers{h, h.config.FinishStill, h.config.FinishClip}
	if finish.still != nil {
		studio.FinishStill = finish.finishStill
	}
	if finish.clip != nil {
		studio.FinishClip = finish.finishClip
	}
	return studio
}

// Capture the configured finishers when the studio is created. Only an
// actual render needs the server's admission slot.
type studioFinishers struct {
	handler *Handler
	still   media.StillFinisher
	clip    media.ClipFinisher
}

func (f studioFinishers) finishStill(ctx context.Context, src image.Image, e media.StillEnhancement) ([]byte, error) {
	var data []byte
	err := f.handler.runStudioFinish(ctx, e.DeviceBytes(src), e.Method == "imagesr", func() (err error) {
		data, err = f.still(ctx, src, e)
		return err
	})
	return data, err
}

func (f studioFinishers) finishClip(ctx context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
	// The store can satisfy a known export without taking a slot.
	identity, render, err := f.clip(ctx, e, fps)
	if err != nil || render == nil {
		return identity, nil, err
	}
	return identity, func(src []byte) ([]byte, media.Encoding, error) {
		var data []byte
		var encoding media.Encoding
		err := f.handler.runStudioFinish(ctx, e.DeviceBytes(src), false, func() (err error) {
			data, encoding, err = render(src)
			return err
		})
		return data, encoding, err
	}, nil
}

// studioRoute answers for the films, where there are any.
func studioRoute(answer func(*Handler, http.ResponseWriter, *http.Request)) routeHandler {
	return func(h *Handler, response http.ResponseWriter, request *http.Request) {
		if h.studio == nil {
			writeError(response, http.StatusServiceUnavailable, "repository_unavailable", "films are kept in a store, and this server runs without one")
			return
		}
		answer(h, response, request)
	}
}

func writeStudioError(response http.ResponseWriter, err error) {
	if errors.Is(err, bookstudio.ErrChanged) {
		writeError(response, http.StatusConflict, "changed_meanwhile", err.Error())
		return
	}
	writeError(response, http.StatusUnprocessableEntity, "film_refused", err.Error())
}

// studioQuestion answers an operation that only reads, asked in the query of its address.
func (h *Handler) studioQuestion(response http.ResponseWriter, request *http.Request) {
	h.studioAnswer(response, request, func(operation bookstudio.Operation) (json.RawMessage, error) {
		return operation.Asked(request.URL.Query())
	})
}

// studioOperation does an operation that changes something, asked as JSON.
func (h *Handler) studioOperation(response http.ResponseWriter, request *http.Request) {
	var asked json.RawMessage
	if h.decodeMultimodalJSON(response, request, &asked) {
		h.studioAnswer(response, request, func(bookstudio.Operation) (json.RawMessage, error) { return asked, nil })
	}
}

// studioAnswer does the operation that its route is named after.
func (h *Handler) studioAnswer(response http.ResponseWriter, request *http.Request, asked func(bookstudio.Operation) (json.RawMessage, error)) {
	operation, err := bookstudio.OperationNamed(path.Base(request.URL.Path))
	var question json.RawMessage
	if err == nil {
		question, err = asked(operation)
	}
	var answer any
	if err == nil {
		answer, err = operation.Do(request.Context(), h.studio, question)
	}
	if err != nil {
		writeStudioError(response, err)
		return
	}
	writeJSON(response, http.StatusOK, answer)
}

// studioTools offers the same operations to agents, as the tools of an MCP server.
func (h *Handler) studioTools(response http.ResponseWriter, request *http.Request) {
	var message json.RawMessage
	if !h.decodeMultimodalJSON(response, request, &message) {
		return
	}
	if answer := h.studio.RPC(request.Context(), message); answer != nil {
		writeJSON(response, http.StatusOK, answer)
		return
	}
	response.WriteHeader(http.StatusAccepted)
}

// studioFile gives a finished film, its subtitles, or an export of it for an editing program.
func (h *Handler) studioFile(response http.ResponseWriter, request *http.Request) {
	asked := request.URL.Query()
	var output *bookstudio.OutputRequest
	if asked.Has("output") {
		output = new(bookstudio.OutputRequest)
		if err := strictjson.DecodeBytes([]byte(asked.Get("output")), output); err != nil {
			writeStudioError(response, err)
			return
		}
	}
	err := h.studio.Give(request.Context(), asked.Get("film"), asked.Get("part"), output, func(file string) {
		response.Header().Set("Cache-Control", "no-cache") // a film that is put together again has the same name
		name := filepath.Base(file)
		if output != nil && asked.Get("part") == "export" {
			name = asked.Get("film") + "-" + output.Scope + ".zip"
		}
		response.Header().Set("Content-Disposition", mime.FormatMediaType("inline", map[string]string{"filename": name}))
		if strings.HasSuffix(file, ".srt") {
			response.Header().Set("Content-Type", "application/x-subrip")
		}
		http.ServeFile(response, request, file)
	})
	if err != nil {
		writeStudioError(response, err)
	}
}
