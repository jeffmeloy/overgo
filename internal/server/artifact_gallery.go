package server

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"image/gif"
	"io"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/overgodb"
)

var errBrowseRepositoryUnavailable = errors.New("artifact browsing is not configured")

const maxClipShapeInspectBytes = 64 << 20

type artifactClipShape struct {
	Width  int `json:"width"`
	Height int `json:"height"`
	Frames int `json:"frames"`
	FPS    int `json:"fps"`
}

type artifactSummary struct {
	Descriptor artifact.Descriptor `json:"descriptor"`
	Producers  []artifact.ID       `json:"producers,omitempty"`
	Payload    bool                `json:"payload"`
	Clip       *artifactClipShape  `json:"clip,omitempty"`
	// ClipUnread is why a stored clip's shape could not be read (clipShapeOf); none for a clip read and for any other
	// artifact.
	ClipUnread string `json:"clip_unread,omitzero"`
}

type artifactGalleryResponse struct {
	Count     int               `json:"count"`
	Limit     int               `json:"limit"`
	Truncated bool              `json:"truncated"`
	Next      string            `json:"next,omitzero"`
	Artifacts []artifactSummary `json:"artifacts"`
}

func (h *Handler) artifactGallery(response http.ResponseWriter, request *http.Request) {
	store, ok := h.requireBrowseStore(response, request)
	if !ok {
		return
	}
	query, limit, err := h.artifactQuery(request)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	// newest: the kind's artifacts newest first (a query pages by identity), kept
	// to the media-type prefix a slot or gallery asks for, each with the runs
	// that produced it; no cursor, the limit is the page.
	if media := request.URL.Query().Get("media"); request.URL.Query().Get("newest") != "" {
		recent, err := store.RecentArtifacts(request.Context(), query.Kind, limit, func(descriptor artifact.Descriptor) bool {
			return strings.HasPrefix(descriptor.MediaType, media)
		})
		if err != nil {
			writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
			return
		}
		items := make([]artifactSummary, 0, len(recent))
		for _, item := range recent {
			items = append(items, artifactSummary{Descriptor: item.Descriptor, Producers: item.Producers, Payload: item.Payload})
		}
		writeJSON(response, http.StatusOK, artifactGalleryResponse{Count: len(items), Limit: limit, Artifacts: items})
		return
	}
	// A page's rows, total, producers and clip read at one view: a first
	// page's at the current head, a continuation's at its cursor's.
	read, err := store.ReadAtCursor(request.Context(), query.Cursor)
	if err != nil {
		writeReadError(response, err)
		return
	}
	result, err := read.Query(request.Context(), query)
	if err != nil {
		writeReadError(response, err)
		return
	}
	next, err := encodeNextCursor(result.Next)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
		return
	}
	items := make([]artifactSummary, 0, len(result.Artifacts))
	for _, descriptor := range result.Artifacts {
		_, payload := slices.BinarySearchFunc(result.Contents, descriptor.ID, func(content overgodb.ContentView, id artifact.ID) int {
			return artifact.CompareID(content.Artifact, id)
		})
		producers := make([]artifact.ID, 0)
		for _, edge := range result.Lineage {
			if edge.Child == descriptor.ID && edge.Relation == artifact.RelationProducedBy {
				producers = append(producers, edge.Parent)
			}
		}
		summary := artifactSummary{Descriptor: descriptor, Producers: producers, Payload: payload}
		if query.Artifact != nil && payload {
			if shape, err := clipShapeOf(request.Context(), read, descriptor); err != nil {
				summary.ClipUnread = err.Error()
			} else {
				summary.Clip = shape
			}
		}
		items = append(items, summary)
	}
	writeJSON(response, http.StatusOK, artifactGalleryResponse{
		Count: result.Matched, Limit: limit, Truncated: result.Truncated, Next: next, Artifacts: items,
	})
}

// clipShapeOf inspects stored MP4 or GIF bytes to report width, height, frame count, and frame rate: none for an
// artifact that is no clip or too large to inspect, and why a stored clip's shape cannot be read, which its detail
// query names beside it (artifactSummary.ClipUnread) and stays answered.
func clipShapeOf(ctx context.Context, store artifact.Reader, descriptor artifact.Descriptor) (*artifactClipShape, error) {
	if descriptor.Size == 0 || descriptor.Size > maxClipShapeInspectBytes {
		return nil, nil
	}
	if descriptor.MediaType != media.MP4MediaType && descriptor.MediaType != media.GIFMediaType {
		return nil, nil
	}
	_, reader, found, err := store.OpenContent(ctx, descriptor.ID)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, fmt.Errorf("the store holds no content of clip %s", descriptor.ID)
	}
	if closer, ok := reader.(io.Closer); ok {
		defer closer.Close()
	}
	data, err := io.ReadAll(io.LimitReader(reader, maxClipShapeInspectBytes+1))
	if err != nil {
		return nil, err
	}
	switch descriptor.MediaType {
	case media.MP4MediaType:
		shape, err := media.DecodeMP4Shape(data)
		if err != nil {
			return nil, err
		}
		return &artifactClipShape{Width: shape.Width, Height: shape.Height, Frames: shape.Frames, FPS: shape.FPS}, nil
	case media.GIFMediaType:
		decoded, err := gif.DecodeAll(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		if len(decoded.Image) == 0 {
			return nil, errors.New("the GIF holds no frame")
		}
		width, height := decoded.Config.Width, decoded.Config.Height
		if width <= 0 || height <= 0 {
			bounds := decoded.Image[0].Bounds()
			width, height = bounds.Dx(), bounds.Dy()
		}
		var delaySum int
		for _, d := range decoded.Delay {
			delaySum += d
		}
		fps := 0
		if delaySum > 0 {
			fps = max(1, int(math.Round(100.0*float64(len(decoded.Delay))/float64(delaySum))))
		}
		return &artifactClipShape{Width: width, Height: height, Frames: len(decoded.Image), FPS: fps}, nil
	default:
		return nil, nil
	}
}

func (h *Handler) artifactContent(response http.ResponseWriter, request *http.Request) {
	id, err := artifact.ParseID(request.URL.Query().Get("id"))
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	store, ok := h.requireBrowseStore(response, request)
	if !ok {
		return
	}
	descriptor, reader, found, err := store.OpenContent(request.Context(), id)
	if closer, ok := reader.(io.Closer); ok {
		defer closer.Close()
	}
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "payload_missing", "artifact has no inline payload")
		return
	}
	mediaType := descriptor.MediaType
	mediaType = cmp.Or(mediaType, "application/octet-stream")
	response.Header().Set("Content-Type", mediaType)
	response.Header().Set("Content-Length", strconv.FormatUint(descriptor.Size, 10))
	response.WriteHeader(http.StatusOK)
	_, _ = io.Copy(response, reader)
}

func (h *Handler) artifactQuery(request *http.Request) (overgodb.Query, int, error) {
	values := request.URL.Query()
	limit, err := queryInt("limit", values.Get("limit"), h.config.MaxStoredResponses)
	if err != nil {
		return overgodb.Query{}, 0, err
	}
	var selected *artifact.ID
	if value := values.Get("id"); value != "" {
		id, err := artifact.ParseID(value)
		if err != nil {
			return overgodb.Query{}, 0, err
		}
		selected = &id
	}
	if limit <= 0 || limit > h.config.MaxStoredResponses {
		return overgodb.Query{}, 0, errors.New("artifact gallery: invalid limit")
	}
	query := overgodb.Query{
		Artifact: selected, MaxResults: limit,
		Projection: overgodb.ProjectArtifacts | overgodb.ProjectContentPresence | overgodb.ProjectParents,
	}
	if query.Cursor, err = parsePageCursor(values.Get("cursor")); err != nil {
		return overgodb.Query{}, 0, err
	}
	if selected == nil && values.Get("kind") != "" {
		value := values.Get("kind")
		kind, err := artifact.ParseKind(value)
		if err != nil {
			return overgodb.Query{}, 0, err
		}
		query.Kind = kind
	}
	return query, limit, nil
}

func encodeNextCursor(cursor *overgodb.QueryCursor) (string, error) {
	if cursor == nil {
		return "", nil
	}
	return overgodb.EncodeQueryCursor(*cursor)
}

func (h *Handler) browseStore(ctx context.Context) (*overgodb.Store, error) {
	store := cmp.Or(h.repository, h.browseRepository)
	if store == nil {
		return nil, errBrowseRepositoryUnavailable
	}
	if err := store.Refresh(ctx); err != nil {
		return nil, err
	}
	return store, nil
}

func (h *Handler) requireBrowseStore(response http.ResponseWriter, request *http.Request) (*overgodb.Store, bool) {
	store, err := h.browseStore(request.Context())
	if errors.Is(err, errBrowseRepositoryUnavailable) {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "artifact browsing is not configured")
		return nil, false
	}
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", "cannot refresh the artifact store: "+err.Error())
		return nil, false
	}
	return store, true
}
