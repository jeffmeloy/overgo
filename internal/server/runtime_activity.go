package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

type runtimeSessionsResponse struct {
	Session   capabilityruntime.SessionSnapshot `json:"session"`
	Authority *runtimeAuthority                 `json:"authority,omitempty"`
	Slots     []slotStatusItem                  `json:"slots"`
	// Recent profiles the finished turns the server holds, oldest first.
	Recent []turnProfile `json:"recent"`
}

type runtimeAuthority struct {
	Model             artifact.ID              `json:"model"`
	Recipe            artifact.ID              `json:"recipe"`
	Task              recipe.Task              `json:"task"`
	Runtime           modelrecipe.Runtime      `json:"runtime,omitempty"`
	Placement         recipe.Placement         `json:"placement,omitempty"`
	Residency         recipe.ResidencyPolicy   `json:"residency,omitempty"`
	RealizedResidency recipe.RealizedResidency `json:"realized_residency,omitempty"`
	Stages            int                      `json:"stages"`
	Evidence          []artifact.ID            `json:"evidence,omitempty"`
}

type servingActivity struct {
	ID artifact.ID `json:"id"`
	runrecord.ServingObservation
}

type runtimeActivityResponse struct {
	Cursor       uint64             `json:"cursor,string"`
	Limit        int                `json:"limit"`
	Count        int                `json:"count"`
	Truncated    bool               `json:"truncated"`
	PublishFail  uint64             `json:"publish_failures"`
	Activity     []servingActivity  `json:"activity"`
	Operations   []operation.Status `json:"operations"`
	Stages       []json.RawMessage  `json:"stages,omitempty"`
	Decisions    []json.RawMessage  `json:"decisions,omitempty"`
	Interactions []json.RawMessage  `json:"interactions,omitempty"`
}

func (h *Handler) runtimeSessions(response http.ResponseWriter, request *http.Request) {
	writeJSON(response, http.StatusOK, h.runtimeSessionsSnapshot())
}

func (h *Handler) runtimeSessionsSnapshot() runtimeSessionsResponse {
	var authority *runtimeAuthority
	if inspector, ok := h.generator.(interface {
		RecipeRuntimeDescription(recipe.Task) (modelrecipe.RuntimeDescription, error)
	}); ok {
		if description, err := inspector.RecipeRuntimeDescription(recipe.TaskInference); err == nil &&
			description.Identity.Model.Kind() == artifact.KindModel && description.Identity.Recipe.Kind() == artifact.KindRecipe {
			authority = &runtimeAuthority{
				Model: description.Identity.Model, Recipe: description.Identity.Recipe, Task: description.Task,
				Runtime: description.Identity.Runtime, Placement: description.Identity.Placement,
				Residency: description.Identity.Residency, Stages: len(description.Stages), Evidence: description.Evidence,
			}
			if observer, ok := h.generator.(interface {
				RealizedResidency() recipe.RealizedResidency
			}); ok {
				authority.RealizedResidency = observer.RealizedResidency()
			}
		}
	}
	return runtimeSessionsResponse{
		Session: h.sessions.Snapshot(), Authority: authority, Slots: h.sessionStatus(false), Recent: h.inflight.recent(),
	}
}

func (h *Handler) runtimeActivity(response http.ResponseWriter, request *http.Request) {
	activity, err := h.runtimeActivitySnapshot(request.Context())
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
		return
	}
	writeJSON(response, http.StatusOK, activity)
}

// runtimeActivitySnapshot reads the serving cursor first and the store after,
// outside the publication lock: every record at or before the cursor is
// durable, and a later one the reads also find arrives again as an event the
// client folds in by its ID.
func (h *Handler) runtimeActivitySnapshot(ctx context.Context) (runtimeActivityResponse, error) {
	h.servingEvents.mu.Lock()
	cursor := h.servingEvents.cursor
	h.servingEvents.mu.Unlock()
	store, err := h.browseStore(ctx)
	if errors.Is(err, errBrowseRepositoryUnavailable) {
		return runtimeActivityResponse{
			Cursor: cursor, Limit: h.config.MaxStoredResponses,
			Activity: []servingActivity{}, Operations: h.operations.List(),
		}, nil
	}
	if err != nil {
		return runtimeActivityResponse{}, err
	}
	activity := make([]servingActivity, 0, h.config.MaxStoredResponses)
	page, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}},
		AliasPrefixes: []string{runrecord.ServingAttemptAliasRoot},
		Order:         overgodb.DocumentNewestFirst, MaxResults: h.config.MaxStoredResponses,
	}, runrecord.ParseServingObservation, func(view overgodb.DocumentView, observation runrecord.ServingObservation) error {
		activity = append(activity, servingActivity{ID: view.Content.Descriptor.ID, ServingObservation: observation})
		return nil
	})
	if err != nil {
		return runtimeActivityResponse{}, err
	}
	stages, stagesTruncated, err := projectedDocuments(ctx, store,
		runrecord.StageReceiptMediaType, runrecord.StageReceiptSchema, runrecord.StageReceiptAliasRoot, h.config.MaxStoredResponses)
	if err != nil {
		return runtimeActivityResponse{}, err
	}
	decisions, decisionsTruncated, err := projectedDocuments(ctx, store,
		runrecord.HumanDecisionMediaType, runrecord.HumanDecisionSchema, runrecord.HumanDecisionAliasRoot, h.config.MaxStoredResponses)
	if err != nil {
		return runtimeActivityResponse{}, err
	}
	interactions, interactionsTruncated, err := projectedDocuments(ctx, store,
		runrecord.InteractionMediaType, runrecord.InteractionSchema, runrecord.InteractionResponseAliasRoot, h.config.MaxStoredResponses)
	return runtimeActivityResponse{
		Cursor: cursor, Limit: h.config.MaxStoredResponses,
		Count: len(activity), PublishFail: h.observationErrors.Load(), Activity: activity, Operations: h.operations.List(),
		Stages: stages, Decisions: decisions, Interactions: interactions,
		Truncated: page.Truncated || stagesTruncated || decisionsTruncated || interactionsTruncated,
	}, err
}

func projectedDocuments(
	ctx context.Context,
	store *overgodb.Store,
	mediaType, schema, aliasPrefix string,
	limit int,
) ([]json.RawMessage, bool, error) {
	documents := make([]json.RawMessage, 0, limit)
	page, err := store.VisitDocuments(ctx, overgodb.DocumentQuery{
		Contracts:     []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: mediaType, Schema: schema}},
		AliasPrefixes: []string{aliasPrefix}, Order: overgodb.DocumentNewestFirst, MaxResults: limit,
	}, func(view overgodb.DocumentView) error {
		documents = append(documents, json.RawMessage(view.Content.Data))
		return nil
	})
	return documents, page.Truncated, err
}

func (h *Handler) runtimeActivityStream(response http.ResponseWriter, request *http.Request) {
	events, requests, unsubscribe, err := h.events.subscribe(h.config.MaxStoredResponses)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	defer unsubscribe()
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	// snapshots sends every state a stream shows, at connect and when it fell
	// a queue behind; serving events at or before its cursor are already in it.
	var cursor uint64
	// activity sends the activity snapshot; serving events at or before its
	// cursor are in it.
	activity := func() error {
		snapshot, err := h.runtimeActivitySnapshot(request.Context())
		if err != nil {
			return err
		}
		if err := stream.named("runtime.activity", snapshot); err != nil {
			return err
		}
		cursor = snapshot.Cursor
		return nil
	}
	snapshots := func() error {
		if err := stream.named("runtime.sessions", h.runtimeSessionsSnapshot()); err != nil {
			return err
		}
		if err := activity(); err != nil {
			return err
		}
		if err := stream.named("operation.snapshot", h.operations.List()); err != nil {
			return err
		}
		if err := stream.named("hub.downloads", h.downloads.snapshot()); err != nil {
			return err
		}
		// A change the queue dropped is in no snapshot: the page reads what it holds again.
		return stream.named(hubResync, struct{}{})
	}
	if snapshots() != nil {
		return
	}
	for {
		var event hubEvent
		var open bool
		select {
		case event, open = <-events:
		default:
			// The queue is empty. That the request log changed is said only here, behind every queued event, so it
			// never stands between a stream and an event it was sent.
			select {
			case <-request.Context().Done():
				return
			case <-requests:
				if stream.named(hubRequestsChanged, struct{}{}) != nil {
					return
				}
				continue
			case event, open = <-events:
			}
		}
		if !open {
			return
		}
		switch event.name {
		case hubResync:
			err = snapshots()
		case hubRecordsChanged:
			err = activity()
		case "runtime.serving":
			serving := event.value.(runtimeServingEvent)
			if serving.Cursor <= cursor {
				continue
			}
			cursor, err = serving.Cursor, stream.named(event.name, serving)
		default:
			err = stream.named(event.name, event.value)
		}
		if err != nil {
			return
		}
	}
}
