package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/url"
	"strconv"

	"overgo/internal/apimanifest"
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
	// AuthorityUnread is why the served inference recipe's description could not be read, which then names no authority.
	AuthorityUnread string           `json:"authority_unread,omitempty"`
	Slots           []slotStatusItem `json:"slots"`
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
	unread := ""
	if h.host.recipeRuntimeDescription != nil {
		description, err := h.host.recipeRuntimeDescription(recipe.TaskInference)
		if err != nil {
			unread = err.Error()
		} else if description.Identity.Model.Kind() == artifact.KindModel && description.Identity.Recipe.Kind() == artifact.KindRecipe {
			authority = &runtimeAuthority{
				Model: description.Identity.Model, Recipe: description.Identity.Recipe, Task: description.Task,
				Runtime: description.Identity.Runtime, Placement: description.Identity.Placement,
				Residency: description.Identity.Residency, Stages: len(description.Stages), Evidence: description.Evidence,
			}
			if h.host.realizedResidency != nil {
				authority.RealizedResidency = h.host.realizedResidency()
			}
		}
	}
	return runtimeSessionsResponse{
		Session: h.sessions.Snapshot(), Authority: authority, AuthorityUnread: unread, Slots: h.sessionStatus(false), Recent: h.inflight.recent(),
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
	activity, activityTruncated, err := servingActivityPage(ctx, store.ReadAtHead(), h.config.MaxStoredResponses)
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
		Truncated: activityTruncated || stagesTruncated || decisionsTruncated || interactionsTruncated,
	}, err
}

// servingActivityPage is the newest serving attempts, up to limit, and
// whether more stand behind them: the observations whose own attempt alias
// (ServingObservation.AttemptAlias) binds them at the read's head, newest
// first. It pages the schema's own positions and resolves each one's alias,
// so a page costs what it reads, not a scan of every alias in the store.
func servingActivityPage(ctx context.Context, read *overgodb.HeadRead, limit int) ([]servingActivity, bool, error) {
	activity := make([]servingActivity, 0, limit)
	truncated := false
	query := overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}},
		Order: overgodb.DocumentNewestFirst,
	}
	visit := func(view overgodb.DocumentView, observation runrecord.ServingObservation) error {
		target, bound, err := read.ResolveAlias(ctx, observation.AttemptAlias())
		if err != nil || !bound || target != view.Content.Descriptor.ID {
			return err
		}
		if len(activity) == limit {
			truncated = true
			return errServingActivityFull
		}
		activity = append(activity, servingActivity{ID: view.Content.Descriptor.ID, ServingObservation: observation})
		return nil
	}
	for {
		// One past the bound shows that more stand behind the page.
		query.MaxResults = limit + 1 - len(activity)
		page, err := overgodb.VisitDecodedDocuments(ctx, read, query, runrecord.ParseServingObservation, visit)
		if errors.Is(err, errServingActivityFull) || err == nil && page.Next == nil {
			return activity, truncated, nil
		}
		if err != nil {
			return nil, false, err
		}
		query.Cursor = page.Next
	}
}

// errServingActivityFull stops the activity's read at the attempt past its bound.
var errServingActivityFull = errors.New("serving activity holds more attempts than its bound")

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

// heldAccountQuery names, on the stream's own address, the stream whose account a reader asks for
// (runtimeActivityAccount).
const heldAccountQuery = "held"

func (h *Handler) runtimeActivityStream(response http.ResponseWriter, request *http.Request) {
	if held := request.URL.Query().Get(heldAccountQuery); held != "" {
		h.runtimeActivityAccount(response, request, held)
		return
	}
	subscriber, unsubscribe, err := h.events.subscribe(h.config.MaxStoredResponses)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	defer unsubscribe()
	response.Header().Set(apimanifest.HeldAccountHeader, "?"+url.Values{heldAccountQuery: {strconv.FormatUint(subscriber.number, 10)}}.Encode())
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), io.MultiWriter(response, &subscriber.account), flusher)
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
		stream.named("runtime.activity", snapshot)
		cursor = snapshot.Cursor
		return nil
	}
	snapshots := func() error {
		stream.named("runtime.sessions", h.runtimeSessionsSnapshot())
		if err := activity(); err != nil {
			return err
		}
		stream.named("operation.snapshot", h.operations.List())
		stream.named("hub.downloads", h.downloads.snapshot())
		// A change the queue dropped is in no snapshot: the page reads what it holds again.
		stream.named(hubResync, struct{}{})
		return nil
	}
	// unread ends the stream on an activity snapshot it cannot read, saying why: the page sees its stream end.
	unread := func(err error) {
		log.Printf("server: the runtime activity stream ends, its snapshot unread: %v", err)
	}
	if err := snapshots(); err != nil {
		unread(err)
		return
	}
	subscriber.account.handle()
	// The stream runs while its client reads it.
	for stream.open() {
		var event hubEvent
		var open bool
		select {
		case event, open = <-subscriber.events:
		default:
			// The queue is empty. That the request log changed is said only here, behind every queued event, so it
			// never stands between a stream and an event it was sent.
			select {
			case <-request.Context().Done():
				return
			case <-subscriber.requests:
				stream.named(hubRequestsChanged, struct{}{})
				subscriber.account.handle()
				continue
			case event, open = <-subscriber.events:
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
			// A serving event at or before the cursor is in what the stream has sent.
			if serving := event.value.(runtimeServingEvent); serving.Cursor > cursor {
				cursor = serving.Cursor
				stream.named(event.name, serving)
			}
		default:
			stream.named(event.name, event.value)
		}
		if err != nil {
			unread(err)
			return
		}
		subscriber.account.handle()
	}
}

// runtimeActivityAccount answers, for the stream the query numbers, the bytes it has written once it has handled every
// event queued for it when asked (streamAccount): a stream that has ended, or never was, has written nothing its reader
// can still wait for. The stream's response names this address (apimanifest.HeldAccountHeader).
func (h *Handler) runtimeActivityAccount(response http.ResponseWriter, request *http.Request, held string) {
	number, err := strconv.ParseUint(held, 10, 64)
	if err != nil {
		writeError(response, http.StatusBadRequest, "invalid_request_error", "held names a stream by its number: "+err.Error())
		return
	}
	// The answer is no subscription: a swap proxy waits for it as for any other.
	response.Header().Del(apimanifest.HeldOpenHeader)
	var written uint64
	if account := h.events.heldAccount(number); account != nil {
		written = account.settled(request.Context())
	}
	writeJSON(response, http.StatusOK, struct {
		Written uint64 `json:"written"`
	}{written})
}
