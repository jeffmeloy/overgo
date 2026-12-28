package server

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// Durable conversations (professional GUI campaign, gui-conversations/
// durable-sessions). A conversation is a chain of stored responses: every
// turn is an interaction record whose parent is the previous turn, so the
// server, not the browser, owns the thread. The routes here list those
// chains as conversations, materialize one chain's messages, label a
// conversation (title, archived) as a new record, and let a page reattach
// to a turn still being generated.

// conversationSummary is one chain as the front page lists it.
type conversationSummary struct {
	Root     string      `json:"root"`
	Latest   string      `json:"latest"`
	Title    string      `json:"title"`
	Turns    int         `json:"turns"`
	Model    artifact.ID `json:"model"`
	Recipe   artifact.ID `json:"recipe"`
	Archived bool        `json:"archived,omitzero"`
}

type conversationListResponse struct {
	Conversations []conversationSummary `json:"conversations"`
	Next          string                `json:"next,omitzero"`
}

type conversationMessagesResponse struct {
	Response          string                     `json:"response"`
	Root              string                     `json:"root"`
	Model             artifact.ID                `json:"model"`
	Recipe            artifact.ID                `json:"recipe"`
	Status            string                     `json:"status"`
	Previous          string                     `json:"previous,omitzero"`
	Failure           string                     `json:"failure,omitzero"`
	Messages          []conversationMessage      `json:"messages"`
	IncompleteDetails *responseIncompleteDetails `json:"incomplete_details,omitempty"`
}

type conversationLabelRequest struct {
	Root     string `json:"root"`
	Title    string `json:"title"`
	Archived bool   `json:"archived"`
}

// conversations lists the store's response chains newest first: a chain
// is reported once, by its latest response, with the title its label holds
// or the first line of its first user message.
func (h *Handler) conversations(response http.ResponseWriter, request *http.Request) {
	if !h.conversationRepository(response, request) {
		return
	}
	values := request.URL.Query()
	search, view := strings.ToLower(strings.TrimSpace(values.Get("q"))), values.Get("view")
	if view != "" && view != "active" && view != "archived" {
		writeInvalidRequest(response, errors.New("conversation view must be active or archived"))
		return
	}
	limit := h.config.MaxStoredResponses
	if value := values.Get("limit"); value != "" {
		parsed, err := strconv.Atoi(value)
		if err != nil || parsed <= 0 || parsed > limit {
			writeInvalidRequest(response, errors.New("conversation limit is outside the configured bound"))
			return
		}
		limit = parsed
	}
	query := overgodb.DocumentQuery{
		Contracts:     []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.InteractionMediaType, Schema: runrecord.InteractionSchema}},
		AliasPrefixes: []string{runrecord.InteractionResponseAliasRoot}, Order: overgodb.DocumentNewestFirst,
	}
	if value := values.Get("cursor"); value != "" {
		var continuation conversationCursor
		data, err := base64.RawURLEncoding.DecodeString(value)
		if err == nil {
			err = json.Unmarshal(data, &continuation)
		}
		if err != nil {
			writeInvalidRequest(response, fmt.Errorf("conversation cursor: %w", err))
			return
		}
		if continuation.Search != search || continuation.View != view {
			writeInvalidRequest(response, errors.New("conversation cursor does not match this search"))
			return
		}
		cursor, err := overgodb.ParseQueryCursor(continuation.Page)
		if err != nil {
			writeInvalidRequest(response, err)
			return
		}
		query.Cursor = &cursor
	}
	// The whole list, every page of it, reads at one head: a turn that
	// commits beside it changes nothing the list sees.
	read, err := h.repository.ReadAtCursor(request.Context(), query.Cursor)
	if err != nil {
		writeReadError(response, err)
		return
	}
	result := conversationListResponse{Conversations: []conversationSummary{}}
	walk := conversationWalk{read: read, held: map[artifact.ID]runrecord.Interaction{}, askers: map[artifact.ID]int{}}
	for {
		query.MaxResults = limit - len(result.Conversations)
		page, err := read.VisitDocuments(request.Context(), query, func(document overgodb.DocumentView) error {
			// An interaction a chain already read is the same canonical
			// document at the same head: it is not decoded again.
			interaction, held := walk.held[document.Content.Descriptor.ID]
			if !held {
				var err error
				if interaction, err = runrecord.ParseInteraction(document.Content.Data); err != nil {
					return err
				}
			}
			leaf, err := walk.pass(request.Context(), interaction)
			if err != nil || !leaf {
				return err
			}
			chain, err := conversationChain(request.Context(), read, interaction, walk.held)
			if err != nil {
				return err
			}
			root := chain[len(chain)-1]
			summary := conversationSummary{Root: root.Response, Latest: interaction.Response, Turns: len(chain), Model: interaction.Model, Recipe: interaction.Recipe}
			label, found, err := conversationLabelCodec().Resolve(request.Context(), read, conversationLabelAliasRoot+root.Response)
			if err != nil {
				return err
			}
			if found {
				summary.Title, summary.Archived = label.Title, label.Archived
			}
			if summary.Title == "" {
				if summary.Title, err = conversationTitle(request.Context(), read, root); err != nil {
					return err
				}
			}
			if (view == "active" && summary.Archived) || (view == "archived" && !summary.Archived) || !strings.Contains(strings.ToLower(summary.Title), search) {
				return nil
			}
			result.Conversations = append(result.Conversations, summary)
			return nil
		})
		if err != nil {
			writeReadError(response, err)
			return
		}
		query.Cursor = page.Next
		if page.Next == nil || len(result.Conversations) == limit {
			break
		}
	}
	if query.Cursor != nil {
		cursor, err := encodeNextCursor(query.Cursor)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		data, err := json.Marshal(conversationCursor{Search: search, View: view, Page: cursor})
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		result.Next = base64.RawURLEncoding.EncodeToString(data)
	}
	writeJSON(response, http.StatusOK, result)
}

// writeReadError answers a read that failed. A view the store no longer
// serves (a cursor's head its chain does not hold at the cursor's sequence,
// or a head further behind than a read reads back) is 410 view_expired: the
// reader recovers by reading again from the top. A cursor of another query
// is a refused request. Anything else is the storage error it is.
func writeReadError(response http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, overgodb.ErrUnknownHead) || errors.Is(err, overgodb.ErrHeadReadExpired):
		writeError(response, http.StatusGone, "view_expired", "This read began too long ago to continue. Read again from the top.")
	case errors.Is(err, overgodb.ErrForeignCursor):
		writeInvalidRequest(response, err)
	default:
		writeGenerationError(response, err)
	}
}

// parsePageCursor parses a page's store cursor: the head its view was
// taken at, that head's sequence and the query it continues. An empty
// cursor asks for a first page.
func parsePageCursor(value string) (*overgodb.QueryCursor, error) {
	if value == "" {
		return nil, nil
	}
	cursor, err := overgodb.ParseQueryCursor(value)
	return &cursor, err
}

// Bind the store continuation to the server-side filters as well.
type conversationCursor struct {
	Search string `json:"q"`
	View   string `json:"view"`
	Page   string `json:"page"`
}

func (h *Handler) conversationRepository(response http.ResponseWriter, request *http.Request) bool {
	if h.repository == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "interaction repository is unavailable")
		return false
	}
	_, ok := h.requireBrowseStore(response, request)
	return ok
}

// conversationTitle derives a title from the chain's first user message, the root's response where it has none.
func conversationTitle(ctx context.Context, reader artifact.Reader, root runrecord.Interaction) (string, error) {
	transcript, err := runrecord.RequireInteractionTranscript(ctx, reader, root.Message)
	if err != nil {
		return "", fmt.Errorf("conversation %s's transcript: %w", root.Response, err)
	}
	for _, message := range transcript.Messages {
		if message.Role == string(modelapi.ChatRoleUser) && strings.TrimSpace(message.Content) != "" {
			for line := range strings.Lines(strings.TrimSpace(message.Content)) {
				return strings.TrimSpace(line), nil
			}
		}
	}
	return root.Response, nil
}

// conversationMessages materializes one chain's visible messages up to the
// named response, the transcript a resumed conversation renders.
func (h *Handler) conversationMessages(response http.ResponseWriter, request *http.Request) {
	if !h.conversationRepository(response, request) {
		return
	}
	responseID := request.URL.Query().Get("response")
	// The in-flight turn is looked at before the view is taken: a turn
	// commits its terminal record before it finishes, so a turn seen
	// finished is read finished, never as the reservation it replaced.
	turn, inflight := h.inflight.lookup(responseID)
	var snapshot responsesResponse
	var failed string
	if inflight {
		_, _, snapshot, failed, _ = turn.snapshot()
	}
	// The alias, the chain, its transcripts and its trace read at one head.
	read := h.repository.ReadAtHead()
	interaction, found, err := runrecord.ResolveInteraction(request.Context(), read, responseID)
	if err != nil {
		writeReadError(response, err)
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "not_found", "conversation not found")
		return
	}
	chain, err := conversationChain(request.Context(), read, interaction, map[artifact.ID]runrecord.Interaction{})
	if err != nil {
		writeReadError(response, err)
		return
	}
	previous := ""
	if len(chain) > 1 {
		previous = chain[1].Response
	}
	messages, err := chainMessages(request.Context(), read, chain)
	if err != nil {
		writeReadError(response, err)
		return
	}
	status, failure := responseTerminal(request.Context(), read, interaction)
	details := responseLimitDetails(interaction.TerminalReason)
	if inflight {
		status, failure = snapshot.Status, failed
		details = snapshot.IncompleteDetails
	}
	writeJSON(response, http.StatusOK, conversationMessagesResponse{
		Status: status, Previous: previous, Failure: failure, Response: responseID, Root: chain[len(chain)-1].Response,
		Model: interaction.Model, Recipe: interaction.Recipe, Messages: messages,
		IncompleteDetails: details,
	})
}

// conversationLabel records a title or an archival for the conversation
// rooted at the named response.
func (h *Handler) conversationLabel(response http.ResponseWriter, request *http.Request) {
	var body conversationLabelRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if !h.conversationRepository(response, request) {
		return
	}
	_, found, err := runrecord.ResolveInteraction(request.Context(), h.repository, body.Root)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "overgodb_error", err.Error())
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "not_found", "conversation not found")
		return
	}
	label, err := publishConversationLabel(context.WithoutCancel(request.Context()), h.repository, conversationLabelRecord{
		Root: body.Root, Title: strings.TrimSpace(body.Title), Archived: body.Archived,
	})
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	writeJSON(response, http.StatusOK, label)
}

// Stored turns retain execution independently of their first HTTP connection.
// This registry owns cancellation and wakes followers; the interaction trace
// owns durable terminal state once an entry is evicted or the server restarts.
type inflightTurn struct {
	mu       sync.Mutex
	sequence uint64
	text     strings.Builder
	done     bool
	failed   string
	final    responsesResponse
	cancel   context.CancelFunc
	notify   chan struct{}
}

type inflightRegistry struct {
	mu       sync.Mutex
	turns    map[string]*inflightTurn
	sequence uint64
	closed   bool
}

// turnProfile is one finished turn's decode rate and tokens per forward.
type turnProfile struct {
	Response           string  `json:"response"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
	TokensPerForward   float64 `json:"tokens_per_forward"`
}

// recent profiles the finished turns the registry holds that generated,
// oldest first.
func (r *inflightRegistry) recent() []turnProfile {
	r.mu.Lock()
	turns := slices.SortedFunc(maps.Values(r.turns), func(a, b *inflightTurn) int { return cmp.Compare(a.sequence, b.sequence) })
	r.mu.Unlock()
	profiles := []turnProfile{}
	for _, turn := range turns {
		if _, done, final, _, _ := turn.snapshot(); done && final.Timings != nil && final.Timings.PredictedN > 0 {
			profiles = append(profiles, turnProfile{Response: final.ID, PredictedPerSecond: final.Timings.PredictedPerSecond, TokensPerForward: final.Timings.TokensPerForward})
		}
	}
	return profiles
}

func (r *inflightRegistry) begin(responseID string, bound int, cancel context.CancelFunc) *inflightTurn {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	if r.turns == nil {
		r.turns = map[string]*inflightTurn{}
	}
	// At the bound, the oldest finished turns leave first.
	if len(r.turns) >= bound {
		ids := slices.SortedFunc(maps.Keys(r.turns), func(a, b string) int { return cmp.Compare(r.turns[a].sequence, r.turns[b].sequence) })
		for _, id := range ids {
			if len(r.turns) < bound {
				break
			}
			if _, done, _, _, _ := r.turns[id].snapshot(); done {
				delete(r.turns, id)
			}
		}
	}
	if len(r.turns) >= bound {
		return nil
	}
	r.sequence++
	turn := &inflightTurn{
		sequence: r.sequence, notify: make(chan struct{}), cancel: cancel,
		final: responsesResponse{ID: responseID, Object: "response", Status: "in_progress"},
	}
	r.turns[responseID] = turn
	return turn
}

func (r *inflightRegistry) busy() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, turn := range r.turns {
		if _, done, _, _, _ := turn.snapshot(); !done {
			return true
		}
	}
	return false
}

func (r *inflightRegistry) lookup(responseID string) (*inflightTurn, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	turn, found := r.turns[responseID]
	return turn, found
}

func (r *inflightRegistry) shutdown() {
	r.mu.Lock()
	r.closed = true
	turns := slices.Collect(maps.Values(r.turns))
	r.mu.Unlock()
	for _, turn := range turns {
		turn.stop()
	}
}

func (turn *inflightTurn) stop() responsesResponse {
	turn.mu.Lock()
	final, cancel := turn.final, turn.cancel
	turn.cancel = nil
	if !turn.done {
		final.Status = "cancelling"
	}
	turn.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	return final
}

func (turn *inflightTurn) append(piece string) {
	turn.mu.Lock()
	if turn.done {
		turn.mu.Unlock()
		return
	}
	turn.text.WriteString(piece)
	notify := turn.notify
	turn.notify = make(chan struct{})
	turn.mu.Unlock()
	close(notify)
}

func (turn *inflightTurn) finish(final responsesResponse, failure string) {
	turn.mu.Lock()
	if turn.done {
		turn.mu.Unlock()
		return
	}
	turn.done, turn.final, turn.failed = true, final, failure
	notify := turn.notify
	turn.mu.Unlock()
	close(notify)
}

// snapshot returns the text so far, terminal state, and a change notification.
func (turn *inflightTurn) snapshot() (string, bool, responsesResponse, string, <-chan struct{}) {
	turn.mu.Lock()
	defer turn.mu.Unlock()
	return turn.text.String(), turn.done, turn.final, turn.failed, turn.notify
}

// conversationCancel is explicit execution cancellation, independent of the
// stream's connection. A repeated request returns the current terminal state.
func (h *Handler) conversationCancel(response http.ResponseWriter, request *http.Request) {
	var body struct {
		Response string `json:"response"`
		Model    string `json:"model"`
	}
	if !h.decodeProtocolJSON(response, request, &body, func() string { return body.Model }) {
		return
	}
	if body.Response == "" || body.Model == "" {
		writeInvalidRequestMessage(response, "response and model are required")
		return
	}
	if turn, found := h.inflight.lookup(body.Response); found {
		writeJSON(response, http.StatusOK, turn.stop())
		return
	}
	_, interaction, found, err := h.loadResponseInteraction(request.Context(), body.Response)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "not_found", "turn not found")
		return
	}
	status, _ := responseTerminal(request.Context(), h.repository, interaction)
	writeJSON(response, http.StatusOK, responsesProgress{ID: body.Response, Object: "response", Status: status, IncompleteDetails: responseLimitDetails(interaction.TerminalReason)})
}

// conversationFollow replays the current turn, then follows it to a confirmed
// terminal event. It never starts a new generation.
func (h *Handler) conversationFollow(response http.ResponseWriter, request *http.Request) {
	if !h.requireModel(response, request.URL.Query().Get("model")) {
		return
	}
	responseID := request.URL.Query().Get("response")
	turn, inflight := h.inflight.lookup(responseID)
	if !inflight {
		_, interaction, found, err := h.loadResponseInteraction(request.Context(), responseID)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		if !found {
			writeError(response, http.StatusNotFound, "not_found", "turn not found")
			return
		}
		transcript, err := runrecord.RequireInteractionTranscript(request.Context(), h.repository, interaction.Message)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		status, failure := responseTerminal(request.Context(), h.repository, interaction)
		flusher, ok := beginSSE(response)
		if !ok {
			return
		}
		stream := newSSEEmitter(request.Context(), response, flusher)
		final := responsesProgress{ID: responseID, Object: "response", Status: status, IncompleteDetails: responseLimitDetails(interaction.TerminalReason)}
		stream.named("response.created", responsesStreamEvent{Type: "response.created", Response: final})
		// Match the live stream. Prior replies and intermediate calls
		// belong to the prompt, and a stopped turn can end in a user message.
		if n := len(transcript.Messages); n > 0 {
			if message := transcript.Messages[n-1]; message.Role == string(modelapi.ChatRoleAssistant) {
				stream.named("response.output_text.delta", responsesStreamEvent{Type: "response.output_text.delta", ResponseID: responseID, Delta: message.Content})
			}
		}
		stream.named("response."+status, responsesStreamEvent{Type: "response." + status, Response: final, Delta: failure})
		return
	}
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	stream.named("response.created", responsesStreamEvent{Type: "response.created", Response: responsesProgress{ID: responseID, Object: "response", Status: "in_progress"}})
	sent := 0
	// The turn is followed while its client is there to read it.
	for stream.open() {
		text, done, final, failed, changed := turn.snapshot()
		if len(text) > sent {
			stream.named("response.output_text.delta", responsesStreamEvent{Type: "response.output_text.delta", ResponseID: responseID, Delta: text[sent:]})
			sent = len(text)
		}
		if done {
			stream.named("response."+final.Status, responsesStreamEvent{Type: "response." + final.Status, Response: final, Delta: failed})
			return
		}
		select {
		case <-changed:
		case <-request.Context().Done():
			return
		}
	}
}

const (
	// conversationLabelMediaType identifies a conversation label document.
	conversationLabelMediaType = "application/vnd.overgo.conversation-label+json"
	// conversationLabelSchema identifies the label contract.
	conversationLabelSchema = "overgo/conversation-label/v1"
	// conversationLabelAliasRoot scopes the current label of a conversation
	// by the response identifier of its root interaction.
	conversationLabelAliasRoot = "conversation/label/"
)

// conversationLabelRecord is the operator-facing state of one conversation:
// a title and whether it is archived. Interactions are append-only
// evidence, so a rename or an archival is a new label document aliased to
// the conversation's root response, never an edit of a record.
type conversationLabelRecord struct {
	Version  uint16      `json:"version"`
	Root     string      `json:"root"`
	Title    string      `json:"title,omitzero"`
	Archived bool        `json:"archived,omitzero"`
	ID       artifact.ID `json:"-"`
}

var conversationLabelCodec = sync.OnceValue(func() artifact.DocumentCodec[conversationLabelRecord] {
	return artifact.JSONDocumentCodec(
		"conversation label", artifact.KindEvidence, conversationLabelMediaType, conversationLabelSchema,
		func(value *conversationLabelRecord) error {
			if value.Version != artifact.InitialDocumentVersion || strings.TrimSpace(value.Root) != value.Root || value.Root == "" ||
				strings.TrimSpace(value.Title) != value.Title {
				return errors.New("conversation label: invalid document")
			}
			return nil
		},
		func(value conversationLabelRecord) artifact.ID { return value.ID },
		func(value *conversationLabelRecord, id artifact.ID) { value.ID = id },
	)
})

// publishConversationLabel commits a label for the conversation rooted at
// the named response and points the conversation's alias at it.
func publishConversationLabel(ctx context.Context, repository artifact.Repository, value conversationLabelRecord) (conversationLabelRecord, error) {
	if ctx == nil || repository == nil {
		return conversationLabelRecord{}, errors.New("conversation label: repository is absent")
	}
	value.Version = artifact.InitialDocumentVersion
	value, err := conversationLabelCodec().New(value)
	if err != nil {
		return conversationLabelRecord{}, err
	}
	current, found, err := conversationLabelCodec().Resolve(ctx, repository, conversationLabelAliasRoot+value.Root)
	if err != nil {
		return conversationLabelRecord{}, err
	}
	if found && current.ID == value.ID {
		return value, nil
	}
	binding := artifact.AliasMove(conversationLabelAliasRoot+value.Root, value.ID, current.ID)
	// A title/archive state may recur. Key the transition by the observed
	// store head so replay of an earlier toggle cannot suppress this write.
	head, _ := repository.Head()
	batch, err := conversationLabelCodec().Batch("conversation-label/"+value.ID.String()+"/"+head.String(), value, nil, []artifact.AliasBinding{binding})
	if err != nil {
		return conversationLabelRecord{}, err
	}
	if _, err := artifact.Publish(ctx, repository, batch); err != nil {
		return conversationLabelRecord{}, err
	}
	return value, nil
}

// conversationWalk is one history listing's walk, newest first, over every
// page it reads at its one head. It reuses the interactions it decodes: a
// document is decoded once however often the walk asks for it, and is held
// only while a later step can still ask. Every reference between turns
// (Parent, Continues) names an older record, so the walk meets a turn
// after every turn that names it and before every turn it names:
//   - a chain reads a leaf's ancestors before the walk reaches them, and
//     holds each until the walk visits it;
//   - a visited turn is asked for again only as a child, by the leaf check
//     of each turn it names, and is held until those checks have asked.
//
// The walk holds no more than the ancestors ahead of it and the turns
// behind it whose named turns lie ahead, however many filtered pages it
// reads.
type conversationWalk struct {
	read artifact.Reader
	held map[artifact.ID]runrecord.Interaction
	// askers counts, for each held turn the walk has passed, the leaf
	// checks still to ask for it.
	askers map[artifact.ID]int
}

// pass visits interaction: it reports whether the interaction is its
// conversation's leaf, then releases what no later step asks for.
func (w *conversationWalk) pass(ctx context.Context, interaction runrecord.Interaction) (bool, error) {
	w.passed(interaction)
	leaf, err := w.leaf(ctx, interaction)
	if err != nil {
		return false, err
	}
	w.asked(interaction.ID, nil)
	return leaf, nil
}

// passed holds an interaction the walk has visited or read as a child, for
// the leaf checks of the turns it names.
func (w *conversationWalk) passed(interaction runrecord.Interaction) {
	w.held[interaction.ID] = interaction
	w.askers[interaction.ID] = len(successorNames(interaction))
}

// asked records that the leaf check of by (a turn it names) has asked for
// id, or none for nil, and releases id once nothing asks for it any more.
func (w *conversationWalk) asked(id artifact.ID, by *artifact.ID) {
	if by != nil {
		w.askers[id]--
	}
	if w.askers[id] <= 0 {
		delete(w.held, id)
		delete(w.askers, id)
	}
}

// successorNames are the distinct turns interaction succeeds: the reply's
// parent and the stopped turn a continuation resumes.
func successorNames(interaction runrecord.Interaction) []artifact.ID {
	var names []artifact.ID
	for _, name := range []artifact.ID{interaction.Parent, interaction.Continues} {
		if name.Valid() && !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	return names
}

// leaf reports whether interaction ends its conversation. Parent membership
// is global, not relative to the current list page. A terminal revision
// also depends on its reservation; only actual active child turns make a
// response cease to be a conversation leaf.
func (w *conversationWalk) leaf(ctx context.Context, interaction runrecord.Interaction) (bool, error) {
	edges, err := w.read.Children(ctx, interaction.ID)
	if err != nil {
		return false, err
	}
	for _, edge := range edges {
		descriptor, found, err := w.read.Artifact(ctx, edge.Child)
		if err != nil {
			return false, err
		}
		if !found || descriptor.MediaType != runrecord.InteractionMediaType || descriptor.Schema != runrecord.InteractionSchema {
			continue
		}
		child, held := w.held[edge.Child]
		if !held {
			// A child the walk did not pass in this request: an earlier
			// request's page, or a turn no alias selects.
			if child, err = runrecord.RequireInteraction(ctx, w.read, edge.Child); err != nil {
				return false, err
			}
			w.passed(child)
		}
		// A continuation succeeds the stopped turn it resumed, as a reply does its parent.
		if child.Parent != interaction.ID && child.Continues != interaction.ID {
			continue
		}
		w.asked(child.ID, &interaction.ID)
		active, found, err := artifact.ResolveAlias(ctx, w.read, child.ResponseAlias())
		if err != nil {
			return false, err
		}
		if found && active == child.ID {
			return false, nil
		}
	}
	return true, nil
}

// conversationChain returns the exact immutable branch, newest first. A
// parent known holds is not read again; a parent it reads joins known.
func conversationChain(ctx context.Context, reader artifact.Reader, latest runrecord.Interaction, known map[artifact.ID]runrecord.Interaction) ([]runrecord.Interaction, error) {
	var chain []runrecord.Interaction
	seen := map[artifact.ID]bool{}
	for current := latest; ; {
		if seen[current.ID] {
			return nil, errors.New("conversation parent chain contains a cycle")
		}
		seen[current.ID] = true
		chain = append(chain, current)
		if !current.Parent.Valid() {
			return chain, nil
		}
		parent, found := known[current.Parent]
		if !found {
			var err error
			parent, err = runrecord.RequireInteraction(ctx, reader, current.Parent)
			if err != nil {
				return nil, err
			}
			known[current.Parent] = parent
		}
		current = parent
	}
}
