package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// A real store with more leaves than one configured page, duplicate titles,
// a parent chain longer than a page, and an independently identified model.
func conversationHistoryFixture(t testing.TB) (*Handler, string, string) {
	t.Helper()
	store := overgodbtest.Open(t, t.TempDir())
	h := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Stored answer"}}))
	h.config.MaxStoredResponses = 2
	respond := func(input, previous string) string { return storeTurn(t, h, input, previous) }
	root := respond("Older title", "")
	respond("Duplicate", "")
	respond("Duplicate", "")
	respond("Recent title", "")
	latest := root
	for range 4 {
		latest = respond("Next history turn", latest)
	}
	otherRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "history-other-recipe")
	otherModel := testutil.ArtifactID(t, artifact.KindModel, "history-other-model")
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "history/other", Artifacts: []artifact.Descriptor{{ID: otherRecipe}, {ID: otherModel}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := runrecord.PublishInteraction(t.Context(), store, runrecord.Interaction{Response: "resp_other", Recipe: otherRecipe, Model: otherModel, Node: "respond"},
		[]runrecord.InteractionMessage{{Role: "user", Content: "Other model history"}, {Role: "assistant", Content: "An answer from another model"}}, runrecord.OutcomeSucceeded); err != nil {
		t.Fatal(err)
	}
	return h, root, latest
}

// storeTurn stores one turn through /v1/responses, a reply to previous
// when it names one, and returns its response id.
func storeTurn(t testing.TB, h *Handler, input, previous string) string {
	t.Helper()
	body := testcheck.Must(json.Marshal(map[string]any{"input": input, "previous_response_id": previous, "max_output_tokens": 1}))(t)
	response := serveTestRequest(h, http.MethodPost, "/v1/responses", string(body))
	var result responsesResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &result) != nil {
		t.Fatalf("seed response: %d %s", response.Code, response.Body)
	}
	return result.ID
}

// BenchmarkTheHistoryListPage serves one full /interactions page, the
// rail's first read: the handler's default page (the shipped serving
// policy's stored_responses) of conversations, each as long as the
// fixture's longest chain, five turns of a user and an assistant message.
func BenchmarkTheHistoryListPage(b *testing.B) {
	h := newTestHandlerForRepository(b, overgodbtest.Open(b, b.TempDir()), responseRecipeGenerator(b, &fakeGenerator{pieces: []string{"Stored answer"}}))
	for conversation := range h.config.MaxStoredResponses {
		latest := ""
		for range 5 {
			latest = storeTurn(b, h, "Conversation "+strconv.Itoa(conversation), latest)
		}
	}
	b.ReportAllocs()
	for b.Loop() {
		if listed := listedConversations(b, h); len(listed.Conversations) != h.config.MaxStoredResponses {
			b.Fatalf("a page of %d conversations, want %d", len(listed.Conversations), h.config.MaxStoredResponses)
		}
	}
}

// listedConversations reads the first page of /interactions as the page
// reads it; a refusal fails the test with its status and body instead of
// decoding as an empty list.
func listedConversations(t testing.TB, handler http.Handler) conversationListResponse {
	t.Helper()
	response := serveTestRequest(handler, http.MethodGet, "/interactions", "")
	var listed conversationListResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listed) != nil {
		t.Fatalf("/interactions = %d %s", response.Code, response.Body)
	}
	return listed
}

// A stored turn held in generation (the generator's release, never a wait)
// is listed by its reservation, and its final record is still owed: a
// reader then races that commit, as the front-surfaces browser check did
// when it settled on the user row's inspect button, which the page shows
// at response.created. Once the client reads response.completed the final
// record is committed: the next read lists the turn as completed.
func TestAnInteractionIsListedOnceItsResponseCompletes(t *testing.T) {
	t.Parallel()
	generator := &fakeGenerator{pieces: []string{"Held answer"}, started: make(chan struct{}), release: make(chan struct{})}
	handler := newTestHandlerForRepository(t, overgodbtest.Open(t, t.TempDir()), responseRecipeGenerator(t, generator))
	server := httptest.NewServer(handler)
	defer server.Close()
	response := testcheck.Must(http.Post(server.URL+"/v1/responses", "application/json", strings.NewReader(`{"input":"Hold me","stream":true,"store":true,"max_output_tokens":4}`)))(t)
	defer response.Body.Close()
	events := bufio.NewScanner(response.Body)
	readThrough := func(event string) {
		for events.Scan() {
			if events.Text() == "event: "+event {
				return
			}
		}
		t.Fatalf("the stream ended before %s: %d %v", event, response.StatusCode, events.Err())
	}
	readThrough("response.created")
	<-generator.started
	held := listedConversations(t, handler)
	if len(held.Conversations) != 1 {
		t.Fatalf("the held turn's reservation is not listed: %+v", held)
	}
	id := held.Conversations[0].Latest
	var chain conversationMessagesResponse
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+id, "").Body.Bytes(), &chain))
	if chain.Status == "completed" {
		t.Fatalf("the held turn %s reads completed before its final record: %+v", id, chain)
	}
	close(generator.release)
	readThrough("response.completed")
	listed := listedConversations(t, handler)
	if len(listed.Conversations) != 1 || listed.Conversations[0].Latest != id {
		t.Fatalf("after response.completed the list is %+v, want %s", listed, id)
	}
	chain = conversationMessagesResponse{}
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+id, "").Body.Bytes(), &chain))
	if chain.Status != "completed" || len(chain.Messages) != 2 || chain.Messages[1].Content != "Held answer" {
		t.Fatalf("after response.completed the turn reads %+v", chain)
	}
}

// TestTheHistoryListAnswersWhileATurnCommits walks the history list page by
// page, as the rail does, and commits a turn between its pages: a reply to
// the conversation the next page opens with, which makes that conversation's
// listed turn no longer its latest. Every page answers 200, and the walk
// names exactly the conversations committed at its first page's head, each
// as it stood there: none dropped, none half-present. A list begun after
// the reply names it as its conversation's latest turn.
func TestTheHistoryListAnswersWhileATurnCommits(t *testing.T) {
	t.Parallel()
	h, _, _ := conversationHistoryFixture(t)
	page := func(cursor string) conversationListResponse {
		t.Helper()
		response := serveTestRequest(h, http.MethodGet, "/interactions?view=active&cursor="+url.QueryEscape(cursor), "")
		var listed conversationListResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listed) != nil {
			t.Fatalf("/interactions page = %d %s", response.Code, response.Body)
		}
		return listed
	}
	// walk lists every page, running between after the first.
	walk := func(between func(next conversationListResponse)) []conversationSummary {
		t.Helper()
		listed := page("")
		conversations := listed.Conversations
		if listed.Next == "" {
			t.Fatalf("the fixture's list fits one page: %+v", listed)
		}
		between(listed)
		for listed.Next != "" {
			listed = page(listed.Next)
			conversations = append(conversations, listed.Conversations...)
		}
		return conversations
	}
	before := walk(func(conversationListResponse) {})
	if len(before) != 5 {
		t.Fatalf("the fixture lists %d conversations, want 5: %+v", len(before), before)
	}
	var replied conversationSummary
	var reply responsesResponse
	during := walk(func(first conversationListResponse) {
		replied = page(first.Next).Conversations[0]
		body := testcheck.Must(json.Marshal(map[string]any{"input": "A turn beside the list", "previous_response_id": replied.Latest, "max_output_tokens": 1}))(t)
		response := serveTestRequest(h, http.MethodPost, "/v1/responses", string(body))
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &reply) != nil {
			t.Fatalf("the turn beside the list: %d %s", response.Code, response.Body)
		}
	})
	if !slices.Equal(during, before) {
		t.Fatalf("with a turn committed between its pages the list is\n%+v\nwant the conversations at its head\n%+v", during, before)
	}
	after := walk(func(conversationListResponse) {})
	index := slices.IndexFunc(after, func(item conversationSummary) bool { return item.Root == replied.Root })
	if len(after) != 5 || index < 0 || after[index].Latest != reply.ID || after[index].Turns != replied.Turns+1 {
		t.Fatalf("a list begun after the turn is %+v, want %s as the latest of %s", after, reply.ID, replied.Root)
	}
	// served answers a request under ctx.
	served := func(ctx context.Context, path string) *httptest.ResponseRecorder {
		response := httptest.NewRecorder()
		h.ServeHTTP(response, httptest.NewRequestWithContext(ctx, http.MethodGet, path, nil))
		return response
	}
	// A turn that commits after the page takes its read and before the walk
	// uses it changes nothing the page lists: the page is the one at its
	// head, bounded by the configured page and truncated with a cursor.
	head := page("")
	committed := false
	within := served(&commitBeforeTheWalk{Context: t.Context(), commit: func() {
		body := testcheck.Must(json.Marshal(map[string]any{"input": "A turn within the page", "previous_response_id": head.Conversations[0].Latest, "max_output_tokens": 1}))(t)
		if response := serveTestRequest(h, http.MethodPost, "/v1/responses", string(body)); response.Code != http.StatusOK {
			t.Fatalf("the turn within the page: %d %s", response.Code, response.Body)
		}
		committed = true
	}}, "/interactions?view=active&cursor=")
	var listed conversationListResponse
	if within.Code != http.StatusOK || json.Unmarshal(within.Body.Bytes(), &listed) != nil || !committed {
		t.Fatalf("/interactions with a turn committed within it = %d %s (committed %v)", within.Code, within.Body, committed)
	}
	if !slices.Equal(listed.Conversations, head.Conversations) || len(listed.Conversations) != h.config.MaxStoredResponses || listed.Next == "" {
		t.Fatalf("with a turn committed within it the page is %+v, want the page at its head %+v", listed, head)
	}
	if fresh := page(""); fresh.Conversations[0].Root != head.Conversations[0].Root || fresh.Conversations[0].Latest == head.Conversations[0].Latest {
		t.Fatalf("a page begun after the turn is %+v, want %s with a new latest turn", fresh.Conversations, head.Conversations[0].Root)
	}
	// A cursor whose head the store does not hold at its sequence (one minted
	// before cursors named it) is 410 view_expired; a cursor taken under
	// another filter stays a refused request; a read cancelled during its walk
	// lists nothing.
	var stale, storeCursor map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(base64.RawURLEncoding.DecodeString(listed.Next))(t), &stale))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(base64.RawURLEncoding.DecodeString(stale["page"].(string)))(t), &storeCursor))
	delete(storeCursor, "sequence")
	stale["page"] = base64.RawURLEncoding.EncodeToString(testcheck.Must(json.Marshal(storeCursor))(t))
	expired := served(t.Context(), "/interactions?view=active&cursor="+base64.RawURLEncoding.EncodeToString(testcheck.Must(json.Marshal(stale))(t)))
	if expired.Code != http.StatusGone || !strings.Contains(expired.Body.String(), `"type":"view_expired"`) {
		t.Fatalf("an expired cursor = %d %s, want 410 view_expired", expired.Code, expired.Body)
	}
	if refused := served(t.Context(), "/interactions?view=archived&cursor="+url.QueryEscape(listed.Next)); refused.Code != http.StatusBadRequest {
		t.Fatalf("a cursor under another filter = %d %s, want 400", refused.Code, refused.Body)
	}
	// The request is cancelled as the walk begins.
	cancelled, cancel := context.WithCancel(t.Context())
	if response := served(&commitBeforeTheWalk{Context: cancelled, commit: cancel}, "/interactions?view=active&cursor="+url.QueryEscape(listed.Next)); response.Code != http.StatusRequestTimeout {
		t.Fatalf("a page cancelled during its walk = %d %s, want 408", response.Code, response.Body)
	}
}

// TestTheStoredTranscriptReadsAtOneHead reads a conversation's stored
// transcript while a reply to it commits during the read: the transcript
// answers as at its head, its status unchanged, and the next read names the same chain
// unchanged, since the reply is a new response of its own.
func TestTheStoredTranscriptReadsAtOneHead(t *testing.T) {
	t.Parallel()
	h, _, latest := conversationHistoryFixture(t)
	read := func(ctx context.Context) conversationMessagesResponse {
		t.Helper()
		response := httptest.NewRecorder()
		h.ServeHTTP(response, httptest.NewRequestWithContext(ctx, http.MethodGet, "/interactions/messages?response="+url.QueryEscape(latest), nil))
		var messages conversationMessagesResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &messages) != nil {
			t.Fatalf("/interactions/messages = %d %s", response.Code, response.Body)
		}
		return messages
	}
	before := read(t.Context())
	committed := false
	during := read(&commitBeforeTheWalk{Context: t.Context(), commit: func() {
		body := testcheck.Must(json.Marshal(map[string]any{"input": "A reply beside the transcript", "previous_response_id": latest, "max_output_tokens": 1}))(t)
		if response := serveTestRequest(h, http.MethodPost, "/v1/responses", string(body)); response.Code != http.StatusOK {
			t.Fatalf("the reply beside the transcript: %d %s", response.Code, response.Body)
		}
		committed = true
	}})
	if !committed || during.Status != before.Status || during.Root != before.Root || during.Previous != before.Previous || len(during.Messages) != len(before.Messages) {
		t.Fatalf("with a reply committed during the read the transcript is %+v, want %+v", during, before)
	}
	if after := read(t.Context()); after.Root != before.Root || len(after.Messages) != len(before.Messages) {
		t.Fatalf("the transcript read after the reply is %+v, want %+v", after, before)
	}
}

// TestTheStoredTranscriptLooksAtTheTurnBeforeItsView reads a held turn's
// transcript while the turn finishes between the read's two looks: the
// in-flight registry and the store's view. The registry is held while the
// read waits on it; the turn then commits its final record, finishes and
// leaves the registry (as a later turn at the bound evicts it). A read that
// looks at the registry first takes its view after that and answers the
// turn completed; one that took its view first (the old order) answered
// the reservation the final record replaced.
func TestTheStoredTranscriptLooksAtTheTurnBeforeItsView(t *testing.T) {
	t.Parallel()
	generator := &fakeGenerator{pieces: []string{"Held answer"}, started: make(chan struct{}), release: make(chan struct{})}
	handler := newTestHandlerForRepository(t, overgodbtest.Open(t, t.TempDir()), responseRecipeGenerator(t, generator))
	server := httptest.NewServer(handler)
	defer server.Close()
	stream := testcheck.Must(http.Post(server.URL+"/v1/responses", "application/json", strings.NewReader(`{"input":"Hold me","stream":true,"store":true,"max_output_tokens":4}`)))(t)
	defer stream.Body.Close()
	events := bufio.NewScanner(stream.Body)
	readThrough := func(event string) {
		t.Helper()
		for events.Scan() {
			if events.Text() == "event: "+event {
				return
			}
		}
		t.Fatalf("the stream ended before %s: %d %v", event, stream.StatusCode, events.Err())
	}
	readThrough("response.created")
	<-generator.started
	id := listedConversations(t, handler).Conversations[0].Latest
	turn, held := handler.inflight.lookup(id)
	if !held {
		t.Fatalf("the held turn %s is not in flight", id)
	}
	// waiting reports whether the read waits on the registry.
	waiting := func() bool {
		var stacks bytes.Buffer
		testcheck.NoError(t, pprof.Lookup("goroutine").WriteTo(&stacks, 2))
		for goroutine := range strings.SplitSeq(stacks.String(), "\n\n") {
			if strings.Contains(goroutine, ".(*inflightRegistry).lookup") && strings.Contains(goroutine, ".(*Handler).conversationMessages") {
				return true
			}
		}
		return false
	}
	handler.inflight.mu.Lock()
	read := make(chan *httptest.ResponseRecorder)
	go func() { read <- serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+id, "") }()
	for !waiting() {
		runtime.Gosched()
	}
	close(generator.release)
	readThrough("response.completed")
	for {
		_, done, _, _, changed := turn.snapshot()
		if done {
			break
		}
		<-changed
	}
	delete(handler.inflight.turns, id)
	handler.inflight.mu.Unlock()
	answer := <-read
	var chain conversationMessagesResponse
	if answer.Code != http.StatusOK || json.Unmarshal(answer.Body.Bytes(), &chain) != nil {
		t.Fatalf("/interactions/messages = %d %s", answer.Code, answer.Body)
	}
	if chain.Status != "completed" || len(chain.Messages) != 2 || chain.Messages[1].Content != "Held answer" {
		t.Fatalf("a turn that finished while the read waited on the registry reads %+v, want it completed", chain)
	}
}

func TestConversationHistoryPaging(t *testing.T) {
	t.Parallel()
	h, root, latest := conversationHistoryFixture(t)
	list := func(path string) conversationListResponse {
		t.Helper()
		response := serveTestRequest(h, http.MethodGet, path, "")
		var result conversationListResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &result) != nil {
			t.Fatalf("list: %d %s", response.Code, response.Body)
		}
		return result
	}
	first := list("/interactions?view=active")
	if len(first.Conversations) != 2 || first.Next == "" {
		t.Fatalf("first page: %+v", first)
	}
	seen := map[string]bool{}
	page := first
	for {
		for _, item := range page.Conversations {
			if seen[item.Latest] {
				t.Fatalf("duplicate leaf: %s", item.Latest)
			}
			seen[item.Latest] = true
			if item.Latest == latest && (item.Root != root || item.Turns != 5 || item.Title != "Older title") {
				t.Fatalf("page-truncated ancestry: %+v", item)
			}
		}
		if page.Next == "" {
			break
		}
		page = list("/interactions?view=active&cursor=" + url.QueryEscape(page.Next))
	}
	if len(seen) != 5 || !seen[latest] {
		t.Fatalf("history lost leaves: %v", seen)
	}
	if matches := list("/interactions?q=duplicate&view=active"); len(matches.Conversations) != 2 {
		t.Fatalf("duplicate-title search: %+v", matches)
	}
	if empty := list("/interactions?q=absent&view=active"); len(empty.Conversations) != 0 || empty.Next != "" {
		t.Fatalf("empty search: %+v", empty)
	}
	for _, path := range []string{"/interactions?limit=0", "/interactions?view=wrong", "/interactions?cursor=bad", "/interactions?view=active&q=changed&cursor=" + url.QueryEscape(first.Next)} {
		if response := serveTestRequest(h, http.MethodGet, path, ""); response.Code != http.StatusBadRequest {
			t.Errorf("invalid query %s: %d", path, response.Code)
		}
	}
	label := `{"root":"` + root + `","title":"Renamed","archived":true}`
	for range 2 {
		if response := serveTestRequest(h, http.MethodPost, "/interactions/label", label); response.Code != http.StatusOK {
			t.Fatalf("idempotent label: %d %s", response.Code, response.Body)
		}
	}
	archived := list("/interactions?view=archived")
	if len(archived.Conversations) != 1 || archived.Conversations[0].Root != root {
		t.Fatalf("archive: %+v", archived)
	}
	if response := serveTestRequest(h, http.MethodPost, "/interactions/label", `{"root":"`+root+`","title":"Renamed","archived":false}`); response.Code != http.StatusOK {
		t.Fatal(response.Body)
	}
	if restored := list("/interactions?view=active&q=renamed"); len(restored.Conversations) != 1 || restored.Conversations[0].Latest != latest {
		t.Fatalf("restore: %+v", restored)
	}
	for range 2 {
		for _, archived := range []bool{true, false} {
			body := testcheck.Must(json.Marshal(map[string]any{"root": root, "title": "Renamed", "archived": archived}))(t)
			if response := serveTestRequest(h, http.MethodPost, "/interactions/label", string(body)); response.Code != http.StatusOK {
				t.Fatal(response.Body)
			}
			label, found, err := conversationLabelCodec().Resolve(t.Context(), h.repository, conversationLabelAliasRoot+root)
			if err != nil || !found || label.Archived != archived {
				t.Fatalf("repeated archive/restore: %+v %v", label, err)
			}
		}
	}
	for _, id := range []string{latest, "resp_other"} {
		response := serveTestRequest(h, http.MethodGet, "/interactions/messages?response="+id, "")
		var messages conversationMessagesResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &messages) != nil || len(messages.Messages) == 0 || !messages.Model.Valid() || !messages.Recipe.Valid() {
			t.Fatalf("read stored transcript: %d %s", response.Code, response.Body)
		}
		if id == latest && (len(messages.Messages) != 10 || messages.Root != root) {
			t.Fatalf("materialized chain: %+v", messages)
		}
	}
	// A fork from the root shares its ancestors with the long chain. The
	// whole history, every page, lists each leaf once with its own chain.
	fork := storeTurn(t, h, "A fork from the root", root)
	leaves := map[string]conversationSummary{}
	for page := list("/interactions"); ; page = list("/interactions?cursor=" + url.QueryEscape(page.Next)) {
		for _, item := range page.Conversations {
			leaves[item.Latest] = item
		}
		if page.Next == "" {
			break
		}
	}
	if len(leaves) != 6 || leaves[fork].Root != root || leaves[fork].Turns != 2 || leaves[latest].Turns != 5 {
		t.Fatalf("with a fork from the root the history lists %+v", leaves)
	}
	// One request that walks every page (a search nothing matches) loads
	// by id only the ancestors its chains need, each once: the leaf check
	// of a turn asks for a child the walk decoded already, and a chain's
	// ancestor is not decoded again when the walk reaches it.
	interactions := testcheck.Must(h.repository.ReadAtHead().CountDocuments(t.Context(), overgodb.DocumentQuery{
		Contracts:     []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.InteractionMediaType, Schema: runrecord.InteractionSchema}},
		AliasPrefixes: []string{runrecord.InteractionResponseAliasRoot}, Order: overgodb.DocumentNewestFirst,
	}))(t)
	counted := &interactionReadsByID{Context: t.Context()}
	walked := httptest.NewRecorder()
	h.ServeHTTP(walked, httptest.NewRequestWithContext(counted, http.MethodGet, "/interactions?q=absent", nil))
	if walked.Code != http.StatusOK || !strings.Contains(walked.Body.String(), `"conversations":[]`) {
		t.Fatalf("a search nothing matches = %d %s", walked.Code, walked.Body)
	}
	if want := interactions - len(leaves); counted.reads != want {
		t.Fatalf("a walk of the whole history loaded %d interactions by id, want %d: the %d of its %d interactions that are not leaves, each once", counted.reads, want, want, interactions)
	}
}

// interactionReadsByID is a request context that counts the interactions
// a read loads by id (runrecord.RequireInteraction): each such load checks
// its context once, in the codec's Read, before it reads the document.
type interactionReadsByID struct {
	context.Context
	reads int
}

func (c *interactionReadsByID) Err() error {
	callers := make([]uintptr, 8)
	frames := runtime.CallersFrames(callers[:runtime.Callers(2, callers)])
	caller, more := frames.Next()
	if strings.HasPrefix(caller.Function, "overgo/internal/artifact.DocumentCodec[") && strings.HasSuffix(caller.Function, ".Read") {
		for more {
			var frame runtime.Frame
			if frame, more = frames.Next(); frame.Function == "overgo/internal/runrecord.RequireInteraction" {
				c.reads++
				break
			}
		}
	}
	return c.Context.Err()
}

func TestConversationHistoryRefresh(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writer := overgodbtest.Create(t, root)
	generator := responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"External answer"}})
	producer := newTestHandlerForRepository(t, writer, generator)
	reader := overgodbtest.Create(t, root)
	consumer := newTestHandlerForRepository(t, reader, generator)
	response := serveTestRequest(producer, http.MethodPost, "/v1/responses", `{"input":"External conversation","max_output_tokens":1}`)
	var turn responsesResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &turn) != nil {
		t.Fatal(response.Body)
	}
	// The consumer was opened before this turn was committed by another handle.
	response = serveTestRequest(consumer, http.MethodGet, "/interactions/messages?response="+turn.ID, "")
	var transcript conversationMessagesResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &transcript) != nil || len(transcript.Messages) != 2 {
		t.Fatalf("external transcript refresh: %d %s", response.Code, response.Body)
	}
	for _, label := range []struct {
		handler *Handler
		title   string
	}{{producer, "External rename"}, {consumer, "Local rename"}} {
		response = serveTestRequest(label.handler, http.MethodPost, "/interactions/label", `{"root":"`+turn.ID+`","title":"`+label.title+`"}`)
		if response.Code != http.StatusOK {
			t.Fatalf("external label refresh: %d %s", response.Code, response.Body)
		}
	}
	response = serveTestRequest(producer, http.MethodGet, "/interactions?view=active&q=Local", "")
	var listing conversationListResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listing) != nil || len(listing.Conversations) != 1 || listing.Conversations[0].Title != "Local rename" {
		t.Fatalf("external list refresh: %d %s", response.Code, response.Body)
	}
}
