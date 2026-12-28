package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestAgentRecoveryToolProcess is the streaming tool's child process; a
// normal test run does nothing. It prints a first chunk, blocks on the
// test's loopback listener until the test releases it, then prints a second.
func TestAgentRecoveryToolProcess(t *testing.T) {
	// Serial: it is the child process's entry, which returns at once in a normal run.
	separator := slices.Index(os.Args, "--")
	if separator < 0 || separator+1 >= len(os.Args) {
		return
	}
	fmt.Println("first chunk")
	connection, err := net.Dial("tcp", os.Args[separator+1])
	if err != nil {
		os.Exit(1)
	}
	if _, err := connection.Read(make([]byte, 1)); err != nil {
		os.Exit(1)
	}
	fmt.Println("second chunk")
	os.Exit(0)
}

// streamingAgentFixture activates research-agent over the standard store
// tools and tool.stream, an argv tool whose output arrives in two pieces
// around the returned release. The argv program is this test binary, found
// on PATH, so a caller runs serially.
func streamingAgentFixture(t *testing.T, store *overgodb.Store) (agentWorkspaceFixture, func()) {
	t.Helper()
	executable := testcheck.Must(os.Executable())(t)
	t.Setenv("PATH", filepath.Dir(executable)+string(os.PathListSeparator)+os.Getenv("PATH"))
	fixture := newAgentWorkspaceFixture(t, store)
	listener := testcheck.Must(net.Listen("tcp", "127.0.0.1:0"))(t)
	t.Cleanup(func() { _ = listener.Close() })
	release := func() {
		t.Helper()
		connection := testcheck.Must(listener.Accept())(t)
		defer connection.Close()
		if _, err := connection.Write([]byte{1}); err != nil {
			t.Fatal(err)
		}
	}
	manuals := testcheck.Must(agenttool.StandardManuals())(t)
	stream := testcheck.Must(agenttool.NewManual(agenttool.Manual{
		Name: "tool.stream", Description: "Prints its output in two pieces.", Effect: agenttool.EffectInspection,
		Transport: agenttool.Transport{Kind: agenttool.TransportArgv, Program: filepath.Base(executable),
			Args: []string{"-test.run=^TestAgentRecoveryToolProcess$", "--", listener.Addr().String()}},
	}))(t)
	if _, err := agenttool.PublishArgvPolicy(t.Context(), store, []string{filepath.Base(executable)}); err != nil {
		t.Fatal(err)
	}
	if _, err := agenttool.PublishManualCatalog(t.Context(), store, append(manuals, stream)); err != nil && !errors.Is(err, artifact.ErrNoChange) {
		t.Fatal(err)
	}
	definition := agentDefinitionInput{
		Name: "research-agent", Prompt: fixture.prompt, ModelRecipe: fixture.generator.description.Identity.Recipe,
		ToolManuals: []artifact.ID{fixture.manual, stream.ID}, Policies: []artifact.ID{fixture.policy},
	}
	published := serveTestRequest(fixture.handler, http.MethodPost, "/agents/definitions", marshalTestJSON(t, definition))
	var created struct {
		ID artifact.ID `json:"id"`
	}
	if err := json.Unmarshal(published.Body.Bytes(), &created); published.Code != http.StatusCreated || err != nil {
		t.Fatalf("agent publish status=%d body=%s", published.Code, published.Body.String())
	}
	activateAgentFromAPI(t, fixture.handler, created.ID)
	return fixture, release
}

// TestAgentSessionRecoveryAndStreaming: a running tool's output reaches the
// event hub piece by piece before its step returns, the step's result is the
// whole output, and the session's thread lists the step beside its turns.
func TestAgentSessionRecoveryAndStreaming(t *testing.T) {
	// Serial: the fixture sets PATH.
	store := overgodbtest.Open(t, t.TempDir())
	fixture, release := streamingAgentFixture(t, store)
	subscriber, unsubscribe, err := fixture.handler.events.subscribe(64)
	testcheck.NoError(t, err)
	events := subscriber.events
	defer unsubscribe()
	stepped := make(chan string, 1)
	go func() {
		step := serveTestRequest(fixture.handler, http.MethodPost, "/agents/step", `{"agent":"research-agent","session":"live","tool":"tool.stream"}`)
		stepped <- fmt.Sprint(step.Code, " ", step.Body.String())
	}()
	var streamed []agentOutputEvent
	next := func() agentOutputEvent {
		t.Helper()
		for {
			select {
			case event := <-events:
				if output, ok := event.value.(agentOutputEvent); ok {
					return output
				}
			case <-t.Context().Done():
				t.Fatal("no output reached the hub")
			}
		}
	}
	streamed = append(streamed, next())
	select {
	case result := <-stepped:
		t.Fatalf("the step returned before its output finished: %s", result)
	default:
	}
	if streamed[0].Session != "research-agent:live" || streamed[0].Text != "first chunk\n" {
		t.Fatalf("first piece = %+v", streamed[0])
	}
	release()
	streamed = append(streamed, next())
	if streamed[1].Text != "second chunk\n" || streamed[1].Sequence <= streamed[0].Sequence {
		t.Fatalf("second piece = %+v after %+v", streamed[1], streamed[0])
	}
	if result := <-stepped; !strings.HasPrefix(result, "200 ") || !strings.Contains(result, `"result":"first chunk\nsecond chunk"`) {
		t.Fatalf("step = %s", result)
	}
	read := serveTestRequest(fixture.handler, http.MethodGet, "/agents/thread?agent=research-agent&session=live", "")
	var thread agentThreadResponse
	if err := json.Unmarshal(read.Body.Bytes(), &thread); err != nil || len(thread.Entries) != 1 || thread.Entries[0].Tool != "tool.stream" {
		t.Fatalf("thread = %+v, %v", thread, err)
	}
}

// TestAgentThreadSurvivesRestart: a session's answered chat turns are kept
// beside its tool steps, and a restarted server reads the session's thread
// back in order, its step count resumed; a session whose name extends this
// one's stays out of it.
func TestAgentThreadSurvivesRestart(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	first := newAgentWorkspaceFixture(t, store)
	activateAgentFromAPI(t, first.handler, publishAgentFromAPI(t, first))
	chat := func(fixture agentWorkspaceFixture, session string, messages ...string) {
		t.Helper()
		turns := make([]map[string]string, len(messages))
		for index, message := range messages {
			turns[index] = map[string]string{"role": "user", "content": message}
		}
		body := testcheck.Must(json.Marshal(map[string]any{"agent": "research-agent", "session": session, "messages": turns}))(t)
		if answered := serveTestRequest(fixture.handler, http.MethodPost, "/agents/chat", string(body)); answered.Code != http.StatusOK || !strings.Contains(answered.Body.String(), `"choices"`) {
			t.Fatalf("agent chat status=%d body=%s", answered.Code, answered.Body.String())
		}
	}
	// Sessions whose names extend s1's are stored before and between its entries.
	chat(first, "s1-2", "an older session")
	chat(first, "s1", "hello")
	chat(first, "s1-3", "a session between")
	if step := serveTestRequest(first.handler, http.MethodPost, "/agents/step", `{"agent":"research-agent","session":"s1","tool":"store.head"}`); step.Code != http.StatusOK || !strings.Contains(step.Body.String(), `"steps":1`) {
		t.Fatalf("step status=%d body=%s", step.Code, step.Body.String())
	}
	chat(first, "s1", "hello", "again")
	chat(first, "s1-2", "another session")
	testcheck.NoError(t, first.handler.Close())

	// A restarted server over the same store reads the thread back, bounded by its own entries alone.
	second := newAgentWorkspaceFixture(t, store)
	read := func(bound int) agentThreadResponse {
		t.Helper()
		second.handler.config.MaxStoredResponses = bound
		read := serveTestRequest(second.handler, http.MethodGet, "/agents/thread?agent=research-agent&session=s1", "")
		var thread agentThreadResponse
		if err := json.Unmarshal(read.Body.Bytes(), &thread); read.Code != http.StatusOK || err != nil {
			t.Fatalf("thread status=%d body=%s", read.Code, read.Body.String())
		}
		kinds := make([]string, len(thread.Entries))
		for index, entry := range thread.Entries {
			kinds[index] = entry.Kind
		}
		if want := strings.Join([]string{"turn", "step", "turn"}[:min(bound, 3)], ","); strings.Join(kinds, ",") != want || thread.Session != "research-agent:s1" {
			t.Fatalf("bound %d: thread = %+v, want %s", bound, thread, want)
		}
		return thread
	}
	if overflow := read(2); !overflow.Truncated || overflow.Steps != 1 {
		t.Fatalf("a thread past its bound = %+v, want truncated", overflow)
	}
	thread := read(3)
	if thread.Truncated || thread.Steps != 1 {
		t.Fatalf("a thread at its bound = %+v", thread)
	}
	if thread.Entries[0].User != "hello" || thread.Entries[0].Assistant == "" || thread.Entries[2].User != "again" ||
		thread.Entries[1].Tool != "store.head" || thread.Entries[1].Result == "" || thread.Entries[1].Error {
		t.Fatalf("thread entries = %+v", thread.Entries)
	}
	if step := serveTestRequest(second.handler, http.MethodPost, "/agents/step", `{"agent":"research-agent","session":"s1","tool":"store.head"}`); step.Code != http.StatusOK || !strings.Contains(step.Body.String(), `"steps":2`) {
		t.Fatalf("resumed step status=%d body=%s", step.Code, step.Body.String())
	}
}

// commitBeforeTheWalk is a request context that commits a turn the first
// time a store read checks it: a read checks it before each lookup it
// serves, so the turn lands after the handler takes its read and before the
// walk uses it. Checks made outside a read (a route's store guard among
// them) commit nothing.
type commitBeforeTheWalk struct {
	context.Context
	once   sync.Once
	commit func()
}

func (c *commitBeforeTheWalk) Err() error {
	callers := make([]uintptr, 8)
	frames := runtime.CallersFrames(callers[:runtime.Callers(2, callers)])
	for frame, more := frames.Next(); ; frame, more = frames.Next() {
		if strings.HasPrefix(frame.Function, "overgo/internal/overgodb.(*HeadRead).") {
			c.once.Do(c.commit)
			break
		}
		if !more {
			break
		}
	}
	return c.Context.Err()
}

// TestTheAgentThreadAnswersWhileATurnCommits reads a session's thread while
// a turn of the same session commits between the handler taking its read
// and the walk using it: the thread answers 200 with the entries committed
// at its head, the turn neither refused nor half-present, and a read begun
// after the turn names it.
func TestTheAgentThreadAnswersWhileATurnCommits(t *testing.T) {
	t.Parallel()
	fixture := newAgentWorkspaceFixture(t, overgodbtest.Open(t, t.TempDir()))
	activateAgentFromAPI(t, fixture.handler, publishAgentFromAPI(t, fixture))
	chat := func(message string) {
		t.Helper()
		body := testcheck.Must(json.Marshal(map[string]any{"agent": "research-agent", "session": "s1", "messages": []map[string]string{{"role": "user", "content": message}}}))(t)
		if answered := serveTestRequest(fixture.handler, http.MethodPost, "/agents/chat", string(body)); answered.Code != http.StatusOK {
			t.Fatalf("agent chat status=%d body=%s", answered.Code, answered.Body.String())
		}
	}
	read := func(ctx context.Context) []string {
		t.Helper()
		request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/agents/thread?agent=research-agent&session=s1", nil)
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, request)
		var thread agentThreadResponse
		if err := json.Unmarshal(response.Body.Bytes(), &thread); response.Code != http.StatusOK || err != nil {
			t.Fatalf("/agents/thread status=%d body=%s", response.Code, response.Body.String())
		}
		users := make([]string, len(thread.Entries))
		for index, entry := range thread.Entries {
			users[index] = entry.User
		}
		return users
	}
	chat("hello")
	committed := false
	during := read(&commitBeforeTheWalk{Context: t.Context(), commit: func() { chat("beside the read"); committed = true }})
	if !committed {
		t.Fatal("no turn committed during the thread's read")
	}
	if !slices.Equal(during, []string{"hello"}) {
		t.Fatalf("with a turn committed during its walk the thread is %q, want the entries at its head [hello]", during)
	}
	if after := read(t.Context()); !slices.Equal(after, []string{"hello", "beside the read"}) {
		t.Fatalf("a thread read after the turn is %q, want [hello beside the read]", after)
	}
}

// BenchmarkTheAgentThreadPage serves one /agents/thread read of a session
// holding its bound of turns (the shipped serving policy's
// stored_responses), each a user and an assistant message.
func BenchmarkTheAgentThreadPage(b *testing.B) {
	h := newTestHandlerForRepository(b, overgodbtest.Open(b, b.TempDir()), responseRecipeGenerator(b, &fakeGenerator{}))
	sessionID := agentSessionID("research-agent", "s1")
	var parent artifact.ID
	for turn := range h.config.MaxStoredResponses {
		said := "turn " + strconv.Itoa(turn)
		id := sessionID + "-turn-" + strconv.Itoa(turn+1)
		messages := []modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: said}, {Role: modelapi.ChatRoleAssistant, Content: "answer to " + said}}
		testcheck.NoError(b, h.publishResponseInteraction(b.Context(), id, parent, messages, runrecord.OutcomeSucceeded, "", turnRecord{}))
		entry, found, err := runrecord.ResolveInteraction(b.Context(), h.repository, id)
		if err != nil || !found {
			b.Fatalf("turn %d missing: %v", turn, err)
		}
		parent = entry.ID
	}
	b.ReportAllocs()
	for b.Loop() {
		response := serveTestRequest(h, http.MethodGet, "/agents/thread?agent=research-agent&session=s1", "")
		var thread agentThreadResponse
		if err := json.Unmarshal(response.Body.Bytes(), &thread); response.Code != http.StatusOK || err != nil || len(thread.Entries) != h.config.MaxStoredResponses {
			b.Fatalf("/agents/thread status=%d entries=%d err=%v", response.Code, len(thread.Entries), err)
		}
	}
}

func TestAgentTurnOutlivesItsRequest(t *testing.T) {
	t.Parallel()
	for _, status := range []string{"completed", "cancelled"} {
		t.Run(status, func(t *testing.T) {
			f := newAgentWorkspaceFixture(t, overgodbtest.Open(t, t.TempDir()))
			activateAgentFromAPI(t, f.handler, publishAgentFromAPI(t, f))
			g := f.generator
			g.started, g.release = make(chan struct{}), make(chan struct{})
			release := sync.OnceFunc(func() { close(g.release) })
			defer release()
			calls := scriptAgentCall(t, f, modelapi.ChatToolCall{ID: "read", Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "store.head", Arguments: "{}"}})
			const body = `{"agent":"research-agent","session":"durable","messages":[{"role":"user","content":"prior"},{"role":"assistant","content":"previous reply"},{"role":"user","content":"inspect"}]}`
			ctx, disconnect := context.WithCancel(t.Context())
			defer disconnect()
			done := make(chan struct{})
			go func() {
				defer close(done)
				f.handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequestWithContext(ctx, http.MethodPost, "/agents/chat", strings.NewReader(body)))
			}()
			select {
			case <-g.started:
			case <-done:
				t.Fatal("agent never started")
			case <-t.Context().Done():
				t.Fatal("no generation")
			}
			disconnect()
			const id = "research-agent:durable-turn-1"
			read := serveTestRequest(f.handler, http.MethodGet, "/agents/thread?agent=research-agent&session=durable", "")
			if !strings.Contains(read.Body.String(), `"running":"`+id+`"`) {
				t.Errorf("lost running turn: %s", read.Body)
			}
			if status == "cancelled" {
				res := serveTestRequest(f.handler, http.MethodPost, "/interactions/cancel", `{"model":"test-model","response":"`+id+`"}`)
				if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "cancelling") {
					release()
					t.Errorf("cancel: %d %s", res.Code, res.Body)
				}
			} else {
				if res := serveTestRequest(f.handler, http.MethodPost, "/agents/chat", body); res.Code == http.StatusOK {
					t.Error("overlapping turn admitted")
				}
				release()
			}
			<-done
			check := func(h *Handler) {
				follow := serveTestRequest(h, http.MethodGet, "/interactions/follow?response="+id, "")
				if follow.Code != http.StatusOK || !strings.Contains(follow.Body.String(), "event: response."+status) || strings.Contains(follow.Body.String(), "answered") != (status == "completed") || strings.Contains(follow.Body.String(), "previous reply") {
					t.Fatalf("follow: %d %s", follow.Code, follow.Body)
				}
			}
			check(f.handler)
			testcheck.NoError(t, f.handler.Close())
			check(newAgentWorkspaceFixture(t, f.store).handler)
			if status == "completed" && calls() != 2 || status == "cancelled" && calls() != 0 {
				t.Fatalf("generated %d times", calls())
			}
		})
	}
}
