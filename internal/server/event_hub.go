package server

import (
	"errors"
	"net/http"
	"slices"
	"strings"
	"sync"

	"overgo/internal/operation"
)

// hubResync asks a subscriber that fell a queue behind to take fresh
// snapshots in place of the events it missed.
const hubResync = "resync"

// hubRecordsChanged tells every stream the store gained a record its
// activity snapshot projects (a stage receipt, a decision, an interaction),
// which serving events do not carry; each stream answers with a fresh
// activity snapshot.
const hubRecordsChanged = "runtime.records"

// hubRequestsChanged tells every stream the request log changed: a request began, ended, or was credited the tokens
// it made. The Requests tab reads the log again when it hears one, where it had asked every two seconds whether
// anything had happened (page-speed/events). It says that the log changed and not how, so a stream holds at most one
// unsent, in a place of its own (requestsMoved): as a queued event it took three of a stream's places a request, and
// a stream held for one turn fell a queue behind and was sent every snapshot again in place of the turn.
const hubRequestsChanged = "requests.changed"

var errEventHubUnavailable = errors.New("operation: event subscription unavailable")

// hubEvent is one named event as every runtime stream sends it.
type hubEvent struct {
	name  string
	value any
}

// eventHub fans the workbench's events out to every runtime stream: each
// operation transition, serving publication and download change is published
// once, and each stream reads one bounded queue. A stream a queue behind is
// sent a resync, which it answers with fresh snapshots, so a slow reader
// never loses a transition (a terminal operation state reaches it in the
// snapshot). Its lock is the last any publisher takes, so publishing under
// another owner's lock cannot deadlock.
type eventHub struct {
	mu sync.Mutex
	// subscribers holds each stream's queue, with the one place that says the request log changed since the
	// stream last said so.
	subscribers map[chan hubEvent]chan struct{}
	closed      bool
	// sessionsChanged coalesces operation transitions into one sessions
	// snapshot for every stream, taken outside the operation manager's lock.
	sessionsChanged chan struct{}
	stop            chan struct{}
	pumping         sync.WaitGroup
}

func newEventHub() *eventHub {
	return &eventHub{subscribers: map[chan hubEvent]chan struct{}{}, sessionsChanged: make(chan struct{}, 1), stop: make(chan struct{})}
}

// subscribe admits one stream under limit, which also sizes its queue, and hands it its queue and the place that
// says the request log changed.
func (hub *eventHub) subscribe(limit int) (<-chan hubEvent, <-chan struct{}, func(), error) {
	hub.mu.Lock()
	defer hub.mu.Unlock()
	if hub.closed || len(hub.subscribers) >= limit {
		return nil, nil, nil, errEventHubUnavailable
	}
	events, requests := make(chan hubEvent, limit), make(chan struct{}, 1)
	hub.subscribers[events] = requests
	return events, requests, func() {
		hub.mu.Lock()
		defer hub.mu.Unlock()
		if _, found := hub.subscribers[events]; found {
			delete(hub.subscribers, events)
			close(events)
		}
	}, nil
}

func (hub *eventHub) publish(name string, value any) {
	if hub == nil {
		return
	}
	hub.mu.Lock()
	defer hub.mu.Unlock()
	event := hubEvent{name, value}
	for events := range hub.subscribers {
		select {
		case events <- event:
		default:
			// Only this locked publisher writes a queue; its reader drains
			// concurrently, so the clear uses nonblocking receives.
		clear:
			for {
				select {
				case <-events:
				default:
					events <- hubEvent{name: hubResync}
					break clear
				}
			}
		}
	}
}

// requestsMoved tells every stream the request log changed: one notice a stream until the stream sends it, however
// often the log changes meanwhile, and none of it in the stream's queue.
func (hub *eventHub) requestsMoved() {
	if hub == nil {
		return
	}
	hub.mu.Lock()
	defer hub.mu.Unlock()
	for _, requests := range hub.subscribers {
		select {
		case requests <- struct{}{}:
		default:
		}
	}
}

// observeOperation publishes a transition in the manager's order (it runs
// under the manager's lock) and asks for the sessions it changed.
func (hub *eventHub) observeOperation(event operation.Event) {
	hub.publish("operation", event)
	// A workflow has written its stage receipts by the time it settles.
	if slices.Contains(settledStates, event.Status.State) {
		hub.publish(hubRecordsChanged, nil)
	}
	hub.sessionsMoved()
}

// sessionsMoved asks for one sessions snapshot, coalesced with any pending.
func (hub *eventHub) sessionsMoved() {
	select {
	case hub.sessionsChanged <- struct{}{}:
	default:
	}
}

// settledStates are the operation states that stop its work: blocked on a
// decision, or ended.
var settledStates = []operation.State{operation.StateBlocked, operation.StateCompleted, operation.StateFailed, operation.StateCancelled}

// pump publishes the sessions snapshot once per coalesced run of operation
// transitions, until the hub closes.
func (hub *eventHub) pump(sessions func() runtimeSessionsResponse) {
	hub.pumping.Go(func() {
		for {
			select {
			case <-hub.stop:
				return
			case <-hub.sessionsChanged:
				hub.publish("runtime.sessions", sessions())
			}
		}
	})
}

// workspaceChange names the inventory a call changed ("/agents").
type workspaceChange struct {
	Inventory string `json:"inventory"`
}

// statusRecorder keeps the status a route answered.
type statusRecorder struct {
	http.ResponseWriter
	status int
}

// WriteHeader keeps the status on its way out.
func (recorder *statusRecorder) WriteHeader(status int) {
	recorder.status = status
	recorder.ResponseWriter.WriteHeader(status)
}

// Unwrap hands http.ResponseController the writer underneath.
func (recorder *statusRecorder) Unwrap() http.ResponseWriter { return recorder.ResponseWriter }

// Flush keeps a streamed route streaming: the handlers find the flusher by asserting it on the writer.
func (recorder *statusRecorder) Flush() {
	_ = http.NewResponseController(recorder.ResponseWriter).Flush()
}

// serveInventoryChange serves an inventory route and, when a call other than
// a GET succeeds, tells every workspace which inventory it changed.
func (h *Handler) serveInventoryChange(route routeDescriptor, recorder *statusRecorder, request *http.Request) {
	route.Handler(h, recorder, request)
	if request.Method != http.MethodGet && recorder.status < http.StatusMultipleChoices {
		segment, _, _ := strings.Cut(strings.TrimPrefix(route.Path, "/"), "/")
		h.events.publish("workspace.changed", workspaceChange{Inventory: "/" + segment})
	}
}

// close ends every stream's queue and the pump.
func (hub *eventHub) close() {
	if hub == nil {
		return
	}
	hub.mu.Lock()
	if hub.closed {
		hub.mu.Unlock()
		return
	}
	hub.closed = true
	for events := range hub.subscribers {
		delete(hub.subscribers, events)
		close(events)
	}
	hub.mu.Unlock()
	close(hub.stop)
	hub.pumping.Wait()
}
