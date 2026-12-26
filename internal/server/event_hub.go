package server

import (
	"context"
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
	// subscribers holds each stream by the number its account is read under (heldAccount).
	subscribers map[uint64]*hubSubscriber
	numbered    uint64
	closed      bool
	// sessionsChanged coalesces operation transitions into one sessions
	// snapshot for every stream, taken outside the operation manager's lock.
	sessionsChanged chan struct{}
	stop            chan struct{}
	pumping         sync.WaitGroup
}

func newEventHub() *eventHub {
	return &eventHub{subscribers: map[uint64]*hubSubscriber{}, sessionsChanged: make(chan struct{}, 1), stop: make(chan struct{})}
}

// hubSubscriber is one stream: its queue, the one place that says the request log changed since the stream last said
// so, and its account of what it still owes its reader.
type hubSubscriber struct {
	events   chan hubEvent
	requests chan struct{}
	number   uint64
	account  streamAccount
}

// subscribe admits one stream under limit, which also sizes its queue. The stream owes its reader its first state from
// the moment it is admitted (streamAccount).
func (hub *eventHub) subscribe(limit int) (*hubSubscriber, func(), error) {
	hub.mu.Lock()
	defer hub.mu.Unlock()
	if hub.closed || len(hub.subscribers) >= limit {
		return nil, nil, errEventHubUnavailable
	}
	hub.numbered++
	subscriber := &hubSubscriber{events: make(chan hubEvent, limit), requests: make(chan struct{}, 1), number: hub.numbered}
	subscriber.account.queue()
	hub.subscribers[subscriber.number] = subscriber
	return subscriber, func() {
		hub.mu.Lock()
		defer hub.mu.Unlock()
		if _, found := hub.subscribers[subscriber.number]; found {
			delete(hub.subscribers, subscriber.number)
			close(subscriber.events)
			subscriber.account.end()
		}
	}, nil
}

// heldAccount is the account of the stream numbered number, nil once the stream has ended.
func (hub *eventHub) heldAccount(number uint64) *streamAccount {
	hub.mu.Lock()
	defer hub.mu.Unlock()
	if subscriber, found := hub.subscribers[number]; found {
		return &subscriber.account
	}
	return nil
}

// streamAccount is what one stream owes its reader: every event the hub queued for it (a notice that the request log
// changed and its first state among them) until the stream has handled it, by writing it or passing it over as one its
// reader has already been sent, and the bytes it has written. A reader that compares the bytes it has received with
// the account knows whether the server still has something on its way to it, which nothing the reader does can tell
// it: a browser test's wait read a page idle while its stream's next event was still in the server (2026-12-12).
type streamAccount struct {
	mu              sync.Mutex
	queued, handled uint64
	written         uint64
	ended           bool
	moved           chan struct{}
}

// queue counts one event queued for the stream.
func (account *streamAccount) queue() {
	account.mu.Lock()
	defer account.mu.Unlock()
	account.queued++
}

// handle counts one queued event the stream has handled.
func (account *streamAccount) handle() {
	account.mu.Lock()
	defer account.mu.Unlock()
	account.handled++
	account.move()
}

// end says the stream has ended and owes nothing more.
func (account *streamAccount) end() {
	account.mu.Lock()
	defer account.mu.Unlock()
	account.ended = true
	account.move()
}

// move wakes whoever waits on the account; the caller holds its lock.
func (account *streamAccount) move() {
	if account.moved != nil {
		close(account.moved)
		account.moved = nil
	}
}

// Write counts the bytes the stream writes to its reader.
func (account *streamAccount) Write(data []byte) (int, error) {
	account.mu.Lock()
	defer account.mu.Unlock()
	account.written += uint64(len(data))
	return len(data), nil
}

// settled waits until the stream has handled every event queued for it when asked, or has ended, or the asker has gone
// (ctx), and answers the bytes it has written by then.
func (account *streamAccount) settled(ctx context.Context) uint64 {
	account.mu.Lock()
	defer account.mu.Unlock()
	for owed := account.queued; !account.ended && account.handled < owed && ctx.Err() == nil; {
		if account.moved == nil {
			account.moved = make(chan struct{})
		}
		moved := account.moved
		account.mu.Unlock()
		select {
		case <-moved:
		case <-ctx.Done():
		}
		account.mu.Lock()
	}
	return account.written
}

func (hub *eventHub) publish(name string, value any) {
	if hub == nil {
		return
	}
	hub.mu.Lock()
	defer hub.mu.Unlock()
	event := hubEvent{name, value}
	for _, subscriber := range hub.subscribers {
		// The stream owes this event, or the resync that stands for it, from now: its reader could take it at once.
		subscriber.account.queue()
		select {
		case subscriber.events <- event:
		default:
			// Only this locked publisher writes a queue; its reader drains
			// concurrently, so the clear uses nonblocking receives. What it
			// clears the resync's snapshots show.
		clear:
			for {
				select {
				case <-subscriber.events:
					subscriber.account.handle()
				default:
					subscriber.events <- hubEvent{name: hubResync}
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
	for _, subscriber := range hub.subscribers {
		subscriber.account.queue()
		select {
		case subscriber.requests <- struct{}{}:
		default:
			// The stream holds one notice already, which says this one.
			subscriber.account.handle()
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
func (recorder *statusRecorder) Flush() { _ = recorder.FlushError() }

func (recorder *statusRecorder) FlushError() error {
	return http.NewResponseController(recorder.ResponseWriter).Flush()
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

// close ends every stream's queue and the pump, and refuses new streams. Every call returns once the pump has stopped:
// the first may run as a server's drain begins (Handler.EndHeldStreams) while the handler's Close, which closes the
// sessions the pump reads, calls it again.
func (hub *eventHub) close() {
	if hub == nil {
		return
	}
	hub.mu.Lock()
	if !hub.closed {
		hub.closed = true
		for number, subscriber := range hub.subscribers {
			delete(hub.subscribers, number)
			close(subscriber.events)
			subscriber.account.end()
		}
		close(hub.stop)
	}
	hub.mu.Unlock()
	hub.pumping.Wait()
}
