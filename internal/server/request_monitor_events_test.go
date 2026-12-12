package server

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheRequestLogSaysWhenItChanges holds the request log to saying each change of it (page-speed/events): a request
// that begins, one credited its tokens and one that ends each tell the log's listener, after the change stands, and a
// handler tells every event stream, where the Requests tab hears it: one notice a stream until the stream sends it,
// kept off the stream's queue and sent behind every queued event. The tab had asked every two seconds whether the
// log had changed.
func TestTheRequestLogSaysWhenItChanges(t *testing.T) {
	t.Parallel()
	var monitor requestMonitor
	var said atomic.Int32
	monitor.changed = func() {
		// The change stands and the log is free as the listener is told: it reads the log from here.
		said.Add(int32(1))
		_ = monitor.snapshot()
	}
	inFlight := func() int {
		count := 0
		for _, entry := range monitor.snapshot().Requests {
			if entry.InFlight {
				count++
			}
		}
		return count
	}
	request, finish := monitor.begin(newMonitoredRequest(t), "/completion")
	if said.Load() != 1 || inFlight() != 1 {
		t.Fatalf("a request that began was said %d times with %d in flight; want once, one in flight", said.Load(), inFlight())
	}
	monitor.addTokens(request.Context(), 4, 0, 2, 0, 0)
	finish(&statusRecorder{status: http.StatusOK})
	if said.Load() != 3 || inFlight() != 0 {
		t.Fatalf("a request credited its tokens and ended was said %d times in all with %d in flight; want three, none in flight", said.Load(), inFlight())
	}

	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	subscriber, unsubscribe, err := handler.events.subscribe(1 << 4)
	testcheck.NoError(t, err)
	events := subscriber.events
	requests := subscriber.requests
	defer unsubscribe()
	serveTestRequest(handler, http.MethodGet, "/v1/models", "")
	if len(requests) != 1 {
		t.Fatalf("a request the handler answered left a stream %d notices that the log changed; want one for its beginning and its end together", len(requests))
	}
	for len(events) > 0 {
		if event := <-events; event.name == hubRequestsChanged {
			t.Fatalf("the notice that the log changed took a place in a stream's queue")
		}
	}

	// A stream whose queue holds one event is held while a turn is served: it is sent the turn, then that the log
	// changed. As a queued event the notice had filled the queue, and the stream was sent every snapshot again.
	serving, _ := servingStreamFixture(t, 1)
	probe := openRuntimeServingProbe(t, serving)
	servingStreamInitial(t, probe)
	servingStreamTurn(t, serving)
	probe.release(t)
	probe.next(t, "runtime.serving", nil)
	probe.release(t)
	probe.next(t, hubRequestsChanged, nil)
}

// newMonitoredRequest is a request for the log to record.
func newMonitoredRequest(t *testing.T) *http.Request {
	t.Helper()
	return testcheck.Must(http.NewRequestWithContext(context.Background(), http.MethodPost, "/completion", nil))(t)
}
