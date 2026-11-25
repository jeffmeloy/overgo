package server

import (
	"cmp"
	"context"
	"net/http"
	"slices"
	"sync"
	"time"

	"overgo/internal/processmeasure"
)

// requestMonitorCapacity bounds the finished requests the monitor holds, the newest. A request
// still being answered is held until it ends, so the count in flight is never cut short.
const requestMonitorCapacity = 256

// recordedMethods are the methods the monitor records by name. A request may name any token as
// its method, up to the header limit, and the route is recorded before the caller is
// authenticated, so what the ring keeps of each request has to be bounded for the ring to be.
var recordedMethods = []string{http.MethodGet, http.MethodHead, http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete, http.MethodOptions, http.MethodConnect, http.MethodTrace}

// otherMethod stands in the ring for a method the monitor does not record by name.
const otherMethod = "OTHER"

func recordedMethod(method string) string {
	if slices.Contains(recordedMethods, method) {
		return method
	}
	return otherMethod
}

// monitoredRequest is one API request from the route that took it to the status it answered.
type monitoredRequest struct {
	id            uint64
	method, route string
	started       time.Time
	// clock times the request on the counter its prefill, decode and waits are timed on (sinceCounter).
	clock            processmeasure.Stopwatch
	duration         time.Duration
	status           int
	promptTokens     uint64
	cachedTokens     uint64
	completionTokens uint64
	// admission is how long the request waited for a place to run, which is the time the slot
	// before it took to unwind when one was just stopped, and preparation how long its prompt
	// took to prepare (tokenized, or its media projected); each is the sum over the request's
	// own, and neither is the request's generation, which the duration and tokens show.
	admission, preparation time.Duration
	// prefill is how long its prompts took to evaluate, and decode how long its generations ran after that.
	prefill, decode time.Duration
}

// sinceCounter is the time since clock started, on the performance counter a generation's prefill and decode are
// timed on: Go's clock advances in steps of about half a millisecond on Windows, so a request timed on it could read
// shorter than its parts. A counter that cannot be read reads zero.
func sinceCounter(clock processmeasure.Stopwatch) time.Duration {
	var walls processmeasure.Walls
	return time.Duration(walls.Elapsed(clock))
}

// requestMonitor keeps what the server answered, for the Requests tab: the requests in flight and
// the last finished ones, with the tokens a generation made under each. Its zero value is ready.
type requestMonitor struct {
	mu       sync.Mutex
	total    uint64
	active   map[uint64]*monitoredRequest
	finished []*monitoredRequest
	// changed, where set, is told each time the log changes, after the change and outside the lock: a request began,
	// ended, or was credited its tokens. The handler tells every event stream (hubRequestsChanged).
	changed func()
}

// said tells changed, where one is set, that the log changed.
func (m *requestMonitor) said() {
	if m.changed != nil {
		m.changed()
	}
}

// monitoredKey carries a request's record on its context, so generate can add the tokens it made.
type monitoredKey struct{}

// begin records a request in flight and answers its context and the function that ends it, which
// reads the status the route answered from the recorder.
func (m *requestMonitor) begin(request *http.Request, route string) (*http.Request, func(*statusRecorder)) {
	m.mu.Lock()
	m.total++
	record := &monitoredRequest{id: m.total, method: recordedMethod(request.Method), route: route, started: time.Now(), clock: processmeasure.NewStopwatch()}
	if m.active == nil {
		m.active = map[uint64]*monitoredRequest{}
	}
	m.active[record.id] = record
	m.mu.Unlock()
	m.said()
	return request.WithContext(context.WithValue(request.Context(), monitoredKey{}, record)), func(recorder *statusRecorder) {
		m.mu.Lock()
		record.duration = sinceCounter(record.clock)
		record.status = recorder.status
		delete(m.active, record.id)
		m.finished = append(m.finished, record)
		if len(m.finished) > requestMonitorCapacity {
			m.finished = slices.Delete(m.finished, 0, len(m.finished)-requestMonitorCapacity)
		}
		m.mu.Unlock()
		m.said()
	}
}

// addTokens adds what one generation read and made to the request its context belongs to: its
// prompt tokens, the cached ones among them, its output tokens, and its prefill and decode time.
func (m *requestMonitor) addTokens(ctx context.Context, prompt, cached, completion uint64, prefill, decode time.Duration) {
	record, monitored := ctx.Value(monitoredKey{}).(*monitoredRequest)
	if !monitored {
		return
	}
	m.mu.Lock()
	record.promptTokens += prompt
	record.cachedTokens += cached
	record.completionTokens += completion
	record.prefill += prefill
	record.decode += decode
	m.mu.Unlock()
	m.said()
}

// addWaits adds time a request spent before it generated, waiting for a place to run and
// preparing its prompt, to the request its context belongs to.
func (m *requestMonitor) addWaits(ctx context.Context, admission, preparation time.Duration) {
	record, monitored := ctx.Value(monitoredKey{}).(*monitoredRequest)
	if !monitored {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	record.admission += admission
	record.preparation += preparation
}

// requestEntry is a request as the Requests tab reads it: a request in flight has no status, and
// its duration is the time it has run so far.
type requestEntry struct {
	ID               uint64  `json:"id"`
	Method           string  `json:"method"`
	Route            string  `json:"route"`
	Status           int     `json:"status,omitzero"`
	StartedUnixMS    int64   `json:"started_ms"`
	DurationMS       float64 `json:"duration_ms"`
	InFlight         bool    `json:"in_flight,omitzero"`
	PromptTokens     uint64  `json:"prompt_tokens,omitzero"`
	CachedTokens     uint64  `json:"cached_tokens,omitzero"`
	CompletionTokens uint64  `json:"completion_tokens,omitzero"`
	AdmissionMS      float64 `json:"admission_ms,omitzero"`
	PreparationMS    float64 `json:"preparation_ms,omitzero"`
	PrefillMS        float64 `json:"prefill_ms,omitzero"`
	DecodeMS         float64 `json:"decode_ms,omitzero"`
}

type requestLogResponse struct {
	// Total counts every request recorded since the server started; Limit is how many finished ones are held.
	Total    uint64         `json:"total"`
	Limit    int            `json:"limit"`
	Requests []requestEntry `json:"requests"`
}

// snapshot answers the requests in flight and the finished ones held, newest first.
func (m *requestMonitor) snapshot() requestLogResponse {
	m.mu.Lock()
	defer m.mu.Unlock()
	answer := requestLogResponse{Total: m.total, Limit: requestMonitorCapacity, Requests: make([]requestEntry, 0, len(m.active)+len(m.finished))}
	for _, record := range m.finished {
		answer.Requests = append(answer.Requests, entryOf(record, false))
	}
	for _, record := range m.active {
		answer.Requests = append(answer.Requests, entryOf(record, true))
	}
	slices.SortFunc(answer.Requests, func(a, b requestEntry) int { return cmp.Compare(b.ID, a.ID) })
	return answer
}

func entryOf(record *monitoredRequest, inFlight bool) requestEntry {
	ms := func(span time.Duration) float64 { return float64(span) / float64(time.Millisecond) }
	entry := requestEntry{
		ID: record.id, Method: record.method, Route: record.route, StartedUnixMS: record.started.UnixMilli(),
		DurationMS: ms(record.duration), PromptTokens: record.promptTokens, CachedTokens: record.cachedTokens, CompletionTokens: record.completionTokens,
		AdmissionMS: ms(record.admission), PreparationMS: ms(record.preparation), PrefillMS: ms(record.prefill), DecodeMS: ms(record.decode),
	}
	if inFlight {
		entry.InFlight = true
		entry.DurationMS = ms(sinceCounter(record.clock))
	} else {
		entry.Status = record.status
	}
	return entry
}

// requestLog answers GET /requests with the monitor's ring. The route is left out of the ring, so
// the tab's own polling never fills it.
func (h *Handler) requestLog(response http.ResponseWriter, request *http.Request) {
	writeJSON(response, http.StatusOK, h.requests.snapshot())
}
