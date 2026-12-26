package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"sync"
	"time"
)

var errRequestTimeoutCause = errors.New("server: request timeout elapsed")

func beginSSE(response http.ResponseWriter) (http.Flusher, bool) {
	flusher, ok := response.(http.Flusher)
	if !ok {
		writeError(response, http.StatusInternalServerError, "server_error", "streaming is unavailable")
		return nil, false
	}
	response.Header().Set("Content-Type", "text/event-stream")
	response.Header().Set("Cache-Control", "no-cache")
	response.Header().Set("X-Accel-Buffering", "no")
	response.WriteHeader(http.StatusOK)
	return flusher, true
}

// interruptResponseWrite interrupts a stalled write when its execution stops.
// The returned function joins the interrupt before the connection can be reused.
func interruptResponseWrite(ctx context.Context, response http.ResponseWriter) func() {
	interrupted := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		_ = http.NewResponseController(response).SetWriteDeadline(time.Now())
		close(interrupted)
	})
	return func() {
		if !stop() {
			<-interrupted
		}
	}
}

// sseEmitter writes a stream's events in order. A stream closes once a write fails, its client gone: every later write
// does nothing. A stream that closed or whose context ended is no longer open, a state its handler stops on (open), not
// a failure to answer, and a producer writing into it, as a generation's token callback, stops on stopped. An event that
// cannot be encoded, as one holding a model's NaN or infinite float, is logged with its name and type and closes the
// stream too.
type sseEmitter struct {
	ctx     context.Context
	writer  io.Writer
	flusher http.Flusher
	// closed is why the stream closed, a write's failure or an event's encoding; none while it is open.
	closed error
}

func newSSEEmitter(ctx context.Context, writer io.Writer, flusher http.Flusher) *sseEmitter {
	return &sseEmitter{ctx: ctx, writer: writer, flusher: flusher}
}

func (stream *sseEmitter) write(value any) { stream.named("", value) }

// named writes value as the event name (none for a data-only event).
func (stream *sseEmitter) named(name string, value any) {
	if stream.closed != nil {
		return
	}
	data, err := json.Marshal(value)
	if err != nil {
		stream.closed = fmt.Errorf("server: the %q event %T cannot be encoded: %w", name, value, err)
		log.Printf("%v; its stream ends", stream.closed)
		return
	}
	var event bytes.Buffer
	if name != "" {
		event.WriteString("event: " + name + "\n")
	}
	event.WriteString("data: ")
	event.Write(data)
	event.WriteString("\n\n")
	stream.send(event.Bytes())
}

// done ends the stream with the [DONE] marker a chat stream closes with.
func (stream *sseEmitter) done() { stream.send([]byte("data: [DONE]\n\n")) }

// ping writes a comment line, which keeps an idle stream's connection alive and carries no event.
func (stream *sseEmitter) ping() { stream.send([]byte(":\n\n")) }

// send writes text and flushes it; a write that fails closes the stream, its client gone (errStreamClosed).
func (stream *sseEmitter) send(text []byte) {
	if stream.closed != nil {
		return
	}
	if _, err := stream.writer.Write(text); err != nil {
		stream.closed = fmt.Errorf("%w: %w", errStreamClosed, err)
		return
	}
	if flusher, ok := stream.flusher.(interface{ FlushError() error }); ok {
		if err := flusher.FlushError(); err != nil {
			stream.closed = fmt.Errorf("%w: %w", errStreamClosed, err)
		}
		return
	}
	stream.flusher.Flush()
}

// open says the stream still writes: no write of it failed, and its context has not ended.
func (stream *sseEmitter) open() bool { return stream.closed == nil && stream.ctx.Err() == nil }

// errStreamClosed is what a producer writing into a stream whose write failed returns (sseEmitter.stopped), so a
// generation whose client is gone stops, and is recorded cancelled as one its client cancelled is (executionOutcome).
var errStreamClosed = fmt.Errorf("server: the stream's client is gone: %w", context.Canceled)

// stopped is what a producer writing into the stream returns: nothing while it is open; why it closed once it did, a
// failed write (errStreamClosed) or an event that did not encode, which fails the generation; and its context's cause
// once that ended.
func (stream *sseEmitter) stopped() error {
	if stream.closed != nil {
		return stream.closed
	}
	return context.Cause(stream.ctx)
}

// synchronizedSSE is a stream two writers share, a generation's events and its heartbeat, one writing at a time.
type synchronizedSSE struct {
	mu     sync.Mutex
	stream *sseEmitter
}

// newSynchronizedSSE is a shared stream over writer, open until a write of it fails: its context never ends.
func newSynchronizedSSE(writer io.Writer, flusher http.Flusher) *synchronizedSSE {
	return &synchronizedSSE{stream: newSSEEmitter(context.Background(), writer, flusher)}
}

// held runs do on the stream with the shared stream's lock held, so one writer writes at a time.
func (shared *synchronizedSSE) held(do func(*sseEmitter)) {
	shared.mu.Lock()
	defer shared.mu.Unlock()
	do(shared.stream)
}

func (shared *synchronizedSSE) write(value any) {
	shared.held(func(stream *sseEmitter) { stream.write(value) })
}

func (shared *synchronizedSSE) ping() { shared.held((*sseEmitter).ping) }

// stopped is what a producer writing into the shared stream returns (sseEmitter.stopped).
func (shared *synchronizedSSE) stopped() (err error) {
	shared.held(func(stream *sseEmitter) { err = stream.stopped() })
	return err
}

func (shared *synchronizedSSE) startHeartbeat(ctx context.Context, interval time.Duration) func() {
	if interval <= 0 {
		return func() {}
	}
	stop := make(chan struct{})
	stopped := make(chan struct{})
	stopHeartbeat := sync.OnceFunc(func() { close(stop) })
	stopAfterContext := context.AfterFunc(ctx, stopHeartbeat)
	go func() {
		defer close(stopped)
		ticker := time.Tick(interval)
		for shared.stopped() == nil {
			select {
			case <-stop:
				return
			case <-ticker:
				shared.ping()
			}
		}
	}()
	return func() {
		stopAfterContext()
		stopHeartbeat()
		<-stopped
	}
}

func writeGenerationError(response http.ResponseWriter, err error) {
	if errors.Is(err, errRequestIDReused) {
		writeError(response, http.StatusConflict, "request_id_reused", err.Error())
		return
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, errRequestTimeoutCause) {
		writeError(response, http.StatusRequestTimeout, "request_cancelled", err.Error())
		return
	}
	if errors.Is(err, errSourceNotStored) {
		writeInvalidRequest(response, err)
		return
	}
	if errors.Is(err, errResidentFit) {
		// A refusal, not a fault: the page keeps a 503's own words.
		writeError(response, http.StatusServiceUnavailable, "insufficient_memory", err.Error())
		return
	}
	writeError(response, http.StatusInternalServerError, "generation_error", err.Error())
}

// writeJSON encodes before the status is sent: an answer that cannot be
// encoded is a server fault naming the cause, never an empty success.
func writeJSON(response http.ResponseWriter, status int, value any) {
	var body bytes.Buffer
	if err := json.NewEncoder(&body).Encode(value); err != nil {
		status = http.StatusInternalServerError
		body.Reset()
		_ = json.NewEncoder(&body).Encode(errorEnvelope("encoding_error", "the response could not be encoded: "+err.Error()))
	}
	response.Header().Set("Content-Type", "application/json")
	response.WriteHeader(status)
	_, _ = response.Write(body.Bytes())
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitzero"`
}

type apiErrorEnvelope struct {
	Error apiError `json:"error"`
}

func errorEnvelope(kind, message string) apiErrorEnvelope {
	return apiErrorEnvelope{Error: apiError{Message: message, Type: kind}}
}

func writeError(response http.ResponseWriter, status int, kind, message string) {
	writeJSON(response, status, errorEnvelope(kind, message))
}
