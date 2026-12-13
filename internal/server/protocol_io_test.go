package server

import (
	"context"
	"errors"
	"math"
	"net/http/httptest"
	"strings"
	"syscall"
	"testing"

	"overgo/internal/runrecord"
)

// goneWriter is a client that took bytes writes of a stream and is gone after them.
type goneWriter struct {
	*httptest.ResponseRecorder
	bytes int
}

func (writer *goneWriter) Write(text []byte) (int, error) {
	if writer.bytes -= len(text); writer.bytes < 0 {
		return 0, syscall.EPIPE
	}
	return writer.ResponseRecorder.Write(text)
}

// TestAStreamEndsAtItsFirstFailure holds an event stream to the two ways it ends before its producer does
// (implicit-invariants/census-serving): its writes stop at their source, so a handler stops on the stream's state and
// keeps no branch of its own per write. An event that does not encode (a NaN a model's output carried) ends the stream,
// and the producer's error is that encoding, naming the event and its type, so the attempt is recorded failed; a client
// that is gone ends it too, and the producer's error is that the client is gone, so the attempt is recorded cancelled
// as one the client cancelled is. Nothing is written after either, and a stream whose context ended answers that.
func TestAStreamEndsAtItsFirstFailure(t *testing.T) {
	t.Parallel()
	encoded := httptest.NewRecorder()
	stream := newSSEEmitter(t.Context(), encoded, encoded)
	stream.named("response.output_text.delta", map[string]float64{"logprob": -1})
	if !stream.open() || stream.stopped() != nil {
		t.Fatalf("a stream that wrote its event is closed (%v)", stream.stopped())
	}
	stream.named("response.output_text.delta", map[string]float64{"logprob": math.NaN()})
	stream.write(map[string]string{"after": "the failure"})
	stream.done()
	err := stream.stopped()
	if stream.open() || err == nil || errors.Is(err, context.Canceled) ||
		!strings.Contains(err.Error(), `the "response.output_text.delta" event map[string]float64 cannot be encoded`) {
		t.Fatalf("a stream whose event does not encode stops with %v (open %t), want the encoding named and not a cancellation", err, stream.open())
	}
	if outcome, _ := executionOutcome(err); outcome != runrecord.OutcomeFailed {
		t.Fatalf("an attempt whose event did not encode is recorded %s, want failed", outcome)
	}
	if body := encoded.Body.String(); !strings.Contains(body, `"logprob":-1`) || strings.Contains(body, "after") || strings.Contains(body, "[DONE]") {
		t.Fatalf("the stream wrote %q, want its first event and nothing after the one that did not encode", body)
	}

	gone := &goneWriter{ResponseRecorder: httptest.NewRecorder(), bytes: 64}
	stream = newSSEEmitter(t.Context(), gone, gone)
	stream.write(map[string]string{"text": "taken"})
	stream.write(map[string]string{"text": strings.Repeat("lost ", 32)})
	stream.write(map[string]string{"text": "after"})
	err = stream.stopped()
	if stream.open() || !errors.Is(err, errStreamClosed) || !errors.Is(err, syscall.EPIPE) {
		t.Fatalf("a stream whose client is gone stops with %v (open %t), want the client gone and its write's failure", err, stream.open())
	}
	if outcome, _ := executionOutcome(err); outcome != runrecord.OutcomeCancelled {
		t.Fatalf("an attempt whose client is gone is recorded %s, want cancelled", outcome)
	}
	if body := gone.Body.String(); !strings.Contains(body, "taken") || strings.Contains(body, "after") {
		t.Fatalf("the gone client was written %q, want its first event and nothing after the write that failed", body)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	ended := httptest.NewRecorder()
	stream = newSSEEmitter(ctx, ended, ended)
	if stream.open() || !errors.Is(stream.stopped(), context.Canceled) {
		t.Fatalf("a stream whose context ended is open (%t) and stops with %v, want its context's cause", stream.open(), stream.stopped())
	}
}
