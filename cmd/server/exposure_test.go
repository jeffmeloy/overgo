package main

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"overgo/internal/apimanifest"
	"overgo/internal/httpstream"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	llamaserver "overgo/internal/server"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// pipeListener hands the server the far ends of the pipes a test dials, so its peers are the test's.
type pipeListener struct {
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
}

func newPipeListener() *pipeListener {
	return &pipeListener{conns: make(chan net.Conn), closed: make(chan struct{})}
}

func (l *pipeListener) Accept() (net.Conn, error) {
	select {
	case conn := <-l.conns:
		return conn, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *pipeListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}

func (l *pipeListener) Addr() net.Addr { return &net.TCPAddr{} }

// dial sends request on a connection of its own to the server listening on l and hands back the test's end.
func (l *pipeListener) dial(t *testing.T, request string) net.Conn {
	t.Helper()
	near, far := net.Pipe()
	l.conns <- far
	_, err := io.WriteString(near, request)
	testcheck.NoError(t, err)
	return near
}

// servedHandler is the handler a served model answers with, under the catalog's inference policy, over generator.
func servedHandler(t *testing.T, generator modelapi.Generator) *llamaserver.Handler {
	t.Helper()
	policy, found, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	if err != nil || !found {
		t.Fatalf("the catalog's inference policy: %v, found %t", err, found)
	}
	return testcheck.Must(llamaserver.New(llamaserver.Config{RuntimePolicy: policy}, generator))(t)
}

// TestServerTimeoutsUseDeclaredPolicy holds the server every mode serves under to the exposure limits the owner
// recorded: a peer that stops in a request's header is dropped when the header limit runs out, one that stops in its
// body is answered when the request limit does, its read failed, and a kept-alive peer that sends nothing more is
// dropped when the idle limit does, each on the simulated clock at exactly its limit; and a record that holds a limit
// that is not positive, which would let a lost peer hold a connection for good, or does not read strictly, is refused.
func TestServerTimeoutsUseDeclaredPolicy(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		handler := servedHandler(t, llamaserver.GenerationRefused{Reason: "this test serves no text"})
		defer func() { testcheck.NoError(t, handler.Close()) }()
		for name, record := range map[string]string{
			"a zero limit":     `{"read_header_seconds": 10, "read_seconds": 0, "idle_seconds": 120}`,
			"a negative limit": `{"read_header_seconds": -1, "read_seconds": 30, "idle_seconds": 120}`,
			"a missing limit":  `{"read_header_seconds": 10, "read_seconds": 30}`,
			"an unknown field": `{"read_header_seconds": 10, "read_seconds": 30, "idle_seconds": 120, "write_seconds": 5}`,
		} {
			if _, err := exposedServer(handler, []byte(record)); err == nil {
				t.Errorf("a record with %s was served under; want it refused", name)
			}
		}
		server := testcheck.Must(exposedServer(handler, exposureRecord))(t)
		if server.ReadHeaderTimeout <= 0 || server.ReadTimeout <= 0 || server.IdleTimeout <= 0 {
			t.Fatalf("the recorded limits are header %s, request %s, idle %s; want each positive", server.ReadHeaderTimeout, server.ReadTimeout, server.IdleTimeout)
		}
		listener := newPipeListener()
		served := make(chan error, 1)
		go func() { served <- server.Serve(listener) }()
		dropped := func(conn net.Conn) time.Time {
			_, _ = io.Copy(io.Discard, conn)
			return time.Now()
		}

		start := time.Now()
		conn := listener.dial(t, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n")
		if waited := dropped(conn).Sub(start); waited != server.ReadHeaderTimeout {
			t.Errorf("a peer that stopped in its header was dropped after %s; want the header limit, %s", waited, server.ReadHeaderTimeout)
		}
		start = time.Now()
		conn = listener.dial(t, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 3\r\n\r\n{")
		time.Sleep(server.ReadTimeout / 2)
		testcheck.Must(io.WriteString(conn, " "))(t)
		response := testcheck.Must(http.ReadResponse(bufio.NewReader(conn), nil))(t)
		if waited := time.Since(start); waited != server.ReadTimeout || response.StatusCode < http.StatusBadRequest {
			t.Errorf("a peer that stopped in its body was answered %s after %s; want a refusal at the request limit, %s", response.Status, waited, server.ReadTimeout)
		}
		dropped(conn)
		conn = listener.dial(t, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
		reader := bufio.NewReader(conn)
		response = testcheck.Must(http.ReadResponse(reader, nil))(t)
		_ = testcheck.Must(io.ReadAll(response.Body))(t)
		if response.StatusCode != http.StatusOK {
			t.Errorf("the kept-alive peer's request was answered %s; want %d", response.Status, http.StatusOK)
		}
		answered := time.Now()
		if waited := dropped(conn).Sub(answered); waited != server.IdleTimeout {
			t.Errorf("a kept-alive peer that sent nothing more was dropped after %s; want the idle limit, %s", waited, server.IdleTimeout)
		}
		testcheck.NoError(t, server.Close())
		if err := <-served; !errors.Is(err, http.ErrServerClosed) {
			t.Errorf("the server ended as %v; want it closed", err)
		}
	})
	for _, major := range []int{1, 2} {
		for _, end := range []string{"stall", "cancel", "release"} {
			t.Run("HTTP"+strconv.Itoa(major)+"/"+end, func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) { checkDuplex(t, major, end) })
			})
		}
	}
}

// Use the real server's connection and stream deadlines with a handler that
// answers before EOF and reports when it has released the unfinished upload.
func checkDuplex(t *testing.T, major int, end string) {
	handler := servedHandler(t, llamaserver.GenerationRefused{Reason: "this test serves no text"})
	defer func() { testcheck.NoError(t, handler.Close()) }()
	server := testcheck.Must(exposedServer(handler, []byte(`{"read_header_seconds":3,"read_seconds":9,"idle_seconds":60}`)))(t)
	server.Protocols = new(http.Protocols)
	server.Protocols.SetHTTP1(major == 1)
	server.Protocols.SetUnencryptedHTTP2(major == 2)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server.BaseContext = func(net.Listener) context.Context { return ctx }
	type result struct {
		bytes int64
		err   error
	}
	done := make(chan result, 1)
	server.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		release, err := httpstream.OpenDuplex(w, r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusNotImplemented)
			return
		}
		w.(http.Flusher).Flush()
		var body io.Reader = r.Body
		if end == "release" {
			body = io.LimitReader(body, 1)
		}
		n, err := io.Copy(io.Discard, body)
		release()
		done <- result{n, err}
	})
	closed := make(chan struct{})
	server.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateClosed {
			close(closed)
		}
	}
	listener := newPipeListener()
	go server.Serve(listener)
	defer func() {
		testcheck.NoError(t, server.Close())
		<-closed
	}()
	transport := &http.Transport{Protocols: server.Protocols, DialContext: func(context.Context, string, string) (net.Conn, error) {
		client, peer := net.Pipe()
		listener.conns <- peer
		return client, nil
	}}
	defer transport.CloseIdleConnections()
	reader, writer := io.Pipe()
	defer writer.Close()
	request := testcheck.Must(http.NewRequestWithContext(t.Context(), http.MethodPost, "http://localhost/", reader))(t)
	response := testcheck.Must(transport.RoundTrip(request))(t)
	defer response.Body.Close()
	if response.ProtoMajor != major || response.StatusCode != http.StatusOK {
		t.Fatalf("got %s %s, want HTTP/%d 200", response.Proto, response.Status, major)
	}
	// Each byte arrives within the limit, the second after the original deadline.
	time.Sleep(server.ReadTimeout * 2 / 3)
	testcheck.Must(io.WriteString(writer, "a"))(t)
	synctest.Wait()
	if end == "stall" {
		time.Sleep(server.ReadTimeout * 2 / 3)
		synctest.Wait()
		select {
		case got := <-done:
			t.Fatalf("active upload ended after %d byte(s): %v", got.bytes, got.err)
		default:
		}
		testcheck.Must(io.WriteString(writer, "b"))(t)
	} else if end == "cancel" {
		cancel()
	}
	start := time.Now()
	got := <-done
	wait := time.Since(start)
	switch end {
	case "stall":
		if wait != server.ReadTimeout || got.bytes != 2 || !errors.Is(got.err, os.ErrDeadlineExceeded) {
			t.Errorf("stalled upload ended after %s, %d bytes: %v; want timeout %s after the second byte", wait, got.bytes, got.err, server.ReadTimeout)
		}
	case "cancel":
		if wait != 0 || got.bytes != 1 || got.err == nil {
			t.Errorf("canceled upload ended after %s, %d bytes: %v; want immediate interruption", wait, got.bytes, got.err)
		}
	case "release":
		if wait != 0 || got.bytes != 1 || got.err != nil {
			t.Errorf("released upload ended after %s, %d bytes: %v; want immediate cleanup", wait, got.bytes, got.err)
		}
	}
}

// heldGenerator holds each generation until the test releases it, so the request that asked for it stays in flight.
type heldGenerator struct {
	started, release chan struct{}
}

// Generate says it has started and, once released, makes its one token.
func (generator heldGenerator) Generate(_ context.Context, _ string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	close(generator.started)
	<-generator.release
	const piece = "drained"
	if options.OnToken != nil {
		if err := options.OnToken(modelapi.TokenEvent{Piece: piece}); err != nil {
			return nil, "", err
		}
	}
	return []tokenizer.TokenID{0}, piece, nil
}

// TestShutdownDrainsRequestsWithAnOpenActivityStream holds the drain of the server every mode serves under (SQA-812)
// to its order, with no request timeout, so the drain has no deadline: a page holds the activity stream open, which
// ends only with the handler, and a generation is in flight. One shutdown ends the stream before anything else moves,
// leaves the generation running and the drain waiting on it alone, and once the generation is released answers it in
// full and returns. The drain had waited on the stream for good, since the handler closes only after it: a served
// model swapped under the model journey's page hung for 36 minutes.
func TestShutdownDrainsRequestsWithAnOpenActivityStream(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		generator := heldGenerator{started: make(chan struct{}), release: make(chan struct{})}
		release := sync.OnceFunc(func() { close(generator.release) })
		handler := servedHandler(t, generator)
		server := testcheck.Must(exposedServer(handler, exposureRecord))(t)
		listener := newPipeListener()
		served := make(chan error, 1)
		go func() { served <- server.Serve(listener) }()
		drained := make(chan error, 1)
		var draining sync.WaitGroup
		// A failed check still unwinds the server: the release answers the generation and the handler's close ends the
		// stream, which is all a drain can wait on, and the test ends after every drain has.
		defer func() {
			release()
			testcheck.NoError(t, handler.Close())
			testcheck.NoError(t, server.Shutdown(context.Background()))
			draining.Wait()
			if err := <-served; !errors.Is(err, http.ErrServerClosed) {
				t.Errorf("the server ended as %v; want it closed", err)
			}
		}()

		stream := testcheck.Must(http.ReadResponse(bufio.NewReader(
			listener.dial(t, "GET /runtime/activity/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")), nil))(t)
		if stream.StatusCode != http.StatusOK || stream.Header.Get(apimanifest.HeldOpenHeader) == "" {
			t.Fatalf("the activity stream answered %s with headers %v; want it held open", stream.Status, stream.Header)
		}
		streamEnded := make(chan error, 1)
		go func() {
			_, err := io.Copy(io.Discard, stream.Body)
			streamEnded <- err
		}()
		body := `{"prompt":"hello","max_tokens":1}`
		generation := listener.dial(t, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "+
			strconv.Itoa(len(body))+"\r\n\r\n"+body)
		type answer struct {
			status int
			body   string
			err    error
		}
		answered := make(chan answer, 1)
		go func() {
			response, err := http.ReadResponse(bufio.NewReader(generation), nil)
			if err != nil {
				answered <- answer{err: err}
				return
			}
			data, err := io.ReadAll(response.Body)
			answered <- answer{response.StatusCode, string(data), err}
		}()
		<-generator.started

		draining.Go(func() { drained <- server.Shutdown(context.Background()) })
		synctest.Wait()
		select {
		case err := <-streamEnded:
			testcheck.NoError(t, err)
		default:
			t.Fatal("once the drain began the activity stream stayed open; want it ended first, since it ends only with the handler, which closes after the drain")
		}
		select {
		case got := <-answered:
			t.Fatalf("the generation was answered %+v before it was released; want it still in flight", got)
		case err := <-drained:
			t.Fatalf("the drain returned %v with a generation in flight; want it waiting on the generation", err)
		default:
		}
		release()
		if got := <-answered; got.err != nil || got.status != http.StatusOK || !strings.Contains(got.body, "drained") {
			t.Errorf("the released generation was answered %+v; want it in full, status %d", got, http.StatusOK)
		}
		testcheck.NoError(t, <-drained)
	})
}
