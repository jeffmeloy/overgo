package main

import (
	"bufio"
	"errors"
	"io"
	"net"
	"net/http"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"overgo/internal/testcheck"
)

// pipeListener hands the server the far ends of the pipes a test dials, so its peers are the test's.
type pipeListener struct {
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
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

// TestServerTimeoutsUseDeclaredPolicy holds the server every mode serves under to the exposure limits the owner
// recorded: a peer that stops in a request's header is dropped when the header limit runs out, one that stops in its
// body fails the handler's read when the request limit does, and a kept-alive peer that sends nothing more is dropped
// when the idle limit does, each on the simulated clock at exactly its limit; and a record that holds a limit that is
// not positive, which would let a lost peer hold a connection for good, or does not read strictly, is refused.
func TestServerTimeoutsUseDeclaredPolicy(t *testing.T) {
	t.Parallel()
	for name, record := range map[string]string{
		"a zero limit":     `{"read_header_seconds": 10, "read_seconds": 0, "idle_seconds": 120}`,
		"a negative limit": `{"read_header_seconds": -1, "read_seconds": 30, "idle_seconds": 120}`,
		"a missing limit":  `{"read_header_seconds": 10, "read_seconds": 30}`,
		"an unknown field": `{"read_header_seconds": 10, "read_seconds": 30, "idle_seconds": 120, "write_seconds": 5}`,
	} {
		if _, err := exposedServer(http.NotFoundHandler(), []byte(record)); err == nil {
			t.Errorf("a record with %s was served under; want it refused", name)
		}
	}
	synctest.Test(t, func(t *testing.T) {
		bodyRead := make(chan time.Time, 1)
		server := testcheck.Must(exposedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				if _, err := io.ReadAll(r.Body); err != nil {
					bodyRead <- time.Now()
				}
				return
			}
			w.WriteHeader(http.StatusNoContent)
		}), exposureRecord))(t)
		if server.ReadHeaderTimeout <= 0 || server.ReadTimeout <= 0 || server.IdleTimeout <= 0 {
			t.Fatalf("the recorded limits are header %s, request %s, idle %s; want each positive", server.ReadHeaderTimeout, server.ReadTimeout, server.IdleTimeout)
		}
		listener := &pipeListener{conns: make(chan net.Conn), closed: make(chan struct{})}
		served := make(chan error, 1)
		go func() { served <- server.Serve(listener) }()
		peer := func(request string) (net.Conn, time.Time) {
			near, far := net.Pipe()
			listener.conns <- far
			start := time.Now()
			_, err := io.WriteString(near, request)
			testcheck.NoError(t, err)
			return near, start
		}
		dropped := func(conn net.Conn) time.Time {
			_, _ = io.Copy(io.Discard, conn)
			return time.Now()
		}

		conn, start := peer("GET / HTTP/1.1\r\nHost: overgo\r\n")
		if waited := dropped(conn).Sub(start); waited != server.ReadHeaderTimeout {
			t.Errorf("a peer that stopped in its header was dropped after %s; want the header limit, %s", waited, server.ReadHeaderTimeout)
		}
		conn, start = peer("POST / HTTP/1.1\r\nHost: overgo\r\nContent-Length: 2\r\n\r\na")
		if waited := (<-bodyRead).Sub(start); waited != server.ReadTimeout {
			t.Errorf("a peer that stopped in its body failed the handler's read after %s; want the request limit, %s", waited, server.ReadTimeout)
		}
		dropped(conn)
		conn, _ = peer("GET / HTTP/1.1\r\nHost: overgo\r\n\r\n")
		response := testcheck.Must(http.ReadResponse(bufio.NewReader(conn), nil))(t)
		if response.StatusCode != http.StatusNoContent {
			t.Errorf("the kept-alive peer's request was answered %s; want %d", response.Status, http.StatusNoContent)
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
}
