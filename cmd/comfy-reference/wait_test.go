package main

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// The requests the recorder makes of ComfyUI that the test's ComfyUI counts the first of.
const (
	socketPath     = "/ws"
	historyPath    = "/history/prompt"
	unansweredPath = "/object_info"
)

// TestAWaitOnComfyUIEndsWithItsCaller holds each wait the recorder makes on ComfyUI to its caller and to ComfyUI,
// never a clock: the socket's handshake with a ComfyUI that takes the request and says nothing, the wait for a run's
// events on a socket gone silent, the wait between two readings of a run's history, and a request ComfyUI takes and
// does not answer are each still waiting once ComfyUI holds them, and end with their caller when it is cancelled. A
// recording's minutes of silence are legitimate, so nothing here ends on its own, and the test watches no clock to say
// so: each wait is cancelled at the event that shows it waiting.
func TestAWaitOnComfyUIEndsWithItsCaller(t *testing.T) {
	t.Parallel()
	// A wait is given a part of the run's remaining time to end with its caller, so one that outlives it fails here, on
	// an assertion, before the run's own deadline ends it with no test named.
	patience := t.Context()
	if deadline, bounded := t.Deadline(); bounded {
		var cancel context.CancelFunc
		patience, cancel = context.WithDeadline(patience, time.Now().Add(time.Until(deadline)/16))
		t.Cleanup(cancel)
	}
	// ended runs wait until reached shows it waiting, cancels its caller and holds what it ended with to that end.
	ended := func(t *testing.T, name string, reached <-chan struct{}, wait func(ctx context.Context) error) {
		t.Helper()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		go func() { done <- wait(ctx) }()
		select {
		case <-reached:
		case err := <-done:
			t.Errorf("%s ended on its own, as %v, while its caller waited", name, err)
			return
		case <-patience.Done():
			t.Errorf("%s never came to wait on ComfyUI", name)
			return
		}
		cancel()
		select {
		case err := <-done:
			if !errors.Is(err, context.Canceled) {
				t.Errorf("%s ended with its caller as %v, want the caller's cancellation", name, err)
			}
		case <-patience.Done():
			t.Errorf("%s outlived its cancelled caller", name)
		}
	}
	// comfyUI is a ComfyUI that answers its stats and a run's history, empty, answers the socket's handshake where
	// upgrades and then says nothing on it, and takes every other request without answering until the test ends.
	// took[path] closes at the first request of path it takes.
	comfyUI := func(upgrades bool) (server string, took map[string]<-chan struct{}) {
		took = map[string]<-chan struct{}{}
		take := map[string]func(){}
		for _, path := range []string{socketPath, historyPath, unansweredPath} {
			first := make(chan struct{})
			took[path], take[path] = first, sync.OnceFunc(func() { close(first) })
		}
		release := make(chan struct{})
		comfy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if first, counted := take[r.URL.Path]; counted {
				first()
			}
			switch {
			case r.URL.Path == "/system_stats":
				_, _ = io.WriteString(w, `{"devices":[{"vram_total":100,"vram_free":40}]}`)
			case r.URL.Path == historyPath:
				_, _ = io.WriteString(w, `{}`)
			case r.URL.Path == socketPath && upgrades:
				conn, answer, err := http.NewResponseController(w).Hijack()
				if err != nil {
					t.Errorf("the socket's connection is not the handler's to answer: %v", err)
					return
				}
				defer func() { _ = conn.Close() }()
				sum := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + socketAccept))
				_, _ = answer.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
					base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
				_ = answer.Flush()
				<-release
			default:
				select {
				case <-release:
				case <-r.Context().Done():
				}
			}
		}))
		t.Cleanup(func() {
			close(release)
			comfy.Close()
		})
		return comfy.URL, took
	}
	silent, took := comfyUI(false)
	speaking, _ := comfyUI(true)

	t.Run("the socket's handshake", func(t *testing.T) {
		t.Parallel()
		ended(t, "a handshake ComfyUI does not answer", took[socketPath], func(ctx context.Context) error {
			watch, err := watchProgress(ctx, silent)
			if err == nil {
				watch.close()
			}
			return err
		})
	})
	t.Run("a run's events", func(t *testing.T) {
		t.Parallel()
		var watch *progressWatch
		opened := make(chan struct{})
		ended(t, "a wait for the events of a run on a silent socket", opened, func(ctx context.Context) error {
			var err error
			if watch, err = watchProgress(ctx, speaking); err != nil {
				return err
			}
			close(opened)
			_, _, err = watch.stamps(ctx, "prompt")
			return err
		})
		if t.Failed() {
			return
		}
		// The socket ends with its caller too: closing it waits for nothing.
		closed := make(chan struct{})
		go func() {
			watch.close()
			close(closed)
		}()
		select {
		case <-closed:
		case <-patience.Done():
			t.Error("the socket's reader outlived its cancelled caller")
		}
	})
	t.Run("a run's history", func(t *testing.T) {
		t.Parallel()
		// The readings are an hour apart: the wait between the first and the next is the one that ends.
		r := recorder{server: silent, poll: time.Hour}
		before := testcheck.Must(r.stats(t.Context()))(t)
		ended(t, "a wait for the history of a run that goes on", took[historyPath], func(ctx context.Context) error {
			_, _, err := r.await(ctx, "prompt", before)
			return err
		})
	})
	t.Run("an unanswered request", func(t *testing.T) {
		t.Parallel()
		r := recorder{server: silent}
		ended(t, "a request ComfyUI does not answer", took[unansweredPath], func(ctx context.Context) error {
			var answer map[string]any
			return r.call(ctx, http.MethodGet, unansweredPath, nil, &answer)
		})
	})
}
