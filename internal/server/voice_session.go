package server

import (
	"bufio"
	"context"
	"crypto/rand"
	"errors"
	"net/http"
	"strings"
	"sync"

	"overgo/internal/httpstream"
	"overgo/internal/strictjson"
)

const voiceHeader = "X-Overgo-Voice-Turn"

// One control connection owns a spoken reply through the end of playback.
// A new utterance on the same microphone supersedes even a reply whose
// response ID has not arrived yet. Never reuse its handle after reconnect.
type voiceSessions struct {
	mu     sync.Mutex
	active map[string]*voiceTurn
}

type voiceTurn struct {
	id            string
	ctx           context.Context
	stop          context.CancelFunc
	text, playing bool
}

func (s *voiceSessions) open(session string, turn *voiceTurn, limit int) func() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if old := s.active[session]; old != nil {
		old.stop()
	} else if len(s.active) >= limit {
		return nil
	}
	if s.active == nil {
		s.active = make(map[string]*voiceTurn)
	}
	s.active[session] = turn
	return func() {
		turn.stop()
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.active[session] == turn {
			delete(s.active, session)
		}
	}
}

// A browser closes its SSE subscription on speech. A duplex client may
// instead send the speech boundary as a second NDJSON record. Either EOF
// or a malformed control record also releases the microphone's whole turn.
func (h *Handler) voiceTurn(w http.ResponseWriter, r *http.Request) {
	ctx, stop := context.WithCancel(r.Context())
	defer stop()
	defer context.AfterFunc(h.background, stop)()
	var input struct {
		Session string `json:"session_id"`
	}
	var events *bufio.Scanner
	const maxControl = 1024
	if r.Header.Get("Content-Type") == "application/x-ndjson" {
		r = r.WithContext(ctx)
		release, err := httpstream.OpenDuplex(w, r)
		if err != nil {
			writeError(w, http.StatusNotImplemented, errorCodeUnsupportedOperation, err.Error())
			return
		}
		defer release()
		events = bufio.NewScanner(r.Body)
		events.Buffer(nil, maxControl)
		if !events.Scan() {
			writeInvalidRequest(w, errors.Join(errors.New("expected a voice session"), events.Err()))
			return
		}
		if err := strictjson.DecodeBytes(events.Bytes(), &input); err != nil {
			writeInvalidRequest(w, err)
			return
		}
	} else if !decodeJSONBounded(w, r, &input, maxControl) {
		return
	}
	if strings.TrimSpace(input.Session) == "" {
		writeInvalidRequestMessage(w, "session_id required")
		return
	}
	turn := &voiceTurn{id: rand.Text(), ctx: ctx, stop: stop}
	release := h.voices.open(input.Session, turn, h.config.MaxConcurrent)
	if release == nil {
		writeError(w, http.StatusTooManyRequests, "server_busy", "all voice sessions are busy")
		return
	}
	defer release()
	flusher, ok := beginSSE(w)
	if !ok {
		return
	}
	defer interruptResponseWrite(ctx, w)()
	stream := newSSEEmitter(ctx, w, flusher)
	stream.named("voice.ready", map[string]string{"turn_id": turn.id})
	if !stream.open() {
		return
	}
	if events == nil {
		<-ctx.Done()
		return
	}
	if events.Scan() {
		var event struct {
			Speech bool `json:"speech"`
		}
		if err := strictjson.DecodeBytes(events.Bytes(), &event); err != nil || !event.Speech {
			emitNamedGenerationError(stream.named, "error", errors.Join(errors.New("expected a speech boundary"), err))
		}
	} else if stream.open() {
		if err := events.Err(); err != nil {
			emitNamedGenerationError(stream.named, "error", err)
		}
	}
}

// A single text generation can overlap one speech or combined audio/video
// producer. Refuse excess requests without queueing them behind stale work.
func (s *voiceSessions) join(w http.ResponseWriter, r *http.Request, text bool) (*http.Request, func()) {
	values := r.Header.Values(voiceHeader)
	if len(values) == 0 {
		return r, func() {}
	}
	s.mu.Lock()
	for _, turn := range s.active {
		if len(values) != 1 || turn.id != values[0] || turn.ctx.Err() != nil {
			continue
		}
		if (text && turn.text) || (!text && turn.playing) {
			break
		}
		if text {
			turn.text = true
		} else {
			turn.playing = true
		}
		ctx, cancel := context.WithCancel(r.Context())
		unlink := context.AfterFunc(turn.ctx, cancel)
		s.mu.Unlock()
		return r.WithContext(ctx), func() {
			unlink()
			cancel()
			if !text {
				s.mu.Lock()
				turn.playing = false
				s.mu.Unlock()
			}
		}
	}
	s.mu.Unlock()
	writeError(w, http.StatusConflict, "voice_turn_unavailable", "voice turn ended or already in use")
	return nil, nil
}
