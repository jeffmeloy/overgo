package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image/color"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/discovery"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type avatarEvent struct {
	Turn  artifact.ID `json:"turn_id"`
	Index int
	Start int    `json:"sample_start"`
	End   int    `json:"sample_end"`
	RGB   []byte `json:"rgb24"`
	Audio []byte `json:"pcm_f32le"`
}

// Save two full decoder windows and a one-sample tail. A borrowed frame is
// overwritten on every callback, as it is by RealitaVideoDecoder.
func TestAvatarStreamTimeline(t *testing.T) {
	// Serial: AllocsPerRun measures process-wide allocation counts.
	h, id := videoOutputFixture(t, media.MP4MediaType, []byte("offline"))
	request := func(body string) *http.Request {
		r := httptest.NewRequest(http.MethodPost, "/v1/videos/generations", strings.NewReader(body))
		r.Header.Set("Accept", "text/event-stream")
		return r
	}
	unsupported := httptest.NewRecorder()
	h.ServeHTTP(unsupported, request(`{"model":"`+id.String()+`","prompt":"Speaks."}`))
	requireStatus(t, unsupported, http.StatusNotImplemented)

	const rate, fps, side, frames = 44100, 24, 32, 35
	const samples = (frames-1)*rate/fps + 1
	portrait := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, side, side, color.RGBA{R: 75, A: 255}))
	pcm := make([]float32, 2*samples)
	for i := range samples {
		pcm[i*2] = float32(i%89) / 128
		pcm[i*2+1] = float32(-(i % 107)) / 128
	}
	wav := testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t)
	binary.LittleEndian.PutUint16(wav[22:], 2)
	binary.LittleEndian.PutUint32(wav[28:], rate*4)
	binary.LittleEndian.PutUint16(wav[32:], 4)
	line := shotAttachment(t, h, media.WAVMediaType, wav)
	body := fmt.Sprintf(`{"model":%q,"session_id":"reader","reference_1":%q,"driving_audio":%q,"prompt":"A portrait.","motion":"Speaks.","width":32,"height":32,"seed":17}`, id, portrait, line)
	c := &h.config.Workflows.(*nativeMediaWorkspace).capabilities[0]
	bindAvatarFixture(t, h, c)
	for _, bad := range []string{strings.Replace(body, portrait.String(), line.String(), 1), strings.Replace(body, `"width":32`, `"width":33`, 1), strings.Replace(body, `"motion"`, `"frames"`, 1)} {
		rejected := httptest.NewRecorder()
		h.ServeHTTP(rejected, request(bad))
		requireStatus(t, rejected, http.StatusBadRequest)
	}
	if len(h.operations.List()) != 0 {
		t.Fatal("invalid turn started work")
	}
	// Exercise the real file binding through HTTP, without opening a device.
	missing := httptest.NewRecorder()
	h.ServeHTTP(missing, request(body))
	if !strings.Contains(missing.Body.String(), "event: failed") || !strings.Contains(missing.Body.String(), c.directory) {
		t.Fatalf("missing renderer files: %s", missing.Body)
	}

	var saved [][]media.AvatarFrame
	for i := range frames {
		if i%17 == 0 {
			saved = append(saved, nil)
		}
		pixels := make([]float32, 3*side*side)
		for j := range side * side {
			pixels[j] = float32(i)/32 - 1
			pixels[j+side*side] = 1
			pixels[j+2*side*side] = -1
		}
		saved[len(saved)-1] = append(saved[len(saved)-1], media.AvatarFrame{Index: i, SampleStart: i * rate / fps, SampleEnd: min(samples, (i+1)*rate/fps), RGB: pixels})
	}
	var produced atomic.Int32
	replay := func(ctx context.Context, root string, r media.AvatarRequest, sink func(media.AvatarFrame) error) error {
		if root != c.directory || r.Portrait.Bounds().Dx() != side || r.Seed != 17 || r.Motion != "Speaks." || r.Prompt != "A portrait." {
			return errors.New("lost turn inputs")
		}
		borrowed := make([]float32, 3*side*side)
		for _, chunk := range saved {
			for _, frame := range chunk {
				produced.Add(1)
				copy(borrowed, frame.RGB)
				frame.RGB = borrowed
				if err := sink(frame); err != nil {
					return err
				}
				clear(borrowed)
			}
		}
		return nil
	}
	c.avatar.Stream = replay
	entered, release := make(chan struct{}), make(chan struct{})
	slow := &heldSpeechResponse{ResponseRecorder: httptest.NewRecorder(), entered: entered, release: release}
	done := make(chan struct{})
	go func() { defer close(done); h.ServeHTTP(slow, request(body)) }()
	select {
	case <-entered:
	case <-done:
		t.Fatalf("no frame: %s", slow.Body)
	}
	if produced.Load() != 1 {
		t.Error("renderer advanced during blocked write")
	}
	close(release)
	<-done
	requireStatus(t, slow.ResponseRecorder, http.StatusOK)
	turn := testcheck.Must(artifact.ParseID(slow.Header().Get("X-Overgo-Operation")))(t)
	if !slow.Flushed || slow.Header().Get("Content-Type") != "text/event-stream" {
		t.Fatal("not a flushed event stream")
	}
	var seen int
	var clock avatarTimeline
	for event := range strings.SplitSeq(slow.Body.String(), "\n\n") {
		if event == "" {
			continue
		}
		kind, data, _ := strings.Cut(event, "\ndata: ")
		switch kind {
		case "event: created":
			testcheck.NoError(t, json.Unmarshal([]byte(data), &clock))
			if clock != (avatarTimeline{turn, side, side, fps, frames, rate, 2, samples}) || seen != 0 {
				t.Fatalf("clock %+v", clock)
			}
		case "event: frame":
			var frame avatarEvent
			testcheck.NoError(t, json.Unmarshal([]byte(data), &frame))
			start, end := seen*rate/fps, min(samples, (seen+1)*rate/fps)
			if clock.Turn != turn || frame.Turn != turn || frame.Index != seen || frame.Start != start || frame.End != end || !bytes.Equal(frame.Audio, binaryschema.LittleEndian.Float32s(pcm[2*start:2*end])) {
				t.Fatalf("frame %d: turn %s, index %d samples [%d,%d)", seen, frame.Turn, frame.Index, frame.Start, frame.End)
			}
			if !bytes.Equal(frame.RGB, bytes.Repeat([]byte{media.SignedUnitF32ToU8(float32(seen)/32 - 1), 255, 0}, side*side)) {
				t.Fatalf("borrowed picture changed at %d", seen)
			}
			seen++
		case "event: completed":
			if seen != frames {
				t.Fatalf("completion after %d frames", seen)
			}
		default:
			t.Fatalf("unexpected terminal event: %s", event)
		}
	}
	status, ok := h.operations.Status(turn)
	if seen != frames || !ok || status.State != operation.StateCompleted || len(status.Outputs) != 1 || !strings.Contains(slow.Body.String(), "event: completed") {
		t.Fatalf("delivered %d, status %+v", seen, status)
	}
	run := testcheck.Must(runrecord.RequireExactRun(t.Context(), h.repository, *status.Run))(t)
	if len(run.Inputs) != 2 {
		t.Fatalf("lost sources: %+v", run.Inputs)
	}
	receipt := testcheck.Must(artifact.RequireTypedContent(t.Context(), h.repository, status.Outputs[0]))(t)
	if !bytes.Equal(receipt.Data, testcheck.Must(json.Marshal(clock))(t)) {
		t.Fatal("receipt differs from delivered clock")
	}

	// An operation Stop must break a write even when the client has
	// stopped reading and no further frame callback could notice it.
	interrupted := make(chan struct{})
	stalled := &stalledResponseWriter{ResponseRecorder: httptest.NewRecorder(), blocked: make(chan struct{}), interrupted: interrupted, event: "event: frame", unblock: sync.OnceFunc(func() { close(interrupted) })}
	defer stalled.unblock()
	joined := make(chan struct{})
	go func() { defer close(joined); h.ServeHTTP(stalled, request(body)) }()
	select {
	case <-stalled.blocked:
	case <-joined:
		t.Fatalf("no stalled write: %s", stalled.Body)
	}
	blockedID := testcheck.Must(artifact.ParseID(stalled.Header().Get("X-Overgo-Operation")))(t)
	if !h.operations.Cancel(blockedID) {
		t.Fatal("operation not cancellable")
	}
	<-joined
	if state, _ := h.operations.Status(blockedID); state.State != operation.StateCancelled || strings.Contains(stalled.Body.String(), "event: frame") {
		t.Fatalf("stalled operation: %+v", state)
	}

	// A second client request aborts the renderer. Try a callback even after
	// cancellation, then hold cleanup to prove replacement waits for release.
	newAudio := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16([]float32{0.5}, 16000))(t))
	replacement := strings.Replace(body, line.String(), newAudio.String(), 1)
	for _, replace := range []bool{true, false} {
		first, stopped, finish := make(chan struct{}), make(chan error, 1), make(chan struct{})
		var calls atomic.Int32
		c.avatar.Stream = func(ctx context.Context, root string, r media.AvatarRequest, sink func(media.AvatarFrame) error) error {
			if calls.Add(1) > 1 {
				return sink(media.AvatarFrame{SampleEnd: 1, RGB: make([]float32, 3*side*side)})
			}
			if err := sink(saved[0][0]); err != nil {
				return err
			}
			close(first)
			<-ctx.Done()
			stopped <- sink(saved[0][1])
			<-finish
			return ctx.Err()
		}
		ctx, cancel := context.WithCancel(t.Context())
		old, next := httptest.NewRecorder(), httptest.NewRecorder()
		ended, replaced := make(chan struct{}), make(chan struct{})
		go func() { defer close(ended); h.ServeHTTP(old, request(body).WithContext(ctx)) }()
		select {
		case <-first:
		case <-ended:
			cancel()
			t.Fatalf("first turn: %s", old.Body)
		}
		if replace {
			go func() { defer close(replaced); h.ServeHTTP(next, request(replacement)) }()
		} else {
			cancel()
		}
		if err := <-stopped; !errors.Is(err, context.Canceled) {
			t.Errorf("late callback: %v", err)
		}
		if calls.Load() != 1 {
			t.Error("new turn started before release")
		}
		close(finish)
		<-ended
		cancel()
		if replace {
			<-replaced
		}
		oldID := testcheck.Must(artifact.ParseID(old.Header().Get("X-Overgo-Operation")))(t)
		state, _ := h.operations.Status(oldID)
		if state.State != operation.StateCancelled || len(state.Outputs) != 0 || strings.Count(old.Body.String(), "event: frame") != 1 || strings.Contains(old.Body.String(), "event: completed") {
			t.Fatalf("interrupted turn: %+v", state)
		}
		if replace {
			text := next.Body.String()
			if strings.Contains(text, oldID.String()) || strings.Count(text, "event: frame") != 1 || !strings.Contains(text, "event: completed") {
				t.Fatal("replacement mixed turns or failed to restart")
			}
			_, data, _ := strings.Cut(text, "event: frame\ndata: ")
			data, _, _ = strings.Cut(data, "\n\n")
			var frame avatarEvent
			testcheck.NoError(t, json.Unmarshal([]byte(data), &frame))
			if frame.Turn.String() != next.Header().Get("X-Overgo-Operation") || frame.Index != 0 || frame.Start != 0 || frame.End != 1 ||
				!bytes.Equal(frame.Audio, binaryschema.LittleEndian.Float32s([]float32{0.5})) || !bytes.Equal(frame.RGB, bytes.Repeat([]byte{media.SignedUnitF32ToU8(0)}, side*side*3)) {
				t.Fatal("replacement replayed stale pictures or speech")
			}
		}
	}
	c.avatar.Stream = func(_ context.Context, _ string, _ media.AvatarRequest, sink func(media.AvatarFrame) error) error {
		return sink(saved[0][1])
	}
	invalid := httptest.NewRecorder()
	h.ServeHTTP(invalid, request(body))
	if !strings.Contains(invalid.Body.String(), "expected frame 0") || strings.Contains(invalid.Body.String(), "event: frame") {
		t.Fatalf("invalid timeline: %s", invalid.Body)
	}
	c.avatar.Stream = func(_ context.Context, _ string, _ media.AvatarRequest, sink func(media.AvatarFrame) error) error {
		return sink(saved[0][0])
	}
	short := httptest.NewRecorder()
	h.ServeHTTP(short, request(body))
	if !strings.Contains(short.Body.String(), "ended after 1 of 35 frames") || strings.Contains(short.Body.String(), "event: completed") {
		t.Fatal("truncated draw reported success")
	}
	if len(h.avatars.active) != 0 {
		t.Fatal("held a finished session")
	}

	input := avatarInput{Portrait: portrait, Audio: line, Width: side, Height: side, Prompt: "A portrait.", Motion: "Speaks."}
	active := testcheck.Must(input.prepare(t.Context(), h.repository, c.avatar))(t)
	active.stream = newSSEEmitter(t.Context(), io.Discard, discardAvatarFlush{})
	out := newAvatarFrames(active, clock)
	if allocs := testing.AllocsPerRun(10, func() {
		out.next = 0
		for _, chunk := range saved {
			for _, frame := range chunk {
				testcheck.NoError(t, out.send(frame))
			}
		}
	}); allocs != 0 {
		t.Fatalf("per-turn allocations after setup: %g", allocs)
	}
}

type discardAvatarFlush struct{}

func (discardAvatarFlush) Flush() {}

func bindAvatarFixture(t *testing.T, h *Handler, c *WorkflowCapability) {
	t.Helper()
	root := t.TempDir()
	files, _ := latentvideo.Ref2VAFiles(root)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(files.Transformer), 0700))
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	workspace := NewStoreGenerationWorkspace(h.repository, catalog, 16)
	model := testutil.ArtifactID(t, artifact.KindModel, "local avatar")
	profile := testcheck.Must(latentvideo.Ref2VA().Content())(t)
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, model, profile.Descriptor.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	listed, ok := workspace.listing(discovery.CatalogEntry{Model: model}, root, program, modelrecipe.CapabilityEvidenceSelection{}, "", modelrecipe.StateVerified)
	if !ok || listed.Refusal != "" || listed.avatar.Stream == nil {
		t.Fatalf("missing live renderer: %s", listed.Refusal)
	}
	listed.Recipe = c.Recipe
	*c = listed
}
