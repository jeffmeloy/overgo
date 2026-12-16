package main

import (
	"bufio"
	"bytes"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// makeFixtureGIF builds a small multi-frame animated GIF with distinct frame colors at 10 fps (delay 10 = 100ms).
func makeFixtureGIF(t *testing.T, frames, width, height int) []byte {
	t.Helper()
	anim := &gif.GIF{}
	palette := color.Palette{
		color.RGBA{R: 20, G: 40, B: 60, A: 255},
		color.RGBA{R: 120, G: 80, B: 40, A: 255},
		color.RGBA{R: 40, G: 160, B: 90, A: 255},
		color.RGBA{R: 200, G: 60, B: 180, A: 255},
	}
	for i := range frames {
		img := image.NewPaletted(image.Rect(0, 0, width, height), palette)
		idx := uint8(i % len(palette))
		for p := range img.Pix {
			img.Pix[p] = idx
		}
		anim.Image = append(anim.Image, img)
		anim.Delay = append(anim.Delay, 10)
	}
	var buf bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&buf, anim))
	return buf.Bytes()
}

// writeCustomWorkflowFixture creates a standalone non-MOSS workflow fixture folder and matching import recipe.
func writeCustomWorkflowFixture(t *testing.T, sectionTitle string) (*fixture, modelartifact.LocalImport) {
	t.Helper()
	folder := filepath.Join(t.TempDir(), "custom-video-fixture")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(folder, requestsFolder), 0o755))
	workflowBytes := []byte(`{"nodes":[{"id":1,"type":"KSampler"}]}`)
	testcheck.NoError(t, os.WriteFile(filepath.Join(folder, workflowFile), workflowBytes, fixtureMode))
	reqFile := "requests/" + slug(sectionTitle) + ".json"
	request := map[string]apiNode{
		"1": {ClassType: "UNETLoader", Inputs: map[string]any{"unet_name": "custom_wan.safetensors"}},
		"2": {ClassType: "KSampler", Inputs: map[string]any{"model": []any{"1", 0}, "scheduler": "simple", "steps": 4, "denoise": 1.0}},
		"3": {ClassType: "CreateVideo", Inputs: map[string]any{"images": []any{"2", 0}, "fps": 10}},
		"4": {ClassType: "SaveVideo", Inputs: map[string]any{"video": []any{"3", 0}}},
	}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(folder, filepath.FromSlash(reqFile)), request, fixtureMode))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(folder, sectionsFile), map[string]section{sectionTitle: {Nodes: []string{"1", "2", "3", "4"}}}, fixtureMode))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(folder, sourceFile), source{
		Workflow: "custom_video.json", SHA256: hashOf(workflowBytes), Requests: map[string]string{sectionTitle: reqFile},
	}, fixtureMode))
	recipe := modelartifact.LocalImport{
		Name: "custom-video",
		Files: []modelartifact.LocalImportFile{{
			Path:    "diffusion_models/custom_wan.safetensors",
			Role:    "weights",
			Source:  "ComfyUI/models/diffusion_models/custom_wan.safetensors",
			Origin:  "https://example.invalid/custom_wan.safetensors",
			License: "Apache-2.0",
			SHA256:  strings.Repeat("a", 64),
			Bytes:   1234,
		}},
	}
	return testcheck.Must(readFixture(folder))(t), recipe
}

// clipFakeComfyUI serves a mock ComfyUI API + websocket emitting per-node executing timings, a clip output, and a latent.
type clipFakeComfyUI struct {
	clipBytes []byte
	onPrompt  func()
	accepted  chan struct{}
	quit      chan struct{}
	mu        sync.Mutex
	posts     int
}

func newClipFake(clipBytes []byte, onPrompt func()) *clipFakeComfyUI {
	return &clipFakeComfyUI{clipBytes: clipBytes, onPrompt: onPrompt, accepted: make(chan struct{}), quit: make(chan struct{})}
}

func (f *clipFakeComfyUI) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/ws" {
		f.serveSocket(w, r)
		return
	}
	switch {
	case r.URL.Path == "/system_stats":
		answer(w, map[string]any{"system": map[string]any{"comfyui_version": "0.46.0-fake"}, "devices": []any{map[string]any{"vram_total": 48000, "vram_free": 40000}}})
	case r.URL.Path == "/models/diffusion_models":
		answer(w, []string{"custom_wan.safetensors"})
	case r.URL.Path == "/prompt":
		if f.onPrompt != nil {
			f.onPrompt()
		}
		f.mu.Lock()
		f.posts++
		f.mu.Unlock()
		close(f.accepted)
		answer(w, map[string]any{"prompt_id": "clip-p1"})
	case r.URL.Path == "/history/clip-p1":
		answer(w, map[string]any{"clip-p1": map[string]any{
			"status": map[string]any{
				"status_str": "success", "completed": true,
				"messages": []any{
					[]any{"execution_start", map[string]any{"timestamp": 1000}},
					[]any{"execution_success", map[string]any{"timestamp": 2500}},
				},
			},
			"outputs": map[string]map[string]any{
				"4":                   {"videos": []any{map[string]any{"filename": "wan_out.gif", "subfolder": "video", "type": "output"}}},
				"overgo-latent-2":     {"latents": []any{map[string]any{"filename": "lat.latent", "subfolder": "overgo-recorder", "type": "output"}}},
				"overgo-sigma-text-2": {"text": []any{"[1.0, 0.75, 0.5, 0.25, 0.0]"}},
			},
		}})
	case r.URL.Path == "/view":
		switch r.URL.Query().Get("filename") {
		case "wan_out.gif":
			_, _ = w.Write(f.clipBytes)
		case "lat.latent":
			_, _ = w.Write([]byte("clip latent bytes"))
		default:
			http.NotFound(w, r)
		}
	default:
		http.NotFound(w, r)
	}
}

func (f *clipFakeComfyUI) serveSocket(w http.ResponseWriter, r *http.Request) {
	accept := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + socketAccept))
	conn, buffered, err := http.NewResponseController(w).Hijack()
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	defer conn.Close()
	fmt.Fprintf(buffered, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n", base64.StdEncoding.EncodeToString(accept[:]))
	event := func(kind string, data map[string]any) {
		payload, _ := json.Marshal(map[string]any{"type": kind, "data": data})
		header := []byte{0x80 | opText}
		if len(payload) < 126 {
			header = append(header, byte(len(payload)))
		} else {
			header = binary.BigEndian.AppendUint16(append(header, 126), uint16(len(payload)))
		}
		_, _ = buffered.Write(append(header, payload...))
	}
	_ = buffered.Flush()
	select {
	case <-f.accepted:
	case <-f.quit:
		return
	}
	event("execution_start", map[string]any{"prompt_id": "clip-p1", "timestamp": 1000})
	event("executing", map[string]any{"prompt_id": "clip-p1", "node": "1", "timestamp": 1000})
	event("executing", map[string]any{"prompt_id": "clip-p1", "node": "2", "timestamp": 1200})
	event("progress", map[string]any{"prompt_id": "clip-p1", "node": "2", "value": 1, "max": 4})
	event("progress", map[string]any{"prompt_id": "clip-p1", "node": "2", "value": 4, "max": 4})
	event("executing", map[string]any{"prompt_id": "clip-p1", "node": "4", "timestamp": 2200})
	event("execution_success", map[string]any{"prompt_id": "clip-p1", "timestamp": 2500})
	event("executing", map[string]any{"prompt_id": "clip-p1", "node": nil, "timestamp": 2500})
	_ = buffered.Flush()
	_, _ = io.Copy(io.Discard, bufio.NewReader(buffered))
}

func clipRecorder(t *testing.T) (recorder, *clipFakeComfyUI, []byte) {
	t.Helper()
	clipBytes := makeFixtureGIF(t, 4, 16, 12)
	fx, recipe := writeCustomWorkflowFixture(t, "TEXT TO VIDEO")
	install := filepath.Join(t.TempDir(), "ComfyUI")
	commitIn(t, install)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(install, "custom_nodes"), 0o755))

	fake := newClipFake(clipBytes, nil)
	server := httptest.NewServer(fake)
	t.Cleanup(func() {
		close(fake.quit)
		server.Close()
	})

	return recorder{
		ultra: fx, recipe: recipe, server: server.URL, install: install, out: t.TempDir(),
		latents: []string{"2"}, poll: time.Millisecond,
		quietMachine: testcheck.MachineName("clip-recording"),
	}, fake, clipBytes
}

// TestAContendedClipHasNoTimingReceipt checks both sides of a prompt in an already
// held sitting, then recovers its output once without reusing history timing.
func TestAContendedClipHasNoTimingReceipt(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, quietmachine.HeldExclusive)
	const title = "TEXT TO VIDEO"
	r, fake, _ := clipRecorder(t)
	r.skipQuiet = true
	name := filepath.Join(r.out, slug(title))
	for _, busy := range []int{1, 2} {
		reads := 0
		r.workBeside = func() []string {
			reads++
			if reads == busy {
				return []string{"compile"}
			}
			return nil
		}
		if _, err := r.record(t.Context(), title); err == nil || !strings.Contains(err.Error(), "compile") {
			t.Fatalf("busy at reading %d: %v", busy, err)
		}
		if _, err := os.Stat(name + ".json"); !os.IsNotExist(err) {
			t.Fatalf("contended timing at reading %d: %v", busy, err)
		}
		if _, err := os.Stat(name + ".accepted.json"); (busy == 1 && !os.IsNotExist(err)) || (busy == 2 && err != nil) {
			t.Fatalf("accepted prompt at reading %d: %v", busy, err)
		}
	}
	r.workBeside = nil
	taken := testcheck.Must(r.record(t.Context(), title))(t)
	fake.mu.Lock()
	posts := fake.posts
	fake.mu.Unlock()
	if posts != 1 || !taken.Resumed || len(taken.Clips) != 1 || taken.Milliseconds != 0 || taken.PeakCardBytes != 0 || len(taken.NodeSeconds) != 0 {
		t.Fatalf("resumed prompt: posts=%d resumed=%t clips=%d wall=%d peak=%d nodes=%v", posts, taken.Resumed, len(taken.Clips), taken.Milliseconds, taken.PeakCardBytes, taken.NodeSeconds)
	}
	var receipt map[string]json.RawMessage
	testcheck.NoError(t, readJSON(name+".json", &receipt))
	if receipt["milliseconds"] != nil || receipt["node_seconds"] != nil || strings.Contains(taken.summary(), " ms") {
		t.Fatal("history gave an interrupted clip timing credit")
	}
	if _, err := os.Stat(name + ".accepted.json"); !os.IsNotExist(err) {
		t.Fatalf("finished recovery kept the pending prompt: %v", err)
	}
}

// TestARecordingKeepsAClipItsFramesAndEachNodesTime verifies that a clip workflow recording keeps the clip by size and
// SHA-256, decodes every frame with its rate, records each node's execution seconds and named latents, and refuses any
// recording that drops either its clip frames or its node times.
func TestARecordingKeepsAClipItsFramesAndEachNodesTime(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "")
	r, _, clipBytes := clipRecorder(t)
	taken := testcheck.Must(r.record(t.Context(), "TEXT TO VIDEO"))(t)

	if len(taken.Clips) != 1 {
		t.Fatalf("recording kept %d clips; want 1", len(taken.Clips))
	}
	clip := taken.Clips[0]
	if clip.SHA256 != hashOf(clipBytes) || clip.Bytes != len(clipBytes) || clip.Width != 16 || clip.Height != 12 || clip.FPS != 10 || len(clip.Frames) != 4 {
		t.Fatalf("recorded clip = %+v; want sha %s, %d bytes, 16x12 @ 10fps, 4 frames", clip, hashOf(clipBytes), len(clipBytes))
	}
	for _, frame := range clip.Frames {
		frameData := testcheck.Must(os.ReadFile(filepath.Join(r.out, slug("TEXT TO VIDEO"), frame.Name)))(t)
		if hashOf(frameData) != frame.SHA256 || len(frameData) != frame.Bytes {
			t.Errorf("frame %s on disk does not match recorded digest/size", frame.Name)
		}
	}
	if taken.NodeSeconds["1"] != 0.2 || taken.NodeSeconds["2"] != 1.0 || taken.NodeSeconds["4"] != 0.3 {
		t.Errorf("node_seconds = %v; want 1=0.2, 2=1.0, 4=0.3", taken.NodeSeconds)
	}
	// A recording that drops node times or drops clip frames is refused.
	noNodes := taken
	noNodes.NodeSeconds = nil
	if err := validateRecording(noNodes); err == nil {
		t.Error("validateRecording accepted a recording with no node_seconds")
	}
	noClips := taken
	noClips.Clips = nil
	if err := validateRecording(noClips); err == nil {
		t.Error("validateRecording accepted a clip recording with no decoded clips")
	}
	emptyFrames := taken
	emptyFrames.Clips = []recordedClip{{Node: clip.Node, Kind: clip.Kind, File: clip.File, Width: 16, Height: 12, FPS: 10}}
	if err := validateRecording(emptyFrames); err == nil {
		t.Error("validateRecording accepted a clip with zero decoded frames")
	}
}

// TestTheRecorderRecordsAnyWorkflowsFolder verifies the recorder works against any workflow fixture folder and import
// recipe, not only MOSS Ultra's fixed folder.
func TestTheRecorderRecordsAnyWorkflowsFolder(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "")
	clipBytes := makeFixtureGIF(t, 2, 8, 8)
	fx, recipe := writeCustomWorkflowFixture(t, "CUSTOM CLIP")
	if fx.folder == ultraFixture {
		t.Fatalf("expected non-MOSS fixture folder, got %q", fx.folder)
	}
	install := filepath.Join(t.TempDir(), "ComfyUI")
	commitIn(t, install)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(install, "custom_nodes"), 0o755))

	fake := newClipFake(clipBytes, nil)
	server := httptest.NewServer(fake)
	defer func() {
		close(fake.quit)
		server.Close()
	}()

	out := t.TempDir()
	taken := testcheck.Must(recorder{
		ultra: fx, recipe: recipe, server: server.URL, install: install, out: out,
		poll: time.Millisecond, quietMachine: testcheck.MachineName("any-workflow"),
	}.record(t.Context(), "CUSTOM CLIP"))(t)
	if taken.Section != "CUSTOM CLIP" || taken.Workflow != hashOf(fx.workflow) || len(taken.Models) != 1 || taken.Models[0].Name != "custom_wan.safetensors" {
		t.Fatalf("unexpected non-MOSS recording: %+v", taken)
	}
}

// spokenWriter signals on its first Write so the test can observe wait notices without timers.
type spokenWriter struct {
	first chan struct{}
	once  sync.Once
	mu    sync.Mutex
	buf   bytes.Buffer
}

func (s *spokenWriter) Write(p []byte) (int, error) {
	s.mu.Lock()
	n, err := s.buf.Write(p)
	s.mu.Unlock()
	s.once.Do(func() { close(s.first) })
	return n, err
}

// TestARecordingTakesTheMachineQuiet verifies that a recording started while a commit's checks hold the machine shared
// waits for them, logs that it is waiting, runs nothing until released, and then holds the machine exclusively.
func TestARecordingTakesTheMachineQuiet(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "shared")
	if release, _, err := (recorder{}).holdQuietMachine(t.Context()); err == nil {
		testcheck.NoError(t, release())
		t.Error("accepted shared access for a reference recording")
	}
	t.Setenv(quietmachine.HeldEnvironment, "")
	machine := testcheck.MachineName("recorder-quiet")
	checks, _, err := quietmachine.Await(t.Context(), machine, false, func() {})
	testcheck.NoError(t, err)

	clipBytes := makeFixtureGIF(t, 2, 8, 8)
	fx, recipe := writeCustomWorkflowFixture(t, "QUIET CLIP")
	install := filepath.Join(t.TempDir(), "ComfyUI")
	commitIn(t, install)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(install, "custom_nodes"), 0o755))

	sharedProbe := make(chan error, 1)
	fake := newClipFake(clipBytes, func() {
		rel, probeErr := processcontrol.ShareResource(machine)
		if probeErr == nil {
			probeErr = errors.Join(errors.New("shared holder admitted beside active recording"), rel())
		} else if errors.Is(probeErr, processcontrol.ErrResourceBusy) {
			probeErr = nil
		}
		sharedProbe <- probeErr
	})
	server := httptest.NewServer(fake)
	defer func() {
		close(fake.quit)
		server.Close()
	}()

	spoken := &spokenWriter{first: make(chan struct{})}
	done := make(chan error, 1)
	go func() {
		_, recErr := recorder{
			ultra: fx, recipe: recipe, server: server.URL, install: install, out: t.TempDir(),
			poll: time.Millisecond, quietMachine: machine, output: spoken,
		}.record(t.Context(), "QUIET CLIP")
		done <- recErr
	}()

	select {
	case <-spoken.first:
	case recErr := <-done:
		t.Fatalf("recording ran beside a shared quiet-machine holder (%v); want it to wait", recErr)
	}
	fake.mu.Lock()
	postsWhileHeld := fake.posts
	fake.mu.Unlock()
	if postsWhileHeld != 0 {
		t.Fatalf("recorder posted %d prompts while shared holder held the machine; want 0", postsWhileHeld)
	}
	testcheck.NoError(t, checks())
	testcheck.NoError(t, <-done)
	testcheck.NoError(t, <-sharedProbe)

	// Once the recording ends, the quiet machine is released for shared holders again.
	rel := testcheck.Must(processcontrol.ShareResource(machine))(t)
	testcheck.NoError(t, rel())
}
