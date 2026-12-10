//go:build modeltest

package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

func TestStreamingTranscriptionAcceptance(t *testing.T) {
	t.Parallel()
	store := newNativeTranscriptionStore(t)
	native := speechrecognitiontest.PublishNative(t, store)
	verification := testcheck.Must(modelrecipetest.PublishVerification(t.Context(), store, "streaming/fixture", native.Definition.ID))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(t.Context(), store, native.Definition, verification, recipe.EvidenceParity, "isolated native HTTP acceptance; not production promotion"))
	clip := native.Clips[0]
	wave := speechrecognitiontest.NativeWave(t, clip.PCM, native.Profile.Frontend.SampleRate)
	policy := TranscriptionPolicy{Recipe: native.Definition.ID, MemoryBytes: 4 << 30,
		Inspection: dataset.AudioInspectionPolicy{MaximumEncodedBytes: uint64(len(wave)), MaximumSamples: uint64(len(clip.PCM)), ClipThreshold: .999,
			Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, MaximumAbsoluteDCOffset: .1}}}
	workspace := testcheck.Must(NewTranscriptionWorkspace(t.Context(), store, policy, transcriptionHTTPCommit))(t)
	t.Cleanup(func() { workspace.Close(context.WithoutCancel(t.Context())) })
	handler := testcheck.Must(New(Config{Repository: store, APIKey: testAPIKey, Workflows: WorkflowWorkspaceSet{workspace}}, &fakeGenerator{}))(t)
	t.Cleanup(func() { handler.Close() })
	server := httptest.NewUnstartedServer(handler)
	server.Config.ErrorLog = log.New(testutil.UnexpectedLog{Test: t}, "", 0)
	server.Start()
	t.Cleanup(server.Close)
	source, chunks := native.PublishStream(t, store, clip, native.Profile.Frontend.SampleRate+1)
	t.Run("authentication-before-input", func(t *testing.T) {
		request := testcheck.Must(http.NewRequestWithContext(t.Context(), http.MethodPost, server.URL+"/v1/audio/transcriptions", strings.NewReader("invalid input")))(t)
		request.Header.Set("Content-Type", "application/x-ndjson")
		response := testcheck.Must(server.Client().Do(request))(t)
		defer response.Body.Close()
		if response.StatusCode != http.StatusUnauthorized {
			t.Fatal("unauthenticated stream was admitted")
		}
	})
	initial := transcriptionStreamRequest{Model: native.Definition.ID.String(), StreamRequest: speechrecognition.StreamRequest{Source: source}}
	client := openTranscriptionClient(t, server, initial)
	started := time.Now()
	var text strings.Builder
	var partial, final time.Duration
	// The first text and the final event are ordered by the events they arrived in, which their times only report.
	partialAt, finalAt := -1, -1
	for i, chunk := range chunks {
		name, data := client.send(t, chunk)
		var event transcriptionStreamEvent
		testcheck.NoError(t, json.Unmarshal(data, &event))
		if event.Transcript.Sequence != chunk.Sequence || event.Transcript.Source != source || event.Transcript.Final != chunk.Final || !event.Output.Valid() || !event.Checkpoint.Valid() || !event.Admission.Valid() {
			t.Fatalf("invalid HTTP event %s: %s", name, data)
		}
		if !chunk.Final && name != streamEventToken || chunk.Final && name != streamEventDone {
			t.Fatalf("unexpected event type %s", name)
		}
		text.WriteString(event.Transcript.Text)
		if text.Len() != 0 && partialAt < 0 {
			partial, partialAt = time.Since(started), i
		}
		if chunk.Final {
			final, finalAt = time.Since(started), i
		}
		if i == 0 {
			client.close()
			// Acquiring the existing component waits for disconnect cleanup;
			// no polling delay or parallel serving owner is introduced.
			lease := testcheck.Must(workspace.sessions.Lease(t.Context()))(t)
			testcheck.NoError(t, lease.Release())
			initial.Resume = event.Checkpoint
			client = openTranscriptionClient(t, server, initial)
		}
	}
	client.close()
	if text.String() != clip.Streaming || partialAt < 0 || finalAt < partialAt {
		t.Fatalf("native HTTP transcript=%q want=%q first text at event %d (%s), final at event %d (%s)", text.String(), clip.Streaming, partialAt, partial, finalAt, final)
	}
	lease := testcheck.Must(workspace.sessions.Lease(t.Context()))(t)
	testcheck.NoError(t, lease.Release())
	t.Run("out-of-order-refusal", func(t *testing.T) {
		initial.Resume = artifact.ID{}
		client := openTranscriptionClient(t, server, initial)
		defer client.close()
		name, _ := client.send(t, chunks[1])
		if name != streamEventError {
			t.Fatal("HTTP stream accepted out-of-order input")
		}
	})
	t.Logf("native authenticated HTTP: %d waveform chunks; first text=%s final event=%s end-to-end RTF=%.3f; one disconnect/restart; exact native transcript and durable output/state/admission IDs; CPU only, no word timestamps", len(chunks), partial, final, final.Seconds()/(float64(len(clip.PCM))/float64(native.Profile.Frontend.SampleRate)))
}

type transcriptionClient struct {
	writer  *io.PipeWriter
	encoder *json.Encoder
	reader  *bufio.Scanner
	body    io.ReadCloser
	cancel  context.CancelCauseFunc
}

func openTranscriptionClient(t *testing.T, server *httptest.Server, initial transcriptionStreamRequest) *transcriptionClient {
	t.Helper()
	ctx, cancel := context.WithCancelCause(t.Context())
	reader, writer := io.Pipe()
	request := testcheck.Must(http.NewRequestWithContext(ctx, http.MethodPost, server.URL+"/v1/audio/transcriptions", reader))(t)
	request.Header.Set("Content-Type", "application/x-ndjson")
	request.Header.Set("Authorization", "Bearer "+testAPIKey)
	type received struct {
		response *http.Response
		err      error
	}
	ready := make(chan received, 1)
	go func() {
		response, err := server.Client().Do(request)
		ready <- received{response, err}
	}()
	client := &transcriptionClient{writer: writer, encoder: json.NewEncoder(writer), cancel: cancel}
	t.Cleanup(client.close)
	testcheck.NoError(t, client.encoder.Encode(initial))
	result := <-ready
	if result.err != nil {
		t.Fatal(result.err)
	}
	client.body = result.response.Body
	if result.response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(client.body)
		t.Fatalf("stream HTTP=%d: %s", result.response.StatusCode, body)
	}
	client.reader = bufio.NewScanner(client.body)
	client.reader.Buffer(nil, maxRequestBytes)
	if name, _ := client.event(t); name != streamEventCreated {
		t.Fatal("stream did not acknowledge source before requesting chunks")
	}
	return client
}

func (client *transcriptionClient) event(t *testing.T) (string, []byte) {
	t.Helper()
	var name string
	for client.reader.Scan() {
		line := client.reader.Text()
		if value, ok := strings.CutPrefix(line, "event: "); ok {
			name = value
		}
		if value, ok := strings.CutPrefix(line, "data: "); ok {
			return name, []byte(value)
		}
	}
	t.Fatalf("stream ended without event: %v", client.reader.Err())
	return "", nil
}

func (client *transcriptionClient) send(t *testing.T, chunk workflowruntime.AudioStreamChunk) (string, []byte) {
	t.Helper()
	testcheck.NoError(t, client.encoder.Encode(chunk))
	return client.event(t)
}

func (client *transcriptionClient) close() {
	client.cancel(context.Canceled)
	client.writer.Close()
	if client.body != nil {
		client.body.Close()
	}
}
