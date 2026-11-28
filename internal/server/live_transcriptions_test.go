package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/workflowruntime"
)

// TestLiveTranscriptionTakesAChunkARequest holds the live route (page-voice/live) to what a page needs of a
// streaming model: each chunk of sound is its own request, and the words of all of them, with the flush that ends
// the stream, are the transcript the model gives of the same chunks over one held stream. The first request names no
// source and no checkpoint: the server makes the stream's source and policy and answers with the source, and each
// later request names that source and the checkpoint before it. No lease is held between two requests, so a page
// that goes away mid-recording holds nothing. A chunk out of its order and a checkpoint of another stream are the
// request's fault; a recipe with no stream of its own is answered as unsupported, which a page takes as the word to
// transcribe the whole recording when it ends. The model is the registered native recurrent fixture, on its
// captured waveform.
func TestLiveTranscriptionTakesAChunkARequest(t *testing.T) {
	t.Parallel()
	testskip.Short(t, "the live route runs the registered native streaming model on its captured waveform")
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() { store.Close() })
	native := speechrecognitiontest.PublishNative(t, store)
	verification := testcheck.Must(modelrecipetest.PublishVerification(t.Context(), store, "live/fixture", native.Definition.ID))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(t.Context(), store, native.Definition, verification, recipe.EvidenceParity, "isolated live HTTP test; not production promotion"))
	clip := native.Clips[0]
	wave := speechrecognitiontest.NativeWave(t, clip.PCM, native.Profile.Frontend.SampleRate)
	policy := TranscriptionPolicy{Recipe: native.Definition.ID, MemoryBytes: 4 << 30,
		Inspection: dataset.AudioInspectionPolicy{MaximumEncodedBytes: uint64(len(wave)), MaximumSamples: uint64(len(clip.PCM)), ClipThreshold: .999,
			Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, MaximumAbsoluteDCOffset: .1}}}
	workspace := testcheck.Must(NewTranscriptionWorkspace(t.Context(), store, policy, transcriptionHTTPCommit))(t)
	t.Cleanup(func() { workspace.Close(context.WithoutCancel(t.Context())) })
	handler := testcheck.Must(New(Config{Repository: store, Workflows: WorkflowWorkspaceSet{workspace}}, &fakeGenerator{}))(t)
	t.Cleanup(func() { handler.Close() })
	_, chunks := native.PublishStream(t, store, clip, native.Profile.Frontend.SampleRate+1)
	live := func(served http.Handler, request liveTranscriptionRequest) (*httptest.ResponseRecorder, liveTranscriptionAnswer) {
		t.Helper()
		response := serveTestRequest(served, http.MethodPost, "/v1/audio/transcriptions/live", marshalTestJSON(t, request))
		var answer liveTranscriptionAnswer
		if response.Code == http.StatusOK {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &answer))
		}
		return response, answer
	}

	// The sound's chunks, none of them the last, then the flush a page sends when the speaker stops.
	end := chunks[len(chunks)-1].Span.End
	sent := make([]workflowruntime.AudioStreamChunk, len(chunks), len(chunks)+1)
	for index, chunk := range chunks {
		chunk.Final = false
		sent[index] = chunk
	}
	sent = append(sent, workflowruntime.AudioStreamChunk{Sequence: uint64(len(chunks)), Span: recipecontract.SampleSpan{Start: end, End: end}, Final: true})
	request := liveTranscriptionRequest{Model: native.Definition.ID.String()}
	var text strings.Builder
	var first, last liveTranscriptionAnswer
	for index, chunk := range sent {
		request.Chunk = chunk
		response, answer := live(handler, request)
		if response.Code != http.StatusOK || answer.Final != chunk.Final || !answer.Checkpoint.Valid() || answer.Source.Audio != chunks[0].Audio || !answer.Source.Profile.Valid() {
			t.Fatalf("chunk %d: status=%d body=%s", index, response.Code, response.Body)
		}
		if active := workspace.sessions.Snapshot().Active; active != 0 {
			t.Fatalf("chunk %d left %d leases held after its request ended", index, active)
		}
		if index == 0 {
			first = answer
		}
		text.WriteString(answer.Text)
		request.Source, request.Resume, last = &answer.Source, answer.Checkpoint, answer
	}
	if text.String() != clip.Streaming {
		t.Fatalf("the chunks' words are %q, want the stream's transcript %q", text.String(), clip.Streaming)
	}

	for _, refusal := range []struct {
		name    string
		request liveTranscriptionRequest
		says    string
	}{
		{"a chunk out of its order", liveTranscriptionRequest{Model: request.Model, Source: &first.Source, Resume: first.Checkpoint, Chunk: sent[0]}, "out-of-order"},
		{"a chunk after the stream ended", liveTranscriptionRequest{Model: request.Model, Source: &last.Source, Resume: last.Checkpoint, Chunk: sent[len(sent)-1]}, "out-of-order"},
		{"a checkpoint of another stream", liveTranscriptionRequest{Model: request.Model, Source: &recipecontract.AudioReference{Audio: chunks[1].Audio, Profile: first.Source.Profile}, Resume: first.Checkpoint, Chunk: sent[1]}, "checkpoint source differs"},
		{"a first chunk with no sound", liveTranscriptionRequest{Model: request.Model, Chunk: sent[len(sent)-1]}, "starts with a chunk of stored sound"},
		{"a model the server does not serve", liveTranscriptionRequest{Model: "recipe:sha256:" + strings.Repeat("0", 64), Chunk: sent[0]}, ""},
	} {
		if response, _ := live(handler, refusal.request); response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), refusal.says) {
			t.Errorf("%s: status=%d body=%s, want %d saying %q", refusal.name, response.Code, response.Body, http.StatusBadRequest, refusal.says)
		}
	}
	if active := workspace.sessions.Snapshot().Active; active != 0 {
		t.Fatalf("the refusals left %d leases held", active)
	}

	// A recipe with no stream of its own: unsupported, so a page transcribes the whole recording instead.
	offline := newTranscriptionHTTPFixture(t, nil)
	chunk := commitTestWave(t, offline.store, offline.wave)
	body := marshalTestJSON(t, liveTranscriptionRequest{Model: offline.workspace.program.Definition().ID.String(), Chunk: workflowruntime.AudioStreamChunk{Audio: chunk, Span: recipecontract.SampleSpan{End: 1}}})
	unsupported := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions/live", strings.NewReader(body))
	unsupported.Header.Set("Authorization", "Bearer "+testAPIKey)
	answered := httptest.NewRecorder()
	offline.handler.ServeHTTP(answered, unsupported)
	if answered.Code != http.StatusNotImplemented || !strings.Contains(answered.Body.String(), "stream is unavailable") {
		t.Fatalf("a recipe with no stream of its own: status=%d body=%s", answered.Code, answered.Body)
	}
}

// commitTestWave stores a waveform as a file, as the intake stores a page's recorded chunk, and answers its id.
func commitTestWave(t *testing.T, store artifact.Repository, wave []byte) artifact.ID {
	t.Helper()
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, wave))(t)
	testcheck.Must(artifact.Publish(t.Context(), store, artifact.Batch{Key: "live/wave/" + id.String(),
		Contents: []artifact.Content{{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(wave)), MediaType: "audio/wav"}, Data: wave}}}))(t)
	return id
}
