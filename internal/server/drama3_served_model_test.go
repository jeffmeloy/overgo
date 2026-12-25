//go:build modeltest

package server

import (
	"encoding/json"
	"maps"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode"

	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
)

// TestServedDrama3Speech has Drama 3 read a line through /v1/audio/speech, activated where it lies in a store of the
// test's own, and a second line in the voice of the first, named as BookStudio names a voice's recording. A speech
// recognizer writes down the words of both. The line asked again is the store's answer. How near each part of the model
// lies to llama.cpp's is TestDrama3AgainstLlama's.
func TestServedDrama3Speech(t *testing.T) {
	// Serial: the text model takes a third of the card.
	const listens, listenBytes = "nemotron-3.5-asr-streaming-0.6b", 4 << 30
	live := testcheck.Must(dataroot.Resolve())(t)
	_, store := activated.Root(t)
	model := activated.Capability(t, store, filepath.Join(live.Models, "Drama-3-GGUF"), recipe.TaskSpeech).ID.String()
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	h := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = h.Close() })
	recognizer := testcheck.Must(mediacapability.OpenRecognizer(t.Context(), filepath.Join(live.Models, listens), listenBytes))(t)
	t.Cleanup(func() { testcheck.NoError(t, recognizer.Close()) })

	letters := func(text string) string {
		return strings.Map(func(r rune) rune {
			if unicode.IsLetter(r) {
				return unicode.ToLower(r)
			}
			return -1
		}, text)
	}
	speak := func(how, words string, more map[string]any) (artifactID string) {
		t.Helper()
		request := map[string]any{"model": model, "text": how + words, "seed": 7}
		maps.Copy(request, more)
		begun := time.Now()
		answer := serveTestRequest(h, http.MethodPost, "/v1/audio/speech", string(testcheck.Must(json.Marshal(request))(t)))
		requireStatus(t, answer, http.StatusOK)
		took := time.Since(begun)
		sound, _, err := media.DecodeAudio(t.Context(), answer.Body.Bytes(), uint64(answer.Body.Len()))
		testcheck.NoError(t, err)
		heard := testcheck.Must(media.ResampleTo(t.Context(), sound.Samples, int(sound.Format.SampleRate), recognizer.SampleRate()))(t)
		written := testcheck.Must(recognizer.Transcribe(t.Context(), speechrecognition.TranscriptionRequest{
			Audio: testcheck.Must(media.EncodeWAVPCM16(heard, recognizer.SampleRate()))(t), MaximumSamples: uint64(len(heard)), MemoryBytes: listenBytes}))(t)
		t.Logf("%v for %.1f s of sound: %s", took, float64(len(sound.Samples))/float64(sound.Format.SampleRate), written)
		if letters(written) != letters(words) {
			t.Errorf("the recognizer heard %q, not %q", written, words)
		}
		return answer.Header().Get("X-Overgo-Artifact")
	}
	const first, second = "The lighthouse keeper climbed the spiral stairs every evening.", "Nobody had lit the lamp for thirty years."
	voice := speak("[warm, low voice] ", first, nil)
	speak("[whispering] ", second, map[string]any{"reference_audio": voice, "reference_text": first})
	if again := speak("[warm, low voice] ", first, nil); again != voice {
		t.Errorf("the line asked again is %s, not the stored %s", again, voice)
	}
}
