//go:build modeltest

package server

import (
	"bytes"
	"net/http"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// Only this isolated store activates the pinned four-component recipe.
func TestServedTurboStereoReplay(t *testing.T) {
	// Serial: the four-stage recipe takes the device session for both calls.
	live := testcheck.Must(dataroot.Resolve())(t)
	_, store := activated.Root(t)
	def := activated.Capability(t, store, live.ResolveModelPath("Ace-Step1.5"), recipe.TaskAudioGeneration)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	h := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = h.Close() })
	input := `{"model":"` + def.ID.String() + `","caption":"Instrumental chamber jazz, pizzicato cello, felt piano and brushed snare.","duration":30,"bpm":112,"keyscale":"C minor","seed":40219,"instrumental":true}`
	var held []byte
	var id string
	for attempt := range 2 {
		start := time.Now()
		response := serveTestRequest(h, http.MethodPost, "/v1/audio/generations", input)
		if response.Code != http.StatusOK {
			t.Fatalf("status %d: %.500s", response.Code, response.Body.String())
		}
		data := response.Body.Bytes()
		artifactID := response.Header().Get("X-Overgo-Artifact")
		t.Log(attempt, time.Since(start), artifactID, len(data))
		if attempt == 0 {
			decoded, _, err := media.DecodeAudio(t.Context(), data, 2*48000*30)
			if err != nil || decoded.Format.Channels != 2 || decoded.Format.SampleRate != 48000 || len(decoded.Samples) != 2*48000*30 || artifactID == "" {
				t.Fatal(decoded.Format, err)
			}
			held, id = bytes.Clone(data), artifactID
		} else if id != artifactID || !bytes.Equal(data, held) {
			t.Fatal("recorded stereo changed")
		}
	}
}
