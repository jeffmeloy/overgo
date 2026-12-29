//go:build modeltest

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

func TestServedFantasiSong(t *testing.T) {
	// Serial: exercise the same isolated activation across both device jobs.
	live := testcheck.Must(dataroot.Resolve())(t)
	_, store := activated.Root(t)
	def := activated.Capability(t, store, live.ResolveModelPath("Ace-Step1.5"), recipe.TaskAudioGeneration)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	h := testcheck.Must(New(Config{APIKey: testAPIKey, Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = h.Close() })
	base := "/local-ai/" + def.ID.DigestHex() + "/"
	input := `{"caption":"Warm chamber pop with a soft alto vocal, brushed drums and muted guitar.","duration":30,"lyrics":"[Verse]\nI found a little piece of June\nFolded in my winter coat\nA yellow ticket for the noon\nCrossing on the riverboat\n[Chorus]\nTurn the pocket inside out\nSummer tumbles on the ground","vocal_language":"en"}`
	started := time.Now()
	var plans []json.RawMessage
	testcheck.NoError(t, json.Unmarshal(songResult(t, h, base, submitMusic(t, h, base+"lm", input)), &plans))
	if len(plans) != 1 {
		t.Fatal("expected one plan")
	}
	var song struct {
		Codes  string `json:"audio_codes"`
		Lyrics string
	}
	testcheck.NoError(t, json.Unmarshal(plans[0], &song))
	if strings.Count(song.Codes, ",") != 149 || !strings.Contains(song.Lyrics, "piece of June") {
		t.Fatal("missing 5 Hz plan or lyrics")
	}
	t.Log("planning", time.Since(started))
	if n := len(storedServingObservations(t, store)); n != 0 {
		t.Fatalf("planning alone recorded %d audio generations", n)
	}
	started = time.Now()
	mp3 := fantasiMP3(t, songResult(t, h, base, submitMusic(t, h, base+"synth", string(plans[0]))))
	t.Log("render and encode", time.Since(started), len(mp3))
	if obs := storedServingObservations(t, store); len(obs) != 1 || obs[0].Resources.PeakDeviceBytes == 0 {
		t.Fatal("expected one measured audio generation", obs)
	}
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	pcm := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Args: []string{"-v", "error", "-f", "mp3", "-i", "pipe:0", "-f", "s16le", "pipe:1"}, Stdin: bytes.NewReader(mp3)}))(t)
	// Allow MP3 encoder delay and padding of two frames.
	if len(pcm) < 30*48000*4 || len(pcm) > (30*48000+2*1152)*4 || bytes.Equal(pcm, make([]byte, len(pcm))) {
		t.Fatal("invalid decoded song", len(pcm))
	}
}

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
		if n := len(storedServingObservations(t, store)); n != 1 {
			t.Fatalf("after request %d got %d synthesis observations", attempt+1, n)
		}
	}
}
