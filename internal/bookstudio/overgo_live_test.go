package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestLiveOvergoBackendStageBatchedSwapsAndFFmpeg(t *testing.T) {
	pngBytes := makeTinyPNG(t, 64, 64)
	gifBytes := makeTinyGIF(t, 64, 64)
	wavPath := filepath.Join(t.TempDir(), "sample.wav")
	if err := writeSyntheticWAV(wavPath, 1.2, 330.0); err != nil {
		t.Fatalf("writeSyntheticWAV: %v", err)
	}
	wavBytes, err := os.ReadFile(wavPath)
	if err != nil {
		t.Fatalf("read wav: %v", err)
	}

	var mu sync.Mutex
	var swapOrder []string
	vlmImageCalls := 0
	asrCalls := 0

	mockOvergo := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
			w.Header().Set("X-Overgo-Swap-Proxy", "Qwen4-35B-A3B-Q8_0")
			writeJSON(w, http.StatusOK, map[string]any{
				"data": []map[string]string{{"id": "Qwen4-35B-A3B-Q8_0"}, {"id": "Wan2.1-T2V-1.3B"}},
			})

		case r.Method == http.MethodGet && r.URL.Path == "/catalog/models":
			writeJSON(w, http.StatusOK, map[string]any{
				"models": []map[string]string{
					{"name": "MOSS-Image-SFT"},
					{"name": "pocket-tts"},
					{"name": "LiveEdit"},
				},
			})

		case r.Method == http.MethodGet && r.URL.Path == "/health":
			if target := r.URL.Query().Get("swap"); target != "" {
				mu.Lock()
				swapOrder = append(swapOrder, target)
				mu.Unlock()
				w.Header().Set("X-Overgo-Swap-Proxy", target)
			}
			writeJSON(w, http.StatusOK, map[string]any{"ok": true})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			rawBody, _ := json.Marshal(body)
			if strings.Contains(string(rawBody), "image_url") {
				mu.Lock()
				vlmImageCalls++
				mu.Unlock()
				writeJSON(w, http.StatusOK, map[string]any{
					"choices": []map[string]any{
						{"message": map[string]string{"content": `{"pass":true,"score":0.96,"note":"character face matches sheet"}`}},
					},
				})
				return
			}
			planJSON := `{
				"characters":[{"id":"char-1","name":"Mara","description":"Navigator","visual_prompt":"Mara wearing brass-buttoned oilskin coat","voice_profile":"warm-alto","slot_index":1}],
				"locations":[{"id":"loc-1","kind":"location","name":"Harbor Pier","visual_prompt":"Rain-slicked wooden pier at night","slot_index":1}],
				"chapters":[{"id":"ch1","index":1,"title":"Chapter 1","summary":"Harbor departure","scenes":[{"id":"ch1-sc1","index":1,"title":"Pier","location_id":"loc-1","mood":"noir","shots":[
					{"id":"ch1-sc1-sh01","index":1,"mode":"t2v","visual_prompt":"Mara stands under lantern light","camera":"wide push-in","character_ids":["char-1"],"speaker_id":"char-1","dialog_text":"The tide is turning now.","target_seconds":1.2,"seed":101},
					{"id":"ch1-sc1-sh02","index":2,"mode":"continue","parent_shot_id":"ch1-sc1-sh01","visual_prompt":"Mara steps aboard the steamer","camera":"medium tracking","character_ids":["char-1"],"speaker_id":"char-1","dialog_text":"Cast off the stern line.","target_seconds":1.2,"seed":202}
				]}]}]
			}`
			writeJSON(w, http.StatusOK, map[string]any{
				"choices": []map[string]any{{"message": map[string]string{"content": planJSON}}},
			})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/images/generations":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			// Enforce real Overgo contract: response_format must be "url" (or omitted).
			if rf, _ := body["response_format"].(string); rf != "" && rf != "url" {
				writeErr(w, http.StatusBadRequest, "response_format must be url")
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"created": 123,
				"data":    []map[string]string{{"url": "/artifacts/content?id=img-1"}},
			})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/audio/speech":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write(wavBytes)

		case r.Method == http.MethodPost && r.URL.Path == "/v1/audio/transcriptions":
			mu.Lock()
			asrCalls++
			mu.Unlock()
			writeJSON(w, http.StatusOK, map[string]string{"text": "verified spoken line"})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/videos/generations":
			writeJSON(w, http.StatusOK, map[string]any{
				"created": 124,
				"data":    []map[string]string{{"url": "/artifacts/content?id=vid-1"}},
			})

		case r.Method == http.MethodGet && r.URL.Path == "/artifacts/content":
			if r.URL.Query().Get("id") == "img-1" {
				w.Header().Set("Content-Type", "image/png")
				_, _ = w.Write(pngBytes)
				return
			}
			w.Header().Set("Content-Type", "image/gif")
			_, _ = w.Write(gifBytes)

		default:
			http.NotFound(w, r)
		}
	}))
	defer mockOvergo.Close()

	// 1. Verify OvergoClient.Probe discovers swap proxy and merges /v1/models + /catalog/models.
	probe := NewOvergoClient().Probe(context.Background(), mockOvergo.URL, "")
	if !probe.Reachable || !probe.SwapProxy || len(probe.Models) < 5 {
		t.Fatalf("unexpected probe: %+v", probe)
	}

	// 2. Run the full 7-stage pipeline in LIVE Overgo HTTP mode (DryRun = false).
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	cfg := DefaultConfig()
	cfg.DryRun = false
	cfg.OvergoURL = mockOvergo.URL
	cfg.TTSModel = "pocket-tts"
	cfg.VideoEngine = EngineOvergoWan
	cfg.VideoModel = "Wan2.1-T2V-1.3B"
	cfg.Width = 160
	cfg.Height = 96
	cfg.FPS = 12
	cfg.UpscaleScale = 2
	// Attach a synthetic background music track to exercise audio-ducked FFmpeg mixing.
	musicPath := filepath.Join(t.TempDir(), "bg_music.wav")
	if err := writeSyntheticWAV(musicPath, 3.0, 146.8); err != nil {
		t.Fatalf("write music wav: %v", err)
	}
	cfg.MusicTrackPath = musicPath

	proj, err := store.Create("Live Wire Test", "Mara stepped onto the pier.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := runner.RunSync(context.Background(), proj.ID, ""); err != nil {
		t.Fatalf("RunSync live mode failed: %v", err)
	}

	loaded, err := store.Load(proj.ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Status != StatusCompleted {
		t.Fatalf("status=%q err=%q", loaded.Status, loaded.LastError)
	}

	// Verify strict stage-batched swap sequence: LLM -> Image -> VLM (cards) -> TTS -> Video -> VLM (batched shot keyframes).
	wantSwaps := []string{"Qwen4-35B-A3B-Q8_0", "MOSS-Image-SFT", "Qwen4-35B-A3B-Q8_0", "pocket-tts", "Wan2.1-T2V-1.3B", "Qwen4-35B-A3B-Q8_0"}
	if len(swapOrder) != len(wantSwaps) {
		t.Fatalf("swapOrder=%v, want %v", swapOrder, wantSwaps)
	}
	for i := range wantSwaps {
		if swapOrder[i] != wantSwaps[i] {
			t.Fatalf("swap[%d]=%q, want %q (all=%v)", i, swapOrder[i], wantSwaps[i], swapOrder)
		}
	}
	wantVLM := 1
	if _, err := exec.LookPath("ffmpeg"); err == nil {
		wantVLM = 3 // 1 character card + 2 extracted shot keyframes
	}
	if vlmImageCalls != wantVLM || asrCalls != 2 {
		t.Fatalf("vlmImageCalls=%d (want %d), asrCalls=%d (want 2)", vlmImageCalls, wantVLM, asrCalls)
	}

	// Verify synchronized SRT subtitles were generated.
	if loaded.SubtitlesPath == "" {
		t.Fatalf("expected subtitles_path to be set")
	}
	srtRaw, err := os.ReadFile(filepath.Join(store.ProjectDir(proj.ID), filepath.FromSlash(loaded.SubtitlesPath)))
	if err != nil || !strings.Contains(string(srtRaw), "The tide is turning now.") || !strings.Contains(string(srtRaw), "Cast off the stern line.") {
		t.Fatalf("unexpected SRT content: err=%v body=%q", err, string(srtRaw))
	}

	// If ffmpeg is installed locally, verify real MP4 composite & upscaled MP4 exist and are non-empty.
	if _, err := exec.LookPath("ffmpeg"); err == nil {
		if !strings.HasSuffix(loaded.CompositePath, ".mp4") || !strings.HasSuffix(loaded.UpscaledPath, ".mp4") {
			t.Fatalf("expected real .mp4 composite & upscale when ffmpeg is present, got %q / %q", loaded.CompositePath, loaded.UpscaledPath)
		}
		for _, rel := range []string{loaded.CompositePath, loaded.UpscaledPath} {
			st, err := os.Stat(filepath.Join(store.ProjectDir(proj.ID), filepath.FromSlash(rel)))
			if err != nil || st.Size() < 512 {
				t.Fatalf("expected non-empty mp4 at %s: err=%v size=%v", rel, err, st)
			}
		}
	}
}

func TestOvergoProbeIdleSwapProxy(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Overgo-Swap-Proxy", "")
		switch r.URL.Path {
		case "/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model":""}`))
		case "/catalog/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"models":[{"name":"Qwen2.5-0.5B"},{"name":"pocket-tts"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	probe := NewOvergoClient().Probe(context.Background(), srv.URL, "")
	if !probe.Reachable || !probe.SwapProxy || probe.Error != "" {
		t.Fatalf("unexpected idle swap probe: %+v", probe)
	}
	if len(probe.Models) != 2 {
		t.Fatalf("expected 2 catalog models from idle swap proxy, got %v", probe.Models)
	}
}

// TestControllingModelQwen4VideoReviewAndClosedLoopEdit verifies that the controlling model
// (Qwen4-35B-A3B-Q8_0) receives multi-image [Character Card, Location Card, Keyframe, Last Frame]
// payloads against the screenplay beat, flags a consistency finding with a concrete edit instruction,
// drives LiveEdit to correct the clip, and re-verifies ONLY the edited clip to PASS.
func TestControllingModelQwen4VideoReviewAndClosedLoopEdit(t *testing.T) {
	pngBytes := makeTinyPNG(t, 64, 64)
	gifBytes := makeTinyGIF(t, 64, 64)
	wavPath := filepath.Join(t.TempDir(), "voice.wav")
	if err := writeSyntheticWAV(wavPath, 1.0, 280.0); err != nil {
		t.Fatalf("writeSyntheticWAV: %v", err)
	}
	wavBytes, err := os.ReadFile(wavPath)
	if err != nil {
		t.Fatalf("read wav: %v", err)
	}

	var (
		mu                  sync.Mutex
		swapOrder           []string
		reviewImageCounts   []int
		editPromptsReceived []string
		sh02ReviewCalls     int
	)

	mockOvergo := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/health":
			if target := r.URL.Query().Get("swap"); target != "" {
				mu.Lock()
				swapOrder = append(swapOrder, target)
				mu.Unlock()
				w.Header().Set("X-Overgo-Swap-Proxy", target)
			}
			writeJSON(w, http.StatusOK, map[string]any{"ok": true})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
			var body struct {
				Model    string `json:"model"`
				Messages []struct {
					Content any `json:"content"`
				} `json:"messages"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			rawBody, _ := json.Marshal(body)
			sBody := string(rawBody)

			// Multimodal controlling-model shot review call:
			if strings.Contains(sBody, "SCREENPLAY BEAT") {
				imgCount := strings.Count(sBody, `"type":"image_url"`)
				mu.Lock()
				reviewImageCounts = append(reviewImageCounts, imgCount)
				isShot2 := strings.Contains(sBody, "ch1-sc1-sh02")
				var sh2Call int
				if isShot2 {
					sh02ReviewCalls++
					sh2Call = sh02ReviewCalls
				}
				mu.Unlock()

				if isShot2 && sh2Call == 1 {
					// First review flags wardrobe & lighting drift on shot 2.
					verdict := `{"pass":false,"overall_score":0.62,"character_score":0.55,"setting_score":0.70,"action_score":0.61,"findings":[{"category":"character","severity":"major","detail":"Mr. White jacket changed from tweed to modern blue hoodie"},{"category":"lighting","severity":"minor","detail":"Warm fireplace glow missing"}],"edit_instruction":"Restore Mr. White Victorian tweed jacket and crimson waistcoat from Picture 1 card with warm hearth firelight","summary":"Character wardrobe & firelight drifted from canonical cards"}`
					writeJSON(w, http.StatusOK, map[string]any{
						"choices": []map[string]any{{"message": map[string]string{"content": verdict}}},
					})
					return
				}
				verdict := `{"pass":true,"overall_score":0.94,"character_score":0.95,"setting_score":0.93,"action_score":0.94,"findings":[],"edit_instruction":"","summary":"All character cards, location card, and screenplay beat verified"}`
				writeJSON(w, http.StatusOK, map[string]any{
					"choices": []map[string]any{{"message": map[string]string{"content": verdict}}},
				})
				return
			}

			// Character card VLM check:
			if strings.Contains(sBody, "image_url") {
				writeJSON(w, http.StatusOK, map[string]any{
					"choices": []map[string]any{{"message": map[string]string{"content": `{"pass":true,"score":0.95,"note":"card ok"}`}}},
				})
				return
			}

			// Screen plan LLM call:
			planJSON := `{
				"characters":[{"id":"char-1","name":"Mr. White","description":"Elderly Victorian father","visual_prompt":"Elderly Victorian man with white beard and tweed jacket","voice_profile":"steady-baritone","slot_index":1}],
				"locations":[{"id":"loc-1","kind":"location","name":"Laburnam Villa Parlor","visual_prompt":"Rainy Victorian parlor with glowing fireplace","slot_index":1}],
				"chapters":[{"id":"ch1","index":1,"title":"Part I","summary":"Stormy chess game","scenes":[{"id":"ch1-sc1","index":1,"title":"Parlor","location_id":"loc-1","mood":"gothic warm firelight","shots":[
					{"id":"ch1-sc1-sh01","index":1,"mode":"t2v","visual_prompt":"Mr. White studies the chess board by the hearth","camera":"medium dolly","character_ids":["char-1"],"speaker_id":"char-1","dialog_text":"Hark at the wind!","target_seconds":1.0,"seed":101},
					{"id":"ch1-sc1-sh02","index":2,"mode":"continue","parent_shot_id":"ch1-sc1-sh01","visual_prompt":"Mr. White looks toward the rain-lashed window","camera":"close-up push-in","character_ids":["char-1"],"speaker_id":"char-1","dialog_text":"That is the worst of living so far out.","target_seconds":1.0,"seed":202}
				]}]}]
			}`
			writeJSON(w, http.StatusOK, map[string]any{
				"choices": []map[string]any{{"message": map[string]string{"content": planJSON}}},
			})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/images/generations":
			writeJSON(w, http.StatusOK, map[string]any{"data": []map[string]string{{"url": "/artifacts/content?id=img-1"}}})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/audio/speech":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write(wavBytes)

		case r.Method == http.MethodPost && r.URL.Path == "/v1/audio/transcriptions":
			writeJSON(w, http.StatusOK, map[string]string{"text": "Hark at the wind!"})

		case r.Method == http.MethodPost && r.URL.Path == "/v1/videos/generations":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if body["model"] == "LiveEdit" {
				mu.Lock()
				editPromptsReceived = append(editPromptsReceived, body["prompt"].(string))
				mu.Unlock()
			}
			writeJSON(w, http.StatusOK, map[string]any{"data": []map[string]string{{"url": "/artifacts/content?id=vid-1"}}})

		case r.Method == http.MethodGet && r.URL.Path == "/artifacts/content":
			if r.URL.Query().Get("id") == "img-1" {
				w.Header().Set("Content-Type", "image/png")
				_, _ = w.Write(pngBytes)
				return
			}
			w.Header().Set("Content-Type", "image/gif")
			_, _ = w.Write(gifBytes)

		default:
			http.NotFound(w, r)
		}
	}))
	defer mockOvergo.Close()

	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	cfg := DefaultConfig()
	cfg.DryRun = false
	cfg.OvergoURL = mockOvergo.URL
	cfg.LLMModel = "Qwen4-35B-A3B-Q8_0"
	cfg.VLMModel = "Qwen4-35B-A3B-Q8_0"
	cfg.TTSModel = "pocket-tts"
	cfg.VideoEngine = EngineOvergoWan
	cfg.VideoModel = "Wan2.1-T2V-1.3B"
	cfg.EditModel = "LiveEdit"
	cfg.Width = 160
	cfg.Height = 96
	cfg.FPS = 12

	proj, err := store.Create("Monkey's Paw Review Loop", "Without, the night was cold and wet.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := runner.RunSync(context.Background(), proj.ID, ""); err != nil {
		t.Fatalf("RunSync: %v", err)
	}
	loaded, err := store.Load(proj.ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Verify exact swap order including closed-loop Edit -> Qwen4 Re-Review!
	wantSwaps := []string{
		"Qwen4-35B-A3B-Q8_0", // StageScreenPlan
		"MOSS-Image-SFT",     // StageAssets (cards)
		"Qwen4-35B-A3B-Q8_0", // StageAssets (card QA)
		"pocket-tts",         // StageAudio
		"Wan2.1-T2V-1.3B",    // StageVideoRender
		"Qwen4-35B-A3B-Q8_0", // StageVideoReview (both shots)
		"LiveEdit",           // StageVideoEdit (shot 2 only)
		"Qwen4-35B-A3B-Q8_0", // StageVideoEdit re-verify (shot 2 only)
	}
	if len(swapOrder) != len(wantSwaps) {
		t.Fatalf("swapOrder=%v, want %v", swapOrder, wantSwaps)
	}
	for i := range wantSwaps {
		if swapOrder[i] != wantSwaps[i] {
			t.Fatalf("swap[%d]=%q, want %q (all=%v)", i, swapOrder[i], wantSwaps[i], swapOrder)
		}
	}

	// Must have received 3 review calls (sh01 round 1, sh02 round 1, sh02 round 2 after edit).
	if len(reviewImageCounts) != 3 {
		t.Fatalf("expected 3 controlling-model review calls, got %d (%v)", len(reviewImageCounts), reviewImageCounts)
	}
	// Each review call must attach Character Card + Location Card (and + Keyframe + LastFrame when ffmpeg exists).
	minImages := 2
	if _, err := exec.LookPath("ffmpeg"); err == nil {
		minImages = 4
	}
	for i, n := range reviewImageCounts {
		if n < minImages {
			t.Fatalf("review call %d attached %d images, want >= %d (char card + loc card + keyframes)", i, n, minImages)
		}
	}

	// LiveEdit must have received Qwen4's exact edit instruction + canonical anchor.
	if len(editPromptsReceived) != 1 || !strings.Contains(editPromptsReceived[0], "Restore Mr. White Victorian tweed jacket") {
		t.Fatalf("unexpected edit prompts: %v", editPromptsReceived)
	}

	sh2 := loaded.Chapters[0].Scenes[0].Shots[1]
	if sh2.Review == nil || !sh2.Review.Pass || sh2.Review.Round != 2 || sh2.Review.BeforeScore != 0.62 || sh2.Review.AfterScore != 0.94 {
		t.Fatalf("unexpected shot 2 post-edit review: %+v", sh2.Review)
	}
	if sh2.NeedsEdit {
		t.Fatalf("expected shot 2 NeedsEdit=false after passing Round 2 re-review")
	}
	if loaded.ReviewSummary == nil || loaded.ReviewSummary.TotalReviewed != 2 || loaded.ReviewSummary.PassedFirstPass != 1 || loaded.ReviewSummary.FlaggedForEdit != 1 || loaded.ReviewSummary.EditedShots != 1 || loaded.ReviewSummary.PassedAfterEdit != 1 {
		t.Fatalf("unexpected ReviewSummary: %+v", loaded.ReviewSummary)
	}
}

func TestOvergoClientResolvesNestedCatalogAlias(t *testing.T) {
	const (
		wanCanonical = "model:sha256:9c63000e359054f67a0b0b32079da7766e7dea62a701fd12286af9a044031592"
		wanRecipe    = "recipe:sha256:fcc9f4087cd4c41fa6aaf6ddf8d3a89379ce4c5c995fb8166b2b67e450948b7a"
		llmCanonical = "model:sha256:4fc2548db2b9b6c4c61c58393cf39fab1a11299406eb3d1374e203442cb6b2e6"
	)
	var swappedTo []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			target := r.URL.Query().Get("swap")
			swappedTo = append(swappedTo, target)
			if target == llmCanonical {
				w.Header().Set("X-Overgo-Swap-Proxy", llmCanonical)
				writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
				return
			}
			http.Error(w, "model swap: requested model unavailable", http.StatusUnprocessableEntity)
		case "/catalog/models":
			writeJSON(w, http.StatusOK, map[string]any{
				"models": []map[string]any{
					{
						"model":        wanCanonical,
						"location":     "/content/overgo_data/models/Wan2.1-T2V-1.3B/vae/wan_2.1_vae.safetensors",
						"verification": "verified",
						"capabilities": []map[string]any{
							{"task": "video-gen", "recipe": wanRecipe, "tier": "verified"},
						},
					},
					{
						"model":        llmCanonical,
						"location":     "/content/overgo_data/models/Qwen4-35B-A3B-Q8_0/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
						"verification": "verified",
					},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := NewOvergoClient()
	// 1. Media-only Wan2.1 capability must resolve to its recipe ID WITHOUT triggering an inference child swap!
	swapped, err := client.EnsureModel(context.Background(), srv.URL, "", "Wan2.1-T2V-1.3B")
	if err != nil || swapped || len(swappedTo) != 0 {
		t.Fatalf("EnsureModel on media-only Wan2.1 should not swap child: swapped=%v err=%v swappedTo=%v", swapped, err, swappedTo)
	}
	if got := client.ResolveMediaRecipe(context.Background(), srv.URL, "", "Wan2.1-T2V-1.3B", "video-gen"); got != wanRecipe {
		t.Fatalf("ResolveMediaRecipe=%q, want %q", got, wanRecipe)
	}
	// 2. Inference model in nested directory must resolve via /catalog/models and swap cleanly!
	swapped, err = client.EnsureModel(context.Background(), srv.URL, "", "Qwen4-35B-A3B-Q8_0")
	if err != nil || !swapped {
		t.Fatalf("EnsureModel on nested LLM failed: swapped=%v err=%v (attempts=%v)", swapped, err, swappedTo)
	}
	if got := client.ResolveModel("Qwen4-35B-A3B-Q8_0"); got != llmCanonical {
		t.Fatalf("ResolveModel=%q, want %q", got, llmCanonical)
	}
}

func TestSingleCurlyQuoteDialogExtractionAndPocketTTSVoiceMap(t *testing.T) {
	got := extractDialogOrNarration("‘Hark at the wind,’ said Mr. White.")
	if got != "Hark at the wind," {
		t.Fatalf("extractDialogOrNarration=%q, want %q", got, "Hark at the wind,")
	}
	if v := mapPocketTTSVoice("steady-baritone"); v != "george" {
		t.Fatalf("mapPocketTTSVoice(steady-baritone)=%q, want george", v)
	}
	if v := mapPocketTTSVoice("warm-alto"); v != "alba" {
		t.Fatalf("mapPocketTTSVoice(warm-alto)=%q, want alba", v)
	}
}

func makeTinyPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: 40, G: 90, B: 140, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func makeTinyGIF(t *testing.T, w, h int) []byte {
	t.Helper()
	pal := color.Palette{color.RGBA{20, 30, 60, 255}, color.RGBA{90, 180, 240, 255}}
	g := &gif.GIF{}
	for frame := 0; frame < 4; frame++ {
		im := image.NewPaletted(image.Rect(0, 0, w, h), pal)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if (x+frame*8)%16 < 8 {
					im.SetColorIndex(x, y, 1)
				}
			}
		}
		g.Image = append(g.Image, im)
		g.Delay = append(g.Delay, 8)
	}
	var buf bytes.Buffer
	if err := gif.EncodeAll(&buf, g); err != nil {
		t.Fatalf("gif.EncodeAll: %v", err)
	}
	return buf.Bytes()
}

func TestParseShotReviewVerdictTruncatedJSON(t *testing.T) {
	truncated := "```json\n{\n  \"pass\": false,\n  \"overall_score\": 0.72,\n  \"character_score\": 0.85,\n  \"setting_score\": 0.80,\n  \"action_score\": 0.55,\n  \"findings\": [\n    {\"category\": \"action\", \"severity\": \"major\", \"detail\": \"Herbert did not place the knight firmly on the board.\"},\n    {\"category\": \"character\", \"severity\": \"minor\", \"detail\": \"Wait this string got clipped by max_tok"
	v, ok := parseShotReviewVerdict(truncated)
	if !ok {
		t.Fatal("expected partial JSON recovery to succeed on truncated Qwen4 review")
	}
	if v.Pass == nil || *v.Pass {
		t.Fatalf("expected explicit pass=false to survive truncation, got %v", v.Pass)
	}
	if v.OverallScore != 0.72 || v.CharacterScore != 0.85 || v.SettingScore != 0.80 || v.ActionScore != 0.55 {
		t.Fatalf("unexpected recovered scores: %+v", v)
	}
	if len(v.Findings) != 1 || v.Findings[0].Category != "action" || v.Findings[0].Severity != "major" {
		t.Fatalf("expected 1 complete finding recovered, got %+v", v.Findings)
	}
}
