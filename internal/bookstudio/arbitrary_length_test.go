package bookstudio

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// TestArbitraryLengthStoryPlansEveryActAndBeat verifies that BookStudio splits and plans
// an entire multi-act story of arbitrary length (here: the full embedded W. W. Jacobs'
// "The Monkey's Paw" across all 3 Roman-numeral acts) without silently dropping prose,
// even if a small LLM under-emits shots on some chunks.
func TestArbitraryLengthStoryPlansEveryActAndBeat(t *testing.T) {
	var fullStory string
	for _, ex := range BuiltinExamples() {
		if ex.ID == "monkeys-paw-full" {
			fullStory = ex.BookText
			break
		}
	}
	if fullStory == "" {
		t.Fatal("missing built-in monkeys-paw-full example")
	}

	// 1. Verify SplitBookChapters recognizes Roman-numeral acts (I., II., III.) and preserves all beats.
	chunks := SplitBookChaptersWithBeatWords(fullStory, 8, 0)
	if len(chunks) < 10 {
		t.Fatalf("expected >= 10 chunks for full 3-act Monkey's Paw, got %d", len(chunks))
	}
	totalBeats := 0
	sawPartII, sawPartIII := false, false
	for _, ch := range chunks {
		totalBeats += len(ch.Beats)
		if strings.HasPrefix(ch.Title, "Part II") {
			sawPartII = true
		}
		if strings.HasPrefix(ch.Title, "Part III") {
			sawPartIII = true
		}
	}
	if !sawPartII || !sawPartIII {
		t.Fatalf("expected Part II and Part III to be detected in chunks")
	}
	// Also verify standalone Roman-numeral act headings ("I.", "II.", "III.").
	romanChunks := SplitBookChaptersWithBeatWords("I.\nStormy parlor.\n\nII.\nMorning sun.\n\nIII.\nMidnight knock.", 4, 0)
	if len(romanChunks) != 3 {
		t.Fatalf("expected 3 Roman-numeral chunks, got %d", len(romanChunks))
	}
	if totalBeats < 80 {
		t.Fatalf("expected >= 80 prose beats across full story, got %d", totalBeats)
	}
	// Verify cinematic beat coalescing preserves 100% of words across all 3 parts while grouping
	// short dialogue replies into cohesive film shots (~18-28 shots at targetBeatWords=200).
	coalesced := SplitBookChaptersWithBeatWords(fullStory, 10, 200)
	coalBeats := 0
	coalWords := 0
	for _, ch := range coalesced {
		coalBeats += len(ch.Beats)
		for _, b := range ch.Beats {
			coalWords += len(strings.Fields(b))
		}
	}
	if coalBeats < 15 || coalBeats > 30 {
		t.Fatalf("expected 15-30 coalesced cinematic beats for full Monkey's Paw, got %d", coalBeats)
	}
	if coalWords < 3800 {
		t.Fatalf("coalescing must preserve all story words, got %d", coalWords)
	}

	// 2. Simulate a small LLM that only emits 1 shot per chunk (testing our full-beat coverage guarantee
	// and rolling character-bible deduplication across arbitrary-length multi-chunk calls).
	var llmCalls atomic.Int32
	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Header().Set("X-Overgo-Swap-Proxy", "Qwen4-35B-A3B-Q8_0")
			writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
		case "/v1/chat/completions":
			n := llmCalls.Add(1)
			// Return only 1 shot per chunk so BookStudio's beat-coverage fill must cover every remaining beat.
			planJSON, _ := json.Marshal(ScreenPlanResult{
				Characters: []CharacterCard{
					{ID: "local-1", Name: "Mr. White", Description: "Elderly father at Laburnam Villa", VisualPrompt: "elderly Victorian gentleman by firelight"},
					{ID: "local-2", Name: "Sergeant-Major Morris", Description: "Weather-beaten soldier", VisualPrompt: "veteran British officer with dark eyes"},
				},
				Locations: []AssetCard{
					{ID: "loc-a", Kind: "location", Name: "Laburnam Villa Parlor", VisualPrompt: "stormy Victorian parlor with chess board and warm fire"},
				},
				Chapters: []Chapter{{
					ID: "ch1", Index: 1, Title: "Chunk",
					Scenes: []Scene{{
						ID: "sc1", Index: 1, LocationID: "loc-a",
						Shots: []Shot{{
							ID: "sh1", Index: 1, Mode: "t2v",
							VisualPrompt: "Stormy Victorian parlor firelight",
							CharacterIDs: []string{"local-1"}, SpeakerID: "local-1",
							DialogText: "Hark at the wind!", TargetSeconds: 4.5,
						}},
					}},
				}},
			})
			_ = n
			writeJSON(w, http.StatusOK, map[string]any{
				"choices": []map[string]any{{"message": map[string]string{"content": string(planJSON)}}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockLLM.Close()

	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.DryRun = false
	cfg.OvergoURL = mockLLM.URL
	cfg.MaxShotsPerChap = 8
	proj, err := store.Create("The Monkey's Paw Full Novel Test", fullStory, cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	backend := NewOvergoHTTPBackend(store)
	plan, err := backend.GenerateScreenPlan(context.Background(), proj)
	if err != nil {
		t.Fatalf("GenerateScreenPlan full story: %v", err)
	}

	if int(llmCalls.Load()) != len(chunks) {
		t.Fatalf("expected 1 LLM call per chunk (%d), got %d", len(chunks), llmCalls.Load())
	}
	// Characters must be deduplicated across all chunks.
	if len(plan.Characters) != 2 {
		t.Fatalf("expected 2 deduplicated canonical characters across %d chunks, got %d: %+v", len(chunks), len(plan.Characters), plan.Characters)
	}
	// Every single beat of the entire story must have a unique sequential shot.
	seenIDs := map[string]bool{}
	totalShots := 0
	for _, ch := range plan.Chapters {
		for _, sc := range ch.Scenes {
			for si, sh := range sc.Shots {
				totalShots++
				if seenIDs[sh.ID] {
					t.Fatalf("duplicate shot ID %q", sh.ID)
				}
				seenIDs[sh.ID] = true
				if si > 0 && sh.ParentShotID == "" {
					t.Fatalf("expected continuation parent_shot_id on shot %s", sh.ID)
				}
			}
		}
	}
	if totalShots != totalBeats {
		t.Fatalf("expected full-story shot count == total beats (%d), got %d", totalBeats, totalShots)
	}
}

func TestDefaultStackUsesQwen4Drama3AndMiniMaxH3(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.LLMModel != "Qwen4-35B-A3B-Q8_0" || cfg.VLMModel != "Qwen4-35B-A3B-Q8_0" {
		t.Fatalf("expected default LLM/VLM to be Qwen4-35B-A3B-Q8_0, got llm=%q vlm=%q", cfg.LLMModel, cfg.VLMModel)
	}
	if cfg.TTSModel != "drama-3" {
		t.Fatalf("expected default TTS to be drama-3, got %q", cfg.TTSModel)
	}
	if cfg.VideoEngine != EngineMiniMaxH3Ref2VA {
		t.Fatalf("expected default VideoEngine to be minimax-h3-ref2va, got %q", cfg.VideoEngine)
	}
	// Verify VRAM plan cleanly scales Qwen4 Q8_0 + Drama 3 + MiniMax H3 across 8 / 16 / 24 / 48 GB.
	for _, vram := range []float64{8, 16, 24, 48} {
		c := cfg
		c.VRAMBudgetGB = vram
		vp := DeriveVRAMPlan(c)
		if len(vp.Stages) < 5 {
			t.Fatalf("vram=%.0fGB missing stages", vram)
		}
		if vram <= 24 && !vp.Stages[0].BlockStreaming {
			t.Fatalf("vram=%.0fGB expected Qwen4-35B-A3B Q8_0 to enable host-Engram + LRU MoE streaming", vram)
		}
		if vram >= 48 && vp.Stages[0].BlockStreaming {
			t.Fatalf("vram=%.0fGB expected Qwen4-35B-A3B Q8_0 to fit fully resident", vram)
		}
	}
}
