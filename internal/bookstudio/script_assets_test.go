package bookstudio

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestScreenplayAssetsExactStalenessAndZeroRerenderCheckpointUndo(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.UseSparseAttention = true
	runner := NewRunner(store)
	srv := NewServer(store, runner, cfg)

	p, err := store.Create("The Monkey's Paw — Assets Test", "W.W. Jacobs", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	// Import the canonical 3-act screenplay via HTTP.
	req := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/import-screenplan", strings.NewReader(`{"example_id":"monkeys-paw-full-3act"}`))
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("import failed: %d %s", w.Code, w.Body.String())
	}

	// Verify Table Read passes with 0 errors and 0 warnings across all 30 shots!
	trReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/table-read", nil)
	trW := httptest.NewRecorder()
	srv.ServeHTTP(trW, trReq)
	if trW.Code != http.StatusOK {
		t.Fatalf("table-read failed: %d %s", trW.Code, trW.Body.String())
	}
	var tr TableReadReport
	if err := json.Unmarshal(trW.Body.Bytes(), &tr); err != nil {
		t.Fatalf("decode table-read: %v", err)
	}
	if !tr.Pass || tr.ErrorCount != 0 || tr.WarningCount != 0 {
		t.Fatalf("expected full 3-act table-read 0 errors / 0 warnings, got pass=%v err=%d warn=%d findings=%+v",
			tr.Pass, tr.ErrorCount, tr.WarningCount, tr.Findings)
	}
	if tr.TotalAssets != 10 {
		t.Fatalf("expected 10 screenplay assets (5 chars + 4 sets + 1 prop), got %d", tr.TotalAssets)
	}

	// Verify shot @asset resolution and VideoContinuity inheritance on ch1-sc2-sh05 (Morris + Mr. White + @paw).
	asReq := httptest.NewRequest(http.MethodGet, "/api/projects/"+p.ID+"/shots/ch1-sc2-sh05/assets", nil)
	asW := httptest.NewRecorder()
	srv.ServeHTTP(asW, asReq)
	if asW.Code != http.StatusOK {
		t.Fatalf("shot assets status=%d body=%s", asW.Code, asW.Body.String())
	}
	var resolved ResolvedShotAssets
	if err := json.Unmarshal(asW.Body.Bytes(), &resolved); err != nil {
		t.Fatalf("decode shot assets: %v", err)
	}
	if !resolved.VideoContinuity || resolved.InheritedFromShot != "ch1-sc2-sh04" {
		t.Fatalf("expected VideoContinuity inherited from ch1-sc2-sh04, got %+v", resolved)
	}
	foundPaw := false
	for _, b := range resolved.Bindings {
		if b.Handle == "@paw" && b.Kind == "prop" && b.SheetLayout == "macro_prop" {
			foundPaw = true
		}
	}
	if !foundPaw {
		t.Fatalf("expected @paw macro_prop binding in ch1-sc2-sh05, got %+v", resolved.Bindings)
	}

	// Simulate all 30 shots having been rendered cleanly (RenderedDigest == InputDigest).
	p, _ = store.Load(p.ID)
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			for hi := range p.Chapters[ci].Scenes[si].Shots {
				sh := &p.Chapters[ci].Scenes[si].Shots[hi]
				sh.RenderedDigest = sh.InputDigest
				sh.Stale = false
			}
		}
	}
	_ = store.Save(p)

	// Apply a Tier-2 Prompt Block Assist on ch1-sc1-sh02 with Apply=true (creates auto Undo checkpoint!).
	paBody := `{"expected_revision":1,"scope":"block","target":"camera","style":"detailed","instruction":"subtle push-in on wooden knight","apply":true}`
	paReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/shots/ch1-sc1-sh02/prompt-assist", strings.NewReader(paBody))
	paW := httptest.NewRecorder()
	srv.ServeHTTP(paW, paReq)
	if paW.Code != http.StatusOK {
		t.Fatalf("prompt-assist status=%d body=%s", paW.Code, paW.Body.String())
	}
	var paOut struct {
		Project Project            `json:"project"`
		Assist  PromptAssistResult `json:"assist"`
	}
	if err := json.Unmarshal(paW.Body.Bytes(), &paOut); err != nil {
		t.Fatalf("decode prompt-assist: %v", err)
	}
	if !paOut.Assist.Applied || paOut.Assist.UndoCheckpointID == "" {
		t.Fatalf("expected applied assist with undo checkpoint, got %+v", paOut.Assist)
	}
	// ONLY ch1-sc1-sh02 should have gone stale — the other 29 shots stay untouched!
	if len(paOut.Assist.StaleShots) != 1 || paOut.Assist.StaleShots[0].ShotID != "ch1-sc1-sh02" {
		t.Fatalf("expected exactly ch1-sc1-sh02 stale, got %+v", paOut.Assist.StaleShots)
	}

	// Stale expected_revision must be rejected with HTTP 409 Conflict!
	conflictReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/shots/ch1-sc1-sh02/prompt-assist", strings.NewReader(paBody))
	conflictW := httptest.NewRecorder()
	srv.ServeHTTP(conflictW, conflictReq)
	if conflictW.Code != http.StatusConflict {
		t.Fatalf("expected 409 Conflict for stale expected_revision=1, got %d %s", conflictW.Code, conflictW.Body.String())
	}

	// Restore the automatic Undo checkpoint -> ch1-sc1-sh02 returns to fresh with ZERO re-render!
	undoReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/checkpoints/"+paOut.Assist.UndoCheckpointID+"/restore", nil)
	undoW := httptest.NewRecorder()
	srv.ServeHTTP(undoW, undoReq)
	if undoW.Code != http.StatusOK {
		t.Fatalf("checkpoint restore status=%d body=%s", undoW.Code, undoW.Body.String())
	}
	var undoOut struct {
		Project    Project         `json:"project"`
		StaleShots []StaleShotInfo `json:"stale_shots"`
	}
	if err := json.Unmarshal(undoW.Body.Bytes(), &undoOut); err != nil {
		t.Fatalf("decode undo: %v", err)
	}
	if len(undoOut.StaleShots) != 0 {
		t.Fatalf("expected 0 stale shots after undo checkpoint restore, got %+v", undoOut.StaleShots)
	}
}

func TestTableReadDetectsDefectsAndSplitsOversizedBeat(t *testing.T) {
	cfg := DefaultConfig()
	cfg.UseSparseAttention = true
	p := &Project{
		ID:       "defect-check",
		Config:   cfg,
		VRAMPlan: DeriveVRAMPlan(cfg),
		Characters: []CharacterCard{
			{ID: "char-a", Name: "Arthur"},
		},
		Locations: []AssetCard{
			{ID: "loc-room", Kind: "location", Name: "Parlour"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Test",
			Scenes: []Scene{{
				ID: "ch1-sc1", Index: 1, Title: "Parlour", LocationID: "loc-room",
				Shots: []Shot{
					{ID: "ch1-sc1-sh01", Index: 1, Mode: "t2v", CharacterIDs: []string{"char-a"}, SpeakerID: "char-a", TargetSeconds: 5.0, VisualPrompt: "Arthur sits by the hearth with @unknown_prop.", DialogText: "Hello there."},
					{ID: "ch1-sc1-sh02", Index: 2, Mode: "continue", ParentShotID: "ch1-sc1-sh01", TransitionIn: "continuous_latent", CharacterIDs: []string{"char-a"}, SpeakerID: "char-a", TargetSeconds: 18.0, VisualPrompt: "Arthur sits dry by the warm hearth.", DialogText: "One two three four five six seven eight nine ten eleven twelve, thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four. Twenty-five twenty-six twenty-seven twenty-eight twenty-nine thirty thirty-one thirty-two thirty-three thirty-four thirty-five thirty-six thirty-seven thirty-eight thirty-nine forty forty-one forty-two forty-three forty-four forty-five forty-six forty-seven forty-eight."},
					{ID: "ch1-sc1-sh03", Index: 3, Mode: "continue", ParentShotID: "ch1-sc1-sh02", TransitionIn: "continuous_latent", CharacterIDs: []string{"char-a"}, SpeakerID: "char-a", TargetSeconds: 5.0, VisualPrompt: "Arthur sits in pouring rain inside the parlour.", DialogText: "Still dry."},
				},
			}},
		}},
	}
	rep := RunTableRead(p)
	if rep.Pass {
		t.Fatalf("expected table-read to fail on unresolved @unknown_prop")
	}
	codes := map[string]bool{}
	for _, f := range rep.Findings {
		codes[f.Code] = true
	}
	for _, want := range []string{"unresolved_asset_handle", "beat_exceeds_render_limit", "indoor_weather_bleed"} {
		if !codes[want] {
			t.Fatalf("expected finding %q, got %+v", want, rep.Findings)
		}
	}

	// Split the oversized beat naturally instead of compressing speech!
	split, err := SplitOversizedShot(p, "ch1-sc1-sh02", 8.4)
	if err != nil || !split {
		t.Fatalf("SplitOversizedShot failed: split=%v err=%v", split, err)
	}
	if len(p.Chapters[0].Scenes[0].Shots) != 4 {
		t.Fatalf("expected 4 shots after splitting oversized beat, got %d", len(p.Chapters[0].Scenes[0].Shots))
	}
	if p.Chapters[0].Scenes[0].Shots[2].ID != "ch1-sc1-sh02b" || p.Chapters[0].Scenes[0].Shots[2].ParentShotID != "ch1-sc1-sh02" {
		t.Fatalf("unexpected split child shot: %+v", p.Chapters[0].Scenes[0].Shots[2])
	}
}

func TestCPUAudioPatchAndShotNLEEndpoints(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.DryRun = true
	runner := NewRunner(store)
	p, err := store.Create("NLE Test", "A short test beat.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	p.Chapters = []Chapter{{
		ID: "ch1", Index: 1,
		Scenes: []Scene{{
			ID: "ch1-sc1", Index: 1, LocationID: "loc-1",
			Shots: []Shot{{
				ID: "ch1-sc1-sh01", Index: 1, Mode: "t2v", TargetSeconds: 5.0,
				Attempts:          []ShotAttempt{{ID: "take-01", VideoPath: "video/ch1-sc1-sh01/take-01.mp4"}},
				SelectedAttemptID: "take-01",
			}},
		}},
	}}
	_ = store.Save(p)

	p2, patch, err := runner.PatchShotAudioCPU(context.Background(), p.ID, "ch1-sc1-sh01", AudioPatchRequest{
		InSec: 1.0, OutSec: 2.5, GainDB: -60, RampMs: 20, Instruction: "mute cough",
	})
	if err != nil {
		t.Fatalf("PatchShotAudioCPU: %v", err)
	}
	if patch.Kind != "audio_cpu" || !patch.Enabled || patch.GainDB != -60 {
		t.Fatalf("unexpected audio patch: %+v", patch)
	}
	if len(p2.Chapters[0].Scenes[0].Shots[0].EditStack) != 1 {
		t.Fatalf("expected 1 edit patch in EditStack")
	}

	p3, err := runner.UpdateShotNLE(p.ID, "ch1-sc1-sh01", ShotNLE{
		TrimInFrames: 6,
		VideoLane:    2,
		OverlapSwitch: &OverlapSwitch{
			Enabled:       true,
			SwitchAtFrame: 54,
			FadeFrames:    6,
			AudioFollow:   "video_on_screen",
		},
		Markers: []TimelineMarker{{Frame: 40, Label: "lid opens"}},
	}, p2.Revision)
	if err != nil {
		t.Fatalf("UpdateShotNLE: %v", err)
	}
	nle := p3.Chapters[0].Scenes[0].Shots[0].NLE
	if nle == nil || nle.TrimInFrames != 6 || nle.OverlapSwitch == nil || nle.OverlapSwitch.FadeFrames != 6 {
		t.Fatalf("unexpected ShotNLE: %+v", nle)
	}
}

func TestPacingAndRenderLimitAgreementAcrossFullScreenplay(t *testing.T) {
	res, err := BuiltinScreenplan("monkeys-paw-full-3act")
	if err != nil {
		t.Fatalf("BuiltinScreenplan: %v", err)
	}
	cfg := DefaultConfig()
	cfg.Width = 960
	cfg.Height = 544
	cfg.FPS = 24
	cfg.UseSparseAttention = true
	plan := DeriveVRAMPlan(cfg)
	maxFrames, maxSec := DeriveSegmentLimitSeconds(cfg, plan)
	if (maxFrames-5)%17 != 0 {
		t.Fatalf("expected H3 17k+5 grid frame limit, got %d", maxFrames)
	}
	if maxSec <= 8.0 {
		t.Fatalf("expected L4 sparse grid limit > 8.0s, got %.2fs", maxSec)
	}

	p := &Project{
		ID:         "pacing-agreement",
		Config:     cfg,
		VRAMPlan:   plan,
		Characters: res.Characters,
		Locations:  res.Locations,
		Chapters:   res.Chapters,
	}
	cont := ValidateScreenplayContinuity(p)
	tr := RunTableRead(p)
	if !cont.Pass || len(cont.Issues) != 0 {
		t.Fatalf("continuity audit failed: %+v", cont.Issues)
	}
	if !tr.Pass || len(tr.Findings) != 0 || len(tr.OversizedShots) != 0 {
		t.Fatalf("table read disagreed with audit: %+v", tr.Findings)
	}

	// Verify measured TTS duration supersedes word-count estimator cleanly.
	longSpeech := Shot{ID: "measured-shot", DialogText: "Short.", TargetSeconds: 4.5, MeasuredAudioSec: 5.2}
	sp := DeriveShotPacing(longSpeech, cfg, plan)
	if !sp.MeasuredSpeech || !sp.IsRushed || sp.MinComfortableSec < 6.0 {
		t.Fatalf("expected measured 5.2s speech + 1.0s pad to flag rushed at 4.5s, got %+v", sp)
	}
	// Verify every shot in the 30-shot screenplay agrees across DeriveShotPacing, audit, and table read.
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				got := DeriveShotPacing(sh, cfg, plan)
				if got.IsRushed || got.ExceedsRenderLimit {
					t.Fatalf("shot %s failed unified DeriveShotPacing: %+v", sh.ID, got)
				}
			}
		}
	}
}

func TestBackgroundCastReceivesCharacterCardsAndFixedRoomPositions(t *testing.T) {
	res, err := BuiltinScreenplan("monkeys-paw-full-3act")
	if err != nil {
		t.Fatalf("BuiltinScreenplan: %v", err)
	}
	cfg := DefaultConfig()
	cfg.UseSparseAttention = true
	p := &Project{
		ID:         "cards-and-room-pos",
		Config:     cfg,
		VRAMPlan:   DeriveVRAMPlan(cfg),
		Characters: res.Characters,
		Locations:  res.Locations,
		Chapters:   res.Chapters,
	}
	for i := range p.Characters {
		p.Characters[i].TurnaroundSheetPath = "assets/" + p.Characters[i].ID + "_card.png"
	}
	for i := range p.Locations {
		if p.Locations[i].Kind == "location" {
			p.Locations[i].GridSheetPath = "assets/" + p.Locations[i].ID + "_grid2x2.png"
		} else {
			p.Locations[i].ImagePath = "assets/" + p.Locations[i].ID + ".png"
		}
	}
	sc := &p.Chapters[0].Scenes[0]
	sh1 := &sc.Shots[0] // Mr. White & Herbert foreground, Mrs. White in background_character_ids!
	req := buildDirectRequest(p, sc, sh1)

	foundMrsWhiteCard := false
	for _, b := range req.Bindings {
		if b.Label == "Mrs. White" && b.ImagePath == "assets/char-mrs-white_card.png" {
			foundMrsWhiteCard = true
		}
	}
	if !foundMrsWhiteCard {
		t.Fatalf("expected Mrs. White turnaround Character Card bound in ch1-sc1-sh01 even when in background_character_ids; got bindings=%+v", req.Bindings)
	}
	if !strings.Contains(req.BlockingNote, "FIXED ROOM POSITIONS OF EVERY PERSON") || !strings.Contains(req.BlockingNote, "armchair_hearth") {
		t.Fatalf("expected fixed room positions in BlockingNote, got:\n%s", req.BlockingNote)
	}
	if !strings.Contains(sh1.VisualPrompt, "Room positions:") {
		t.Fatalf("expected explicit room positions in screenplay visual_prompt, got: %s", sh1.VisualPrompt)
	}
	// Verify turnaround card prompt strips outdoor weather/rain words cleanly.
	for _, c := range p.Characters {
		pr := buildCharacterTurnaroundPrompt(c)
		if strings.Contains(strings.ToLower(pr), "rain-slicked") {
			t.Fatalf("character turnaround prompt for %s still contains rain-slicked: %s", c.ID, pr)
		}
	}
}
