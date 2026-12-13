package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/bookstudio/director"
)

func TestCanonicalParlourFixturePassesContinuityAudit(t *testing.T) {
	p, _ := loadParlourDirectionFixture(t)
	p.Config.UseSparseAttention = true
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	rep := ValidateScreenplayContinuity(p)
	if !rep.Pass || len(rep.Issues) != 0 {
		t.Fatalf("expected canonical parlour fixture to pass with 0 issues, got pass=%v issues=%+v", rep.Pass, rep.Issues)
	}
}

func TestScreenplayContinuityDetectsVanishingCastFlipAndAutoRepairs(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.DryRun = true
	cfg.UseSparseAttention = true
	p := &Project{
		ID:       "proj-cont-test",
		Title:    "The Monkey's Paw — Broken Draft",
		Config:   cfg,
		VRAMPlan: DeriveVRAMPlan(cfg),
		Characters: []CharacterCard{
			{ID: "char-mr-white", Name: "Mr. White"},
			{ID: "char-herbert", Name: "Herbert White"},
			{ID: "char-mrs-white", Name: "Mrs. White"},
			{ID: "char-morris", Name: "Sergeant-Major Morris"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Parlour",
			Scenes: []Scene{{
				ID: "ch1-sc1", Index: 1, Title: "Parlour",
				Shots: []Shot{
					{ID: "ch1-sc1-sh01", Index: 1, Mode: "t2v", TransitionIn: "dissolve", CharacterIDs: []string{"char-mr-white", "char-herbert"}, SpeakerID: "char-mr-white", DialogText: "Hark at the wind! That is the worst of living so far out.", TargetSeconds: 5.5},
					// Defect 1: 180-deg axis flip [herbert, mr-white] on continuous_latent
					// Defect 2: rushed pacing (14 words in 2.5s)
					{ID: "ch1-sc1-sh02", Index: 2, Mode: "continue", TransitionIn: "continuous_latent", CharacterIDs: []string{"char-herbert", "char-mr-white"}, SpeakerID: "char-herbert", DialogText: "Mate! Look at the chess board Father you never saw the knight coming at all.", TargetSeconds: 2.5},
					// Defect 3: speaker_not_in_shot (char-mrs-white missing from character_ids)
					{ID: "ch1-sc1-sh03", Index: 3, Mode: "continue", TransitionIn: "match_cut", CharacterIDs: []string{"char-mr-white"}, SpeakerID: "char-mrs-white", DialogText: "Never mind dear, perhaps you will win the next one.", TargetSeconds: 5.0},
					// Defect 4: char-herbert vanishes in sh03, sh04, sh05 without exiting!
					{ID: "ch1-sc1-sh04", Index: 4, Mode: "continue", TransitionIn: "match_cut", CharacterIDs: []string{"char-morris", "char-mr-white"}, SpeakerID: "char-morris", DialogText: "To look at, it is just an ordinary little paw.", TargetSeconds: 5.5},
					{ID: "ch1-sc1-sh05", Index: 5, Mode: "continue", TransitionIn: "continuous_latent", CharacterIDs: []string{"char-morris", "char-mr-white"}, SpeakerID: "char-morris", DialogText: "He put a spell on it so three men could have three wishes.", TargetSeconds: 6.0},
				},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("Save: %v", err)
	}

	before := ValidateScreenplayContinuity(p)
	codes := map[string]bool{}
	for _, iss := range before.Issues {
		codes[iss.Code] = true
	}
	for _, want := range []string{"axis_flip", "rushed_pacing", "speaker_not_in_shot", "vanishing_character"} {
		if !codes[want] {
			t.Fatalf("expected continuity issue %q, got %+v", want, before.Issues)
		}
	}

	runner := NewRunner(store)
	repaired, res, err := runner.AutoRepairScriptContinuity(context.Background(), p.ID)
	if err != nil {
		t.Fatalf("AutoRepairScriptContinuity: %v", err)
	}
	if len(res.EditsApplied) == 0 {
		t.Fatal("expected deterministic edits applied")
	}
	if !res.After.Pass || len(res.After.Issues) != 0 {
		t.Fatalf("expected 0 issues after auto-repair, got pass=%v issues=%+v", res.After.Pass, res.After.Issues)
	}
	sh2 := repaired.Chapters[0].Scenes[0].Shots[1]
	if sh2.CharacterIDs[0] != "char-mr-white" || sh2.CharacterIDs[1] != "char-herbert" {
		t.Fatalf("expected sh02 axis order restored, got %v", sh2.CharacterIDs)
	}
	sh5 := repaired.Chapters[0].Scenes[0].Shots[4]
	if !strings.Contains(strings.Join(sh5.BackgroundCharacterIDs, ","), "char-herbert") {
		t.Fatalf("expected Herbert preserved in sh05 background_character_ids, got %v", sh5.BackgroundCharacterIDs)
	}
	if !strings.Contains(sh5.DirectorPrompt, "Herbert White") {
		t.Fatalf("expected recompiled DirectorPrompt for sh05 to carry background room continuity for Herbert")
	}
}

func TestM6ScriptEditFixFrameRepairRangeAndTakeCompingHTTP(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	srv := NewServer(store, runner, DefaultConfig())
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Create and run a DryRun project through video_render so attempts exist.
	p, err := store.Create("M6 Test", "Mr. White and Herbert played chess by the fire. Morris arrived with the paw.", DefaultConfig())
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := runner.RunSync(context.Background(), p.ID, StageScreenPlan); err != nil {
		t.Fatalf("RunSync: %v", err)
	}
	p, err = store.Load(p.ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	shID := p.Chapters[0].Scenes[0].Shots[0].ID
	origTake := p.Chapters[0].Scenes[0].Shots[0].SelectedAttemptID

	// 1. GET /continuity
	resp, err := http.Get(ts.URL + "/api/projects/" + p.ID + "/continuity")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /continuity failed: %v status=%v", err, resp)
	}
	resp.Body.Close()

	// 2. POST /script-edit (part of movie edit step)
	seBody := `{"dialog_text":"Hark at the storm wind outside!","background_character_ids":["char-mrs-white"],"target_seconds":5.5}`
	resp, err = http.Post(ts.URL+"/api/projects/"+p.ID+"/shots/"+shID+"/script-edit", "application/json", bytes.NewBufferString(seBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /script-edit failed: %v", err)
	}
	resp.Body.Close()

	// 3. POST /fix-frame (M6 keyframe-first repair)
	ffBody := `{"time_sec":2.4,"instruction":"keep the wooden chess knight cleanly gripped in Herbert's right hand"}`
	resp, err = http.Post(ts.URL+"/api/projects/"+p.ID+"/shots/"+shID+"/fix-frame", "application/json", bytes.NewBufferString(ffBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /fix-frame failed: %v", err)
	}
	var ffOut struct {
		FixFrame FixFrame `json:"fix_frame"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&ffOut)
	resp.Body.Close()
	if ffOut.FixFrame.ID == "" || ffOut.FixFrame.RepairedImagePath == "" {
		t.Fatalf("expected FixFrame generated, got %+v", ffOut.FixFrame)
	}

	// 4. POST /repair-range (M6 surgical [In, Out] range repair using the verified FixFrame)
	rrBody, _ := json.Marshal(RangeRepairRequest{
		InSec:       1.5,
		OutSec:      3.5,
		Instruction: "anchor repaired chess-hand keyframe cleanly",
		FixFrameID:  ffOut.FixFrame.ID,
	})
	resp, err = http.Post(ts.URL+"/api/projects/"+p.ID+"/shots/"+shID+"/repair-range", "application/json", bytes.NewReader(rrBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /repair-range failed: %v", err)
	}
	var rrOut struct {
		Attempt ShotAttempt `json:"attempt"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&rrOut)
	resp.Body.Close()
	if rrOut.Attempt.Kind != "range_edit" || rrOut.Attempt.FixFramePath == "" || rrOut.Attempt.RangeEndSec <= rrOut.Attempt.RangeStartSec {
		t.Fatalf("expected M6 range_edit attempt with fix frame and span, got %+v", rrOut.Attempt)
	}

	// 5. POST /select-take (DAW-style non-destructive switch back to original take)
	stBody, _ := json.Marshal(map[string]string{"attempt_id": origTake})
	resp, err = http.Post(ts.URL+"/api/projects/"+p.ID+"/shots/"+shID+"/select-take", "application/json", bytes.NewReader(stBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /select-take failed: %v", err)
	}
	var switched Project
	_ = json.NewDecoder(resp.Body).Decode(&switched)
	resp.Body.Close()
	if switched.Chapters[0].Scenes[0].Shots[0].SelectedAttemptID != origTake {
		t.Fatalf("expected non-destructive switch back to %q, got %q", origTake, switched.Chapters[0].Scenes[0].Shots[0].SelectedAttemptID)
	}
}

func TestFullMonkeysPawThreeActScreenplayZeroIssues(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("examples", "monkeys_paw_full_screenplay.json"))
	if err != nil {
		t.Fatalf("read monkeys_paw_full_screenplay.json: %v", err)
	}
	var fx struct {
		Title      string          `json:"title"`
		Characters []CharacterCard `json:"characters"`
		Locations  []AssetCard     `json:"locations"`
		Chapters   []Chapter       `json:"chapters"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("unmarshal full screenplay: %v", err)
	}
	cfg := DefaultConfig()
	cfg.Width = 960
	cfg.Height = 544
	cfg.FPS = 24
	cfg.UseSparseAttention = true
	p := &Project{
		ID:         "monkeys-paw-full-3act",
		Title:      fx.Title,
		Config:     cfg,
		VRAMPlan:   DeriveVRAMPlan(cfg),
		Characters: fx.Characters,
		Locations:  fx.Locations,
		Chapters:   fx.Chapters,
	}

	rep := ValidateScreenplayContinuity(p)
	if !rep.Pass || len(rep.Issues) != 0 {
		t.Fatalf("expected full 3-act screenplay to pass with 0 continuity/direction issues, got pass=%v errors=%d warns=%d issues=%+v",
			rep.Pass, rep.ErrorCount, rep.WarningCount, rep.Issues)
	}
	if rep.TotalShots != 30 {
		t.Fatalf("expected 30 total shots across 3 acts, got %d", rep.TotalShots)
	}
	if rep.TotalDuration < 180 || rep.TotalDuration > 260 {
		t.Fatalf("expected ~3-4.3 min dramatic runtime, got %.1fs", rep.TotalDuration)
	}

	// Verify every single shot compiles cleanly through M5 CompileSceneDirection + H3 TwoPassDirect!
	compiledTotal := 0
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			compiled, issues := CompileSceneDirection(p, sc)
			if len(issues) != 0 {
				t.Fatalf("scene %s direction issues: %+v", sc.ID, issues)
			}
			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				if compiled[sh.ID] == nil {
					t.Fatalf("missing compiled StageScene for %s", sh.ID)
				}
				sh.StageBlocking = compiled[sh.ID]
				req := buildDirectRequest(p, sc, sh)
				res, err := director.TwoPassDirect(context.Background(), nil, req)
				if err != nil || res.PromptText == "" {
					t.Fatalf("TwoPassDirect failed for %s: err=%v", sh.ID, err)
				}
				compiledTotal++
			}
		}
	}
	if compiledTotal != 30 {
		t.Fatalf("expected all 30 shots compiled, got %d", compiledTotal)
	}
}

func TestImportBuiltinFullScreenplayEndpointAndYedpExport(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.UseSparseAttention = true
	runner := NewRunner(store)
	srv := NewServer(store, runner, cfg)

	p, err := store.Create("The Monkey's Paw — Full 3-Act", "W.W. Jacobs", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/import-screenplan", strings.NewReader(`{"example_id":"monkeys-paw-full-3act"}`))
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("import-screenplan status=%d body=%s", w.Code, w.Body.String())
	}
	var importRes struct {
		Project    Project          `json:"project"`
		Continuity ContinuityReport `json:"continuity"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &importRes); err != nil {
		t.Fatalf("decode import response: %v", err)
	}
	if !importRes.Continuity.Pass || importRes.Continuity.TotalShots != 30 {
		t.Fatalf("expected pass with 30 shots, got pass=%v shots=%d issues=%+v",
			importRes.Continuity.Pass, importRes.Continuity.TotalShots, importRes.Continuity.Issues)
	}
	if importRes.Project.StageStatus[StageScreenPlan].Status != StatusCompleted {
		t.Fatalf("expected StageScreenPlan completed, got %+v", importRes.Project.StageStatus[StageScreenPlan])
	}

	// Verify Yedp 3D Action Director export works on the prop-handoff shot ch1-sc2-sh05!
	yReq := httptest.NewRequest(http.MethodGet, "/api/projects/"+p.ID+"/shots/ch1-sc2-sh05/yedp", nil)
	yW := httptest.NewRecorder()
	srv.ServeHTTP(yW, yReq)
	if yW.Code != http.StatusOK {
		t.Fatalf("yedp export status=%d body=%s", yW.Code, yW.Body.String())
	}
	if !strings.Contains(yW.Body.String(), "prop-paw") {
		t.Fatalf("expected prop-paw in Yedp export for ch1-sc2-sh05, got %s", yW.Body.String())
	}
}
