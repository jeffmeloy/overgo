package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/bookstudio/director"
)

func buildContinuousWorldTestProject(vramGB float64) *Project {
	cfg := DefaultConfig()
	cfg.VRAMBudgetGB = vramGB
	cfg.Width = 960
	cfg.Height = 544
	cfg.FPS = 24
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.UseSparseAttention = true
	cfg.ContinuationOverlapRatio = 0.50

	return &Project{
		ID:       "world-compile-test",
		Title:    "Continuous World Bible Test",
		Config:   cfg,
		VRAMPlan: DeriveVRAMPlan(cfg),
		Characters: []CharacterCard{
			{ID: "char-mr-white", Handle: "@mr_white", Name: "Mr. White", SlotIndex: 1},
			{ID: "char-herbert", Handle: "@herbert", Name: "Herbert White", SlotIndex: 2},
			{ID: "char-mrs-white", Handle: "@mrs_white", Name: "Mrs. White", SlotIndex: 3},
		},
		Locations: []AssetCard{
			{ID: "loc-parlour-night", Handle: "@parlour_night", Kind: "location", Name: "Laburnam Villa Parlour"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Act I",
			Scenes: []Scene{{
				ID: "ch1-sc1", Index: 1, Title: "The Chess Game and the Storm", LocationID: "loc-parlour-night",
				World: &SceneWorld{
					Architecture:      "1902 Victorian parlour: roaring coal hearth centered on rear wall beneath carved mahogany mantel and landscape oil painting; wooden chess table center foreground; floral wingback armchair beside hearth; rain-lashed leaded windows flanking mantel; dark paneled mahogany door far-right.",
					LightingPhysics:   "Lit strictly by flickering warm amber coal hearth firelight and twin brass wall sconces balanced against cold blue storm moonlight through the leaded glass.",
					PeriodRules:       "Strictly 1902 Victorian period: NO overhead electric lights, NO recessed ceiling fixtures.",
					AmbientSoundscape: "roaring coal fire crackling steadily, winter gale rattling leaded panes, soft rhythmic click of wooden knitting needles, distant mantel clock ticking",
					AtmosphereArc:     "cozy domestic warmth gradually tightening into expectant stillness as heavy boots approach the garden gate",
					BackgroundRoutines: map[string]string{
						"char-mrs-white": "seated in her floral wingback armchair knitting calmly beside the hearth, occasionally glancing warmly toward husband and son",
						"char-herbert":   "leaning comfortably across the chess table studying the white king and his black knight",
					},
					SharedMotifs: []string{"raindrops streaming down blue leaded panes", "warm orange coal-fire shadows dancing across wallpaper"},
				},
				Beats: []StoryBeat{
					{
						ID: "b01", Kind: "atmosphere", DurationSec: 3.5,
						VisualBeat:   "Firelight flickers across the mahogany chessboard while wind lashes the blue leaded panes.",
						WorldCue:     "Coal embers pop softly in the grate as shadows sway over the landscape oil painting.",
						CharacterIDs: []string{"char-mr-white", "char-herbert"}, BackgroundCharacterIDs: []string{"char-mrs-white"},
						AssetRefs:  []string{"@mr_white", "@herbert", "@mrs_white", "@parlour_night"},
						EntryState: "Warm firelit parlour wide two-shot across chessboard.", ExitState: "Mr. White frowning at trapped king.",
					},
					{
						ID: "b02", Kind: "dialogue", DurationSec: 5.5, SpeakerID: "char-mr-white",
						DialogText:     "Hark at the wind! That is the worst of living so far out.",
						VocalDirection: "warm gravelly 60-year-old British baritone",
						VisualBeat:     "Mr. White frowns down at his trapped king and glances ruefully toward the storm window.",
						CharacterIDs:   []string{"char-mr-white", "char-herbert"}, BackgroundCharacterIDs: []string{"char-mrs-white"},
						AssetRefs:  []string{"@mr_white", "@herbert", "@mrs_white", "@parlour_night"},
						EntryState: "Mr. White frowning at trapped king.", ExitState: "Herbert hovering fingers over chess knight.",
					},
					{
						ID: "b03", Kind: "dialogue", DurationSec: 5.5, SpeakerID: "char-herbert",
						DialogText:     "Mate! Look at the board, Father — you never saw the knight coming!",
						VocalDirection: "bright witty 24-year-old British tenor",
						VisualBeat:     "Herbert leans forward, sets his wooden chess knight cleanly onto the winning square, and grins warmly.",
						CharacterIDs:   []string{"char-mr-white", "char-herbert"}, BackgroundCharacterIDs: []string{"char-mrs-white"},
						AssetRefs:  []string{"@mr_white", "@herbert", "@mrs_white", "@parlour_night"},
						EntryState: "Herbert hovering fingers over chess knight.", ExitState: "Mr. White laughing in affectionate defeat.",
					},
					{
						ID: "b03b", Kind: "reaction", DurationSec: 3.0,
						VisualBeat:   "A sudden gust rattles the rain-streaked leaded panes while Mrs. White chuckles gently over her knitting.",
						WorldCue:     "Coal flames flare amber across the chessboard.",
						CharacterIDs: []string{"char-mr-white", "char-herbert"}, BackgroundCharacterIDs: []string{"char-mrs-white"},
						AssetRefs:  []string{"@mr_white", "@herbert", "@mrs_white", "@parlour_night"},
						EntryState: "Mr. White laughing in affectionate defeat.", ExitState: "Mrs. White lifting her gaze warmly.",
					},
					{
						ID: "b04", Kind: "dialogue", DurationSec: 7.0, SpeakerID: "char-mrs-white",
						DialogText:     "Never mind, dear, perhaps you will win the next one. Listen — there is the gate! Sergeant-Major Morris at last.",
						VocalDirection: "gentle crisp 58-year-old English matron shifting to attentive alertness",
						VisualBeat:     "Mrs. White smiles warmly from her floral hearth armchair, then stills her knitting needles as boots crunch outside.",
						WorldCue:       "Iron garden gate clangs faintly beneath the howling storm wind.",
						CharacterIDs:   []string{"char-mrs-white"}, BackgroundCharacterIDs: []string{"char-mr-white", "char-herbert"},
						AssetRefs:  []string{"@mrs_white", "@mr_white", "@herbert", "@parlour_night"},
						EntryState: "Mr. White laughing in affectionate defeat.", ExitState: "All three glancing toward the mahogany parlour door.",
					},
					{
						ID: "b05", Kind: "dialogue", DurationSec: 6.5, SpeakerID: "char-mr-white",
						DialogText:     "Come in out of that storm, Morris — there is a warm fire waiting!",
						VocalDirection: "warm welcoming 60-year-old British baritone",
						VisualBeat:     "Mr. White rises briskly from his chess chair and walks to the far-right mahogany door reaching for the brass doorknob.",
						CharacterIDs:   []string{"char-mr-white", "char-herbert"}, BackgroundCharacterIDs: []string{"char-mrs-white"},
						AssetRefs:  []string{"@mr_white", "@herbert", "@mrs_white", "@parlour_night"},
						EntryState: "All three glancing toward the mahogany parlour door.", ExitState: "Mr. White at mahogany door turning brass doorknob.",
					},
				},
			}},
		}},
	}
}

func TestCompileContinuousScenesAdaptsToVRAMAndSharesWorldBible(t *testing.T) {
	// 1. On 24 GB Colab L4 (15.08s first clip + 7.79s net continuation clips on top of 7.29s last-half seed),
	// 31.0s of 6 sequential beats packs cleanly into 4 continuous clips (14.5s + 3.0s? -> 14.5s, 3.0s, 7.0s, 6.5s)!
	pL4 := buildContinuousWorldTestProject(24.0)
	repL4 := CompileContinuousScenesToClips(pL4)
	if repL4.TotalBeats != 6 {
		t.Fatalf("expected 6 total beats, got %d", repL4.TotalBeats)
	}
	if repL4.CompiledClips < 3 || repL4.CompiledClips > 4 {
		t.Fatalf("expected 24GB L4 to pack 31s of beats into 3-4 continuous clips, got %d (%+v)", repL4.CompiledClips, repL4)
	}
	if repL4.ContinuousJoins != repL4.CompiledClips-1 {
		t.Fatalf("expected %d continuous_latent joins inside Scene 1, got %d", repL4.CompiledClips-1, repL4.ContinuousJoins)
	}
	if repL4.OverlapFrames != 175 {
		t.Fatalf("expected 175f (7.29s) half-clip overlap on L4, got %d", repL4.OverlapFrames)
	}
	shotsL4 := pL4.Chapters[0].Scenes[0].Shots
	if shotsL4[1].Mode != "continue" || shotsL4[1].TransitionIn != "continuous_latent" || shotsL4[1].ParentShotID != shotsL4[0].ID {
		t.Fatalf("expected second clip to chain via continuous_latent from first clip, got %+v", shotsL4[1])
	}
	for _, sh := range shotsL4 {
		if !strings.Contains(sh.VisualPrompt, "NO recessed ceiling fixtures") {
			t.Fatalf("expected shared SceneWorld period guardrails in clip %s prompt, got %q", sh.ID, sh.VisualPrompt)
		}
		if !strings.Contains(sh.Soundscape, "roaring coal fire crackling steadily") {
			t.Fatalf("expected shared SceneWorld ambient soundscape in clip %s, got %q", sh.ID, sh.Soundscape)
		}
	}
	// Verify buildDirectRequest also injects the full SHARED SCENE WORLD BIBLE block including background routines.
	req := buildDirectRequest(pL4, &pL4.Chapters[0].Scenes[0], &shotsL4[0])
	if !strings.Contains(req.BlockingNote, "SHARED SCENE WORLD BIBLE") || !strings.Contains(req.BlockingNote, "knitting calmly beside the hearth") {
		t.Fatalf("expected buildDirectRequest to inject SceneWorld + background routines, got %q", req.BlockingNote)
	}
	if tr := RunTableRead(pL4); !tr.Pass {
		t.Fatalf("expected compiled L4 continuous screenplay to pass TableRead, got %+v", tr)
	}

	// 2. On 48 GB RTX 4090 D + 64 GB RAM (~20.75s max segment), the EXACT SAME 6 beats pack into just 2 ultra-long clips!
	p4090 := buildContinuousWorldTestProject(48.0)
	p4090.Config.HostRAMGB = 64.0
	rep4090 := CompileContinuousScenesToClips(p4090)
	if rep4090.MaxSegmentSec <= repL4.MaxSegmentSec {
		t.Fatalf("expected 48GB GPU max segment (%.2fs) > 24GB L4 (%.2fs)", rep4090.MaxSegmentSec, repL4.MaxSegmentSec)
	}
	if rep4090.CompiledClips != 2 || p4090.Chapters[0].Scenes[0].Shots[0].TargetSeconds < 17.0 {
		t.Fatalf("expected 48GB GPU to pack into 2 clips (clip1>=17s), got %d clips (clip1=%.2fs)", rep4090.CompiledClips, p4090.Chapters[0].Scenes[0].Shots[0].TargetSeconds)
	}

	// 3. On 16 GB GPU (~5s max segment), the EXACT SAME screenplay automatically slices into 5 smaller clips!
	p16 := buildContinuousWorldTestProject(16.0)
	rep16 := CompileContinuousScenesToClips(p16)
	if rep16.CompiledClips <= repL4.CompiledClips {
		t.Fatalf("expected 16GB GPU to slice into more clips than 24GB L4, got 16GB=%d vs L4=%d", rep16.CompiledClips, repL4.CompiledClips)
	}
}

func TestCompileClipsHTTPEndpoint(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	srv := NewServer(store, NewRunner(store), DefaultConfig())
	proj := buildContinuousWorldTestProject(24.0)
	if err := store.Save(proj); err != nil {
		t.Fatalf("Save: %v", err)
	}
	body, _ := json.Marshal(map[string]any{"vram_budget_gb": 24.0, "continuation_overlap_ratio": 0.50})
	req := httptest.NewRequest(http.MethodPost, "/api/projects/"+proj.ID+"/compile-clips", bytes.NewReader(body))
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /compile-clips status=%d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Compile   ClipCompileReport `json:"compile"`
		TableRead TableReadReport   `json:"table_read"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Compile.CompiledClips < 3 || !resp.TableRead.Pass {
		t.Fatalf("unexpected compile response: %+v", resp)
	}
}

func TestImportMonkeysPawV4MasterPreservesPerClipAttributes(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.VRAMBudgetGB = 24.0
	cfg.HostRAMGB = 53.0
	cfg.UseSparseAttention = true
	cfg.UseMotionContext = true
	cfg.ContinuationOverlapRatio = 0

	masterPath := filepath.Join("examples", "monkeys_paw_v4_master.json")
	p, compRep, contRep, err := ImportMasterScreenplay(store, masterPath, cfg)
	if err != nil {
		t.Fatalf("ImportMasterScreenplay: %v", err)
	}
	if compRep.OverlapFrames != 22 {
		t.Fatalf("expected compact 22f Motion Context overlap, got %d", compRep.OverlapFrames)
	}
	if compRep.CompiledClips < 13 || compRep.CompiledClips > 17 {
		t.Fatalf("expected 13-17 continuous 11-14s clips on L4, got %d (%+v)", compRep.CompiledClips, compRep)
	}
	if !contRep.Pass || contRep.ErrorCount != 0 {
		t.Fatalf("expected v4 master to pass continuity gate with 0 errors, got %+v", contRep)
	}
	if contRep.WarningCount != 0 {
		t.Fatalf("expected v4 master to have 0 warnings (clean-frame hygiene & pacing), got %d: %+v", contRep.WarningCount, contRep.Issues)
	}

	// Verify Clip 1 merges Beat 1 (Mr. White) + Beat 2 (Herbert) while preserving
	// multi-speaker DialogueTurns, ActorPositions, PerformanceBeats, EntryState, ExitState, and Soundscape.
	sc0 := &p.Chapters[0].Scenes[0]
	sh0 := &sc0.Shots[0]
	if len(sh0.DialogueTurns) != 2 {
		t.Fatalf("expected 2 multi-speaker DialogueTurns in Clip 1, got %d (%+v)", len(sh0.DialogueTurns), sh0.DialogueTurns)
	}
	if sh0.DialogueTurns[0].SpeakerID != "char-mr-white" || sh0.DialogueTurns[1].SpeakerID != "char-herbert" {
		t.Fatalf("unexpected speaker order in Clip 1: %+v", sh0.DialogueTurns)
	}
	if len(sh0.ActorPositions) < 3 {
		t.Fatalf("expected 3 explicit ActorPositions in Clip 1, got %d", len(sh0.ActorPositions))
	}
	if len(sh0.PerformanceBeats) < 2 {
		t.Fatalf("expected chronological PerformanceBeats in Clip 1, got %d", len(sh0.PerformanceBeats))
	}
	if sh0.EntryState == "" || sh0.ExitState == "" {
		t.Fatalf("expected explicit EntryState and ExitState on Clip 1")
	}

	// Bind voice paths so <Audio 1>/<Audio 2> fire and verify deterministic 6-section H3 prompt compilation.
	p.Characters[0].TurnaroundSheetPath = "assets/char-mr-white_card.png"
	p.Characters[0].VoiceAudioPath = "assets/char-mr-white_voice.wav"
	p.Characters[1].TurnaroundSheetPath = "assets/char-herbert_card.png"
	p.Characters[1].VoiceAudioPath = "assets/char-herbert_voice.wav"
	req := buildDirectRequest(p, sc0, sh0)
	res, err := director.TwoPassDirect(context.Background(), nil, req)
	if err != nil {
		t.Fatalf("TwoPassDirect: %v", err)
	}
	for _, want := range []string{"<Audio 1>", "<Audio 2>", "(S1)", "(S2)", "By the closing frame,", "wooden tap"} {
		if !strings.Contains(res.PromptText, want) {
			t.Fatalf("expected compiled H3 prompt to contain %q, got:\n%s", want, res.PromptText)
		}
	}

	md := FormatScreenplayReviewMarkdown(p, contRep)
	for _, want := range []string{"World Architecture:", "Continuity:", "Room Positions:", "Performance Beats (Chronological):"} {
		if !strings.Contains(md, want) {
			t.Fatalf("expected Markdown review to contain %q", want)
		}
	}
}

func TestSceneCanonicalCharacterIDsStayLockedAcrossSpeakerRotation(t *testing.T) {
	p := &Project{
		ID: "canonical-cast-test",
		Characters: []CharacterCard{
			{ID: "char-morris", Name: "Sergeant-Major Morris", TurnaroundSheetPath: "assets/morris.png"},
			{ID: "char-mr-white", Name: "Mr. White", TurnaroundSheetPath: "assets/mr_white.png"},
			{ID: "char-herbert", Name: "Herbert White", TurnaroundSheetPath: "assets/herbert.png"},
		},
		Locations: []AssetCard{
			{ID: "loc-parlour", Kind: "location", Name: "Parlour", ImagePath: "assets/parlour.png"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Act I",
			Scenes: []Scene{{
				ID: "sc1", Index: 1, Title: "Morris and the Paw", LocationID: "loc-parlour",
				SceneState: &SceneState{
					PresentCharacterIDs: []string{"char-morris", "char-mr-white", "char-herbert"},
				},
				Shots: []Shot{
					{
						ID: "sc1-sh01", Mode: "t2v", TargetSeconds: 12,
						CharacterIDs:           []string{"char-morris", "char-mr-white"},
						BackgroundCharacterIDs: []string{"char-herbert"},
						SpeakerID:              "char-morris",
						DialogText:             "Twenty-one years in India.",
					},
					{
						// Speaker rotates to Herbert first; canonical <Subject 1/2/3> MUST NOT reshuffle!
						ID: "sc1-sh02", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 10,
						CharacterIDs:           []string{"char-herbert", "char-morris"},
						BackgroundCharacterIDs: []string{"char-mr-white"},
						SpeakerID:              "char-herbert",
						DialogText:             "Why do you keep it?",
					},
				},
			}},
		}},
	}
	sc := &p.Chapters[0].Scenes[0]
	req1 := buildDirectRequest(p, sc, &sc.Shots[0])
	req2 := buildDirectRequest(p, sc, &sc.Shots[1])

	charLabels := func(req director.DirectRequest) []string {
		var out []string
		for _, b := range req.Bindings {
			if b.Role == director.RoleCharacter {
				out = append(out, b.Label)
			}
		}
		return out
	}
	got1 := strings.Join(charLabels(req1), ",")
	got2 := strings.Join(charLabels(req2), ",")
	want := "Sergeant-Major Morris,Mr. White,Herbert White"
	if got1 != want || got2 != want {
		t.Fatalf("expected locked scene subject order %q across shots, got sh01=%q sh02=%q", want, got1, got2)
	}
}

func TestCompileClipsRespectsExplicitCutsAndDepartedActorBreaks(t *testing.T) {
	cfg := DefaultConfig()
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.VRAMBudgetGB = 24.0
	cfg.HostRAMGB = 53.0
	cfg.UseSparseAttention = true
	cfg.ContinuationOverlapRatio = 0.50

	p := &Project{
		ID:       "cut-break-test",
		Config:   cfg,
		VRAMPlan: DeriveVRAMPlan(cfg),
		Characters: []CharacterCard{
			{ID: "char-mr-white", Name: "Mr. White"},
			{ID: "char-herbert", Name: "Herbert White"},
			{ID: "char-mrs-white", Name: "Mrs. White"},
		},
		Locations: []AssetCard{
			{ID: "loc-parlour", Kind: "location", Name: "Parlour"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Act II",
			Scenes: []Scene{{
				ID: "sc1", Index: 1, Title: "Breakfast and Departure", LocationID: "loc-parlour",
				Beats: []StoryBeat{
					{
						ID: "b1", Kind: "dialogue", DurationSec: 10.0,
						SpeakerID: "char-herbert", DialogText: "Good morning, I am off to work now.",
						VisualBeat:          "Herbert waves goodbye and walks out the far-right parlour door.",
						CharacterIDs:        []string{"char-herbert", "char-mr-white", "char-mrs-white"},
						ExitingCharacterIDs: []string{"char-herbert"},
					},
					{
						// Herbert is gone; compiler MUST break to fresh t2v match_cut rather than dragging Herbert across overlap!
						ID: "b2", Kind: "dialogue", DurationSec: 11.0,
						SpeakerID: "char-mrs-white", DialogText: "There is a stranger standing at the garden gate.",
						VisualBeat:   "Mrs. White looks out the window beside Mr. White.",
						CharacterIDs: []string{"char-mrs-white", "char-mr-white"},
					},
					{
						// Explicit reverse_angle cut MUST also start a fresh t2v root clip!
						ID: "b3", Kind: "dialogue", DurationSec: 11.0, TransitionIn: "reverse_angle",
						SpeakerID: "char-mr-white", DialogText: "Ask him in at once.",
						VisualBeat:   "Mr. White turns toward the parlour door.",
						CharacterIDs: []string{"char-mr-white", "char-mrs-white"},
					},
				},
			}},
		}},
	}
	rep := CompileContinuousScenesToClips(p)
	shots := p.Chapters[0].Scenes[0].Shots
	if len(shots) != 3 {
		t.Fatalf("expected 3 fresh t2v shots, got %d (%+v)", len(shots), rep)
	}
	if rep.ContinuousJoins != 0 {
		t.Fatalf("expected 0 continuous_latent joins across exit & explicit cut boundaries, got %d", rep.ContinuousJoins)
	}
	if shots[1].Mode != "t2v" || shots[1].TransitionIn != "match_cut" {
		t.Fatalf("expected departed-actor shot to break to t2v/match_cut, got mode=%s tr=%s", shots[1].Mode, shots[1].TransitionIn)
	}
	if shots[2].Mode != "t2v" || shots[2].TransitionIn != "reverse_angle" {
		t.Fatalf("expected explicit reverse_angle beat to emit t2v/reverse_angle, got mode=%s tr=%s", shots[2].Mode, shots[2].TransitionIn)
	}
}

func TestContinuityFlagsDeepContinueChainAndDepartedContinue(t *testing.T) {
	cfg := DefaultConfig()
	cfg.ContinuationOverlapRatio = 0.50
	p := &Project{
		ID:     "deep-chain-lint",
		Config: cfg,
		Characters: []CharacterCard{
			{ID: "char-a", Name: "Alice"},
			{ID: "char-b", Name: "Bob"},
		},
		Locations: []AssetCard{{ID: "loc-1", Kind: "location", Name: "Room"}},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Act I",
			Scenes: []Scene{{
				ID: "sc1", Index: 1, Title: "Long Chain", LocationID: "loc-1",
				Shots: []Shot{
					{ID: "sh1", Mode: "t2v", TargetSeconds: 12, VisualPrompt: "Alice and Bob talk.", CharacterIDs: []string{"char-a", "char-b"}, ExitingCharacterIDs: []string{"char-b"}},
					{ID: "sh2", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 8, VisualPrompt: "Alice stands alone.", CharacterIDs: []string{"char-a"}},
					{ID: "sh3", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 8, VisualPrompt: "Alice pours tea.", CharacterIDs: []string{"char-a"}},
					{ID: "sh4", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 8, VisualPrompt: "Alice sits down.", CharacterIDs: []string{"char-a"}},
				},
			}},
		}},
	}
	rep := ValidateScreenplayContinuity(p)
	hasDeep, hasDeparted := false, false
	for _, iss := range rep.Issues {
		if iss.Code == "continue_chain_too_deep" && iss.ShotID == "sh4" {
			hasDeep = true
		}
		if iss.Code == "departed_actor_in_continue" && iss.ShotID == "sh2" {
			hasDeparted = true
		}
	}
	if !hasDeep || !hasDeparted {
		t.Fatalf("expected continue_chain_too_deep and departed_actor_in_continue warnings, got %+v", rep.Issues)
	}
}

func TestImportMonkeysPawV6MasterLowCutAndScreenplayFocus(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.VRAMBudgetGB = 24.0
	cfg.HostRAMGB = 53.0
	cfg.UseSparseAttention = true
	cfg.UseMotionContext = false
	cfg.ContinuationOverlapRatio = 0 // standard 5-frame closed-lip tail anchor within scenes

	masterPath := filepath.Join("examples", "monkeys_paw_v6_master.json")
	p, compRep, contRep, err := ImportMasterScreenplay(store, masterPath, cfg)
	if err != nil {
		t.Fatalf("ImportMasterScreenplay(v6): %v", err)
	}
	if compRep.OverlapFrames != 5 {
		t.Fatalf("expected compact 5f closed-lip tail anchor overlap, got %d", compRep.OverlapFrames)
	}
	if compRep.CompiledClips != 14 {
		t.Fatalf("expected 14 low-cut clips in v6 master, got %d (%+v)", compRep.CompiledClips, compRep)
	}
	if compRep.ContinuousJoins != 6 {
		t.Fatalf("expected 6 real-time continuous intra-scene joins (plus 1 explicit time-passage fade before ch2-sc1-sh02), got %d (%+v)", compRep.ContinuousJoins, compRep)
	}
	if !contRep.Pass || contRep.ErrorCount != 0 || contRep.WarningCount != 0 {
		t.Fatalf("expected v6 master to pass continuity gate with 0 errors and 0 warnings, got pass=%v errors=%d warnings=%d issues=%+v",
			contRep.Pass, contRep.ErrorCount, contRep.WarningCount, contRep.Issues)
	}

	// Verify Act II Scene 1 uses a time-passage fade-through-black between Herbert leaving for work
	// and the Maw & Meggins Representative arriving at the gate later that afternoon.
	sc4 := &p.Chapters[1].Scenes[0]
	if len(sc4.Shots) != 2 || sc4.Shots[1].Mode != "t2v" || sc4.Shots[1].TransitionIn != "fade" {
		t.Fatalf("expected Act II Scene 1 shot 2 to be a time-passage fade (mode=t2v, transition_in=fade), got %+v", sc4.Shots)
	}

	// Verify Scene 2 (Morris & Paw) stays seamlessly continuous within the room (t2v -> continue -> continue)
	// and keeps locked canonical <Subject 1..4> order (Morris, Mr. White, Herbert, Mrs. White) across all 3!
	sc2 := &p.Chapters[0].Scenes[1]
	if len(sc2.Shots) != 3 {
		t.Fatalf("expected Scene 2 to have 3 clips, got %d", len(sc2.Shots))
	}
	if sc2.Shots[0].Mode != "t2v" || sc2.Shots[1].Mode != "continue" || sc2.Shots[2].Mode != "continue" {
		t.Fatalf("expected Scene 2 to use t2v -> continue -> continue, got %s -> %s -> %s",
			sc2.Shots[0].Mode, sc2.Shots[1].Mode, sc2.Shots[2].Mode)
	}
	for i := range sc2.Shots {
		gotOrder := strings.Join(sceneCanonicalCharacterIDs(p, sc2, sc2.Shots[i]), ",")
		wantOrder := "char-morris,char-mr-white,char-herbert,char-mrs-white"
		if gotOrder != wantOrder {
			t.Fatalf("Scene 2 shot %s canonical cast drifted: got %q want %q", sc2.Shots[i].ID, gotOrder, wantOrder)
		}
	}

	// Verify upgraded screenplay.md focus sections appear cleanly.
	md := FormatScreenplayReviewMarkdown(p, contRep)
	for _, want := range []string{
		"max chain depth `2`",
		"Room Plate Geometry (`loc-parlour-night`):",
		"Locked Scene Cast Order:",
		"Subject Slots:",
		"`continue` hop #1",
		"`continue` hop #2",
	} {
		if !strings.Contains(md, want) {
			t.Fatalf("expected upgraded screenplay.md to contain %q", want)
		}
	}
}
