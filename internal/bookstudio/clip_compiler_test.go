package bookstudio

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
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
