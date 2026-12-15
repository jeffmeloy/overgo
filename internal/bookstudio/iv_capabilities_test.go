package bookstudio

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDetectHardCutawaysAndH3GridSnap(t *testing.T) {
	// 120 frames steady (~0.8) with:
	// - a real hard cut at frame 48 (score 35.0, mafd[48]=20, mafd[49]=1.0)
	// - a 1-frame flash/flicker at frame 90 (score 30.0, mafd[90]=20, mafd[91]=19.5 -> must be ignored)
	scores := make([]float64, 120)
	mafd := make([]float64, 120)
	for i := range scores {
		scores[i] = 0.8
		mafd[i] = 1.0
	}
	scores[48] = 35.0
	mafd[48] = 20.0
	mafd[49] = 1.0

	scores[90] = 30.0
	mafd[90] = 20.0
	mafd[91] = 19.5

	cuts := DetectHardCutaways(scores, mafd, 24)
	if len(cuts) != 1 || cuts[0].Frame != 48 {
		t.Fatalf("expected 1 hard cut at frame 48 (flicker at 90 ignored), got %+v", cuts)
	}
	stretch := LongestCleanStretch(cuts, 120, 24)
	if stretch.StartFrame != 48 || stretch.EndFrame != 120 {
		t.Fatalf("expected longest clean stretch [48..120), got %+v", stretch)
	}
	// 72 frames -> largest 17n+5 <= 72 is 17*3+5 = 56.
	if stretch.H3SnappedFrames != 56 {
		t.Fatalf("expected H3 snapped grid 56, got %d", stretch.H3SnappedFrames)
	}
	if SnapToH3FrameGrid(20) != 0 {
		t.Fatalf("expected frames < 22 to snap to 0")
	}
}

func TestScoreTakeFromMetricsSquaredWords(t *testing.T) {
	att := ShotAttempt{ID: "att-1", VideoPath: "video/sh1.mp4", Seed: 11}
	cleanMetrics := TakeVideoMetrics{TotalFrames: 140, FPS: 24, FreezeRatio: 0.0, MeanBlur: 4.0}
	good := ScoreTakeFromMetrics(att, cleanMetrics, "I wish for two hundred pounds", "I wish for two hundred pounds")
	dropped := ScoreTakeFromMetrics(att, cleanMetrics, "I wish for two hundred pounds", "I wish")
	if good.Score <= dropped.Score+0.25 {
		t.Fatalf("expected dropped dialogue to sharply lower score: good=%.2f dropped=%.2f", good.Score, dropped.Score)
	}

	cutMetrics := cleanMetrics
	cutMetrics.Cutaways = []CutawayPoint{{Frame: 50, TimeSec: 2.08, Score: 32.0}}
	cutRep := ScoreTakeFromMetrics(att, cutMetrics, "", "")
	if cutRep.CutScore >= 0.5 || !strings.Contains(strings.Join(cutRep.Reasons, " "), "cuts away") {
		t.Fatalf("expected cutaway penalty and reason, got %+v", cutRep)
	}
}

func TestExportProjectInterchangeAllFormats(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	p := &Project{
		ID:     "nle-export-test",
		Title:  "The Monkey's Paw (15s Half-Overlap)",
		Config: DefaultConfig(),
		Chapters: []Chapter{{
			ID:    "ch1",
			Index: 1,
			Title: "Act I — Laburnam Villa",
			Scenes: []Scene{{
				ID:    "sc1",
				Title: "Chess by the Fire",
				Shots: []Shot{
					{
						ID:                "ch1-sc1-sh01",
						Mode:              "t2v",
						TargetSeconds:     6.0,
						DialogText:        "Hark at the wind.",
						SelectedAttemptID: "att-1",
						Attempts:          []ShotAttempt{{ID: "att-1", VideoPath: "video/sh01.mp4"}},
					},
					{
						ID:                "ch1-sc1-sh02",
						Mode:              "continue",
						TransitionIn:      "continuous_latent",
						TargetSeconds:     6.0,
						SelectedAttemptID: "att-1",
						Attempts:          []ShotAttempt{{ID: "att-1", VideoPath: "video/sh02.mp4", GuideOverlapFrames: 24}},
					},
				},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("store.Save: %v", err)
	}
	outDir := filepath.Join(t.TempDir(), "nle")
	rep, err := ExportProjectInterchange(store, p.ID, outDir, "all")
	if err != nil {
		t.Fatalf("ExportProjectInterchange: %v", err)
	}
	if rep.ClipCount != 2 || rep.MarkerCount != 1 || len(rep.Files) != 3 {
		t.Fatalf("unexpected interchange report: %+v", rep)
	}
	for _, f := range rep.Files {
		raw, err := os.ReadFile(f)
		if err != nil || len(raw) == 0 {
			t.Fatalf("missing exported file %s: %v", f, err)
		}
		txt := string(raw)
		switch {
		case strings.HasSuffix(f, ".edl"):
			if !strings.Contains(txt, "TITLE: The Monkey's Paw") || !strings.Contains(txt, "00:00:01:00") {
				t.Fatalf("unexpected EDL content:\n%s", txt)
			}
		case strings.HasSuffix(f, ".fcpxml"):
			if !strings.Contains(txt, `<fcpxml version="1.10">`) || !strings.Contains(txt, `chapter-marker`) {
				t.Fatalf("unexpected FCPXML content:\n%s", txt)
			}
		case strings.HasSuffix(f, "_fcp7.xml"):
			if !strings.Contains(txt, `<xmeml version="5">`) || !strings.Contains(txt, `<clipitem id="vclip-2">`) {
				t.Fatalf("unexpected FCP 7 XML content:\n%s", txt)
			}
		}
	}
}

func TestFormatDailiesNotesMarkdownPriority(t *testing.T) {
	p := &Project{ID: "d-test", Title: "The Monkey's Paw (v3)", Config: DefaultConfig()}
	entries := []DailiesTakeEntry{
		{
			ShotID: "sh01", AttemptID: "a1", Selected: true, ReelStartSec: 4.0,
			Quality: TakeQualityReport{Score: 0.96, Seed: 101, Reasons: []string{"continuous single shot"}},
		},
		{
			ShotID: "sh02", AttemptID: "a2", Selected: false, Stale: true, StaleReason: "upstream sh01 changed", ReelStartSec: 12.0, NeedsReview: true,
			Quality: TakeQualityReport{Score: 0.55, Seed: 202, Reasons: []string{"cuts away at 2.10s"}},
		},
	}
	md := FormatDailiesNotesMarkdown(p, entries, "/tmp/dailies_reel.mp4")
	if strings.Index(md, "sh02") > strings.Index(md, "sh01") {
		t.Fatalf("expected flagged shot sh02 listed before clean pass sh01:\n%s", md)
	}
	if !strings.Contains(md, "The Monkey's Paw") || strings.Contains(md, "(v3)") {
		t.Fatalf("expected cleaned display title in dailies notes:\n%s", md)
	}
}

func TestMCPServerStdioRoundTrip(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	p := &Project{
		ID:       "mcp-proj",
		Title:    "MCP Test Film",
		Revision: 1,
		Config:   DefaultConfig(),
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "sc1",
				Shots: []Shot{
					{
						ID: "sh01", Mode: "t2v", TargetSeconds: 6.0, VisualPrompt: "Candlelit Victorian parlour",
						SelectedAttemptID: "a1",
						Attempts:          []ShotAttempt{{ID: "a1", VideoPath: "v/1.mp4"}, {ID: "a2", VideoPath: "v/2.mp4"}},
					},
					{
						ID: "sh02", Mode: "continue", ParentShotID: "sh01", TransitionIn: "continuous_latent", TargetSeconds: 6.0, VisualPrompt: "Chess pieces on wooden table",
						SelectedAttemptID: "b1",
						Attempts:          []ShotAttempt{{ID: "b1", VideoPath: "v/3.mp4"}},
					},
				},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("store.Save: %v", err)
	}

	srv := NewMCPServer(store, NewRunner(store))
	reqLines := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_projects","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"pre_render_gate","arguments":{"project_id":"mcp-proj"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"discard_take","arguments":{"project_id":"mcp-proj","shot_id":"sh01","attempt_id":"a2"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"export_nle","arguments":{"project_id":"mcp-proj","format":"edl"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.ServeStdio(t.Context(), strings.NewReader(reqLines), &out); err != nil {
		t.Fatalf("ServeStdio: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 6 {
		t.Fatalf("expected 6 JSON-RPC responses (1 notification omitted), got %d:\n%s", len(lines), out.String())
	}
	for idx, ln := range lines {
		var resp map[string]any
		if err := json.Unmarshal([]byte(ln), &resp); err != nil {
			t.Fatalf("line %d invalid JSON: %v", idx, err)
		}
		if resp["error"] != nil {
			t.Fatalf("line %d unexpected RPC error: %v", idx, resp["error"])
		}
	}
}
