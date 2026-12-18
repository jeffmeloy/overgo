package bookstudio

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestBuildProjectAuditSheetsGeneratesGridsAudioAndSeamPairs(t *testing.T) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not installed")
	}
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.Width = 320
	cfg.Height = 180
	cfg.RefineWidth = 320
	cfg.RefineHeight = 180
	cfg.FPS = 24
	p, err := store.Create("Audit Sheet Test", "Test", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// Synthesize two short real MP4 clips with audible 440Hz tone so volumedetect & ffprobe run cleanly.
	makeClip := func(shotID string) string {
		rel := filepath.ToSlash(filepath.Join("video", shotID, "take-01.mp4"))
		abs, cleanRel, aErr := store.ArtifactPath(p.ID, rel)
		if aErr != nil {
			t.Fatalf("ArtifactPath: %v", aErr)
		}
		if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
			t.Fatalf("MkdirAll: %v", err)
		}
		out, err := runToolCombined(context.Background(), ffmpegPath,
			"-y", "-v", "error",
			"-f", "lavfi", "-i", "testsrc=size=320x180:rate=24:duration=1.5",
			"-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=1.5",
			"-c:v", "libx264", "-pix_fmt", "yuv420p",
			"-c:a", "aac", "-ar", "32000", "-ac", "2",
			abs,
		)
		if err != nil {
			t.Fatalf("ffmpeg synthetic clip %s: %v (%s)", shotID, err, string(out))
		}
		return cleanRel
	}

	v1 := makeClip("sc1-sh01")
	v2 := makeClip("sc1-sh02")
	p.Chapters = []Chapter{{
		ID: "ch1", Index: 1, Title: "Act I",
		Scenes: []Scene{{
			ID: "sc1", Index: 1, Title: "Scene 1",
			Shots: []Shot{
				{
					ID: "sc1-sh01", Mode: "t2v", TargetSeconds: 1.5, DialogText: "Hello there.",
					SelectedAttemptID: "take-01",
					Attempts:          []ShotAttempt{{ID: "take-01", VideoPath: v1}},
				},
				{
					ID: "sc1-sh02", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 1.5, DialogText: "General Kenobi.",
					SelectedAttemptID: "take-01",
					Attempts:          []ShotAttempt{{ID: "take-01", VideoPath: v2, GuideOverlapFrames: 5}},
				},
			},
		}},
	}}
	if err := store.Save(p); err != nil {
		t.Fatalf("Save: %v", err)
	}

	outDir := filepath.Join(t.TempDir(), "audit_out")
	rep, err := BuildProjectAuditSheets(context.Background(), store, p.ID, outDir)
	if err != nil {
		t.Fatalf("BuildProjectAuditSheets: %v", err)
	}
	if !rep.Pass || rep.AuditedClips != 2 || len(rep.MissingClips) != 0 {
		t.Fatalf("expected passing 2-clip audit report, got %+v", rep)
	}
	if len(rep.SeamSheets) != 1 {
		t.Fatalf("expected 1 seam-pair sheet, got %v", rep.SeamSheets)
	}
	for _, c := range rep.Clips {
		if c.ContactGridPath == "" || c.FullAudioPath == "" {
			t.Fatalf("expected contact grid and full audio WAV for %s, got %+v", c.ShotID, c)
		}
		if c.MeanVolumeDB <= -50 {
			t.Fatalf("expected audible tone on %s, got %.1fdB", c.ShotID, c.MeanVolumeDB)
		}
	}
	if rep.Clips[1].StartFrame != 5 {
		t.Fatalf("expected continue clip start_frame=5 from guide_overlap_frames, got %d", rep.Clips[1].StartFrame)
	}
}
