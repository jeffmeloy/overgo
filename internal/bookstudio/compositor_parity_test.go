package bookstudio

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestRenderTitleCardImageDeterministicPixelDigest(t *testing.T) {
	spec := TitleCardSpec{
		Kind:     "opening",
		PresetID: "victorian_gothic",
		Kicker:   "W.W. JACOBS",
		Title:    "THE MONKEY'S PAW",
		Subtitle: "ACT I — LABURNAM VILLA",
		Lines:    []string{"DIRECTED BY OVERGO BOOKSTUDIO"},
		Width:    320,
		Height:   180,
	}
	img1, d1 := RenderTitleCardImage(spec)
	img2, d2 := RenderTitleCardImage(spec)
	if d1 == "" || d1 != d2 {
		t.Fatalf("expected identical deterministic title card digest, got %q vs %q", d1, d2)
	}
	if !bytes.Equal(img1.Pix, img2.Pix) {
		t.Fatalf("expected byte-identical rendered RGBA pixels")
	}
	spec.PresetID = "noir"
	_, d3 := RenderTitleCardImage(spec)
	if d3 == d1 {
		t.Fatalf("expected different digest for noir preset, got identical %q", d3)
	}
}

func TestComputeSegmentFingerprintDependencySensitivity(t *testing.T) {
	prof := DefaultMasterEncodeProfile()
	it := ShotTimelineItem{ShotID: "s1", DurationSec: 4.0, TransitionIn: "cut"}
	next := &ShotTimelineItem{ShotID: "s2", TransitionIn: "continuous_latent"}
	fp1 := ComputeSegmentFingerprint(1344, 768, 24, it, next, prof)
	fp2 := ComputeSegmentFingerprint(1344, 768, 24, it, next, prof)
	if fp1 != fp2 {
		t.Fatalf("expected stable fingerprint, got %s vs %s", fp1, fp2)
	}
	nextChanged := &ShotTimelineItem{ShotID: "s2", TransitionIn: "dissolve"}
	fp3 := ComputeSegmentFingerprint(1344, 768, 24, it, nextChanged, prof)
	if fp3 == fp1 {
		t.Fatalf("expected neighbor transition change to alter segment fingerprint")
	}
	itTrimmed := it
	itTrimmed.TrimStartSec = 0.25
	fp4 := ComputeSegmentFingerprint(1344, 768, 24, itTrimmed, next, prof)
	if fp4 == fp1 {
		t.Fatalf("expected trim change to alter segment fingerprint")
	}
}

func TestPreRenderGateRejectsInvalidTransitionModeAndFlagsSubtitleOverflow(t *testing.T) {
	p := &Project{
		ID:     "proj-gate",
		Config: DefaultConfig(),
		Characters: []CharacterCard{
			{ID: "c1", Name: "Mr. White", Handle: "@mr_white"},
		},
		Locations: []AssetCard{
			{ID: "l1", Name: "Parlour", Handle: "@parlour"},
		},
		Chapters: []Chapter{{
			ID: "ch1", Index: 1, Title: "Act I",
			Scenes: []Scene{{
				ID: "ch1-sc1", LocationID: "l1",
				Shots: []Shot{{
					ID:            "ch1-sc1-sh01",
					Mode:          "bogus_mode",
					TransitionIn:  "wipe_typo",
					TargetSeconds: 6.0,
					CharacterIDs:  []string{"c1"},
					SpeakerID:     "c1",
					VisualPrompt:  "@mr_white sits in @parlour.",
					DialogText:    "This intentionally very long Victorian speech exceeds the two-line broadcast subtitle safe limit so the pre-GPU linter catches it early.",
				}},
			}},
		}},
	}
	p.Config.BurnSubtitles = true
	gate, err := RunPreRenderGate(p)
	if err == nil || gate.Pass {
		t.Fatalf("expected RunPreRenderGate failure on bogus mode/transition, got pass=%v err=%v", gate.Pass, err)
	}
	codes := map[string]bool{}
	for _, iss := range gate.Continuity.Issues {
		codes[iss.Code] = true
	}
	for _, want := range []string{"invalid_transition", "invalid_mode", "subtitle_overflow"} {
		if !codes[want] {
			t.Fatalf("expected continuity issue %q, got %+v", want, gate.Continuity.Issues)
		}
	}
}

func TestCompositeWithSegmentCacheTitleCardsParityAndShareTeasers(t *testing.T) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not installed on host")
	}
	if _, err := LookTool("ffprobe"); err != nil {
		t.Skip("ffprobe not installed on host")
	}
	tmp := t.TempDir()
	workDir := filepath.Join(tmp, "work")
	outMP4 := filepath.Join(tmp, "master.mp4")
	outSRT := filepath.Join(tmp, "master.srt")

	items := []ShotTimelineItem{
		{ShotID: "sh01", DurationSec: 1.0, DialogText: "Hark at the wind!"},
		{ShotID: "sh02", DurationSec: 1.0, DialogText: "Mate!"},
	}
	opts := CompositeOptions{
		Profile: EncodeProfile{
			VideoPreset:     "ultrafast",
			VideoCRF:        24,
			VideoProfile:    "high",
			AudioSampleRate: 48000,
			AudioBitrate:    "128k",
		},
		OpeningCard: &TitleCardSpec{
			Kind: "opening", PresetID: "victorian_gothic",
			Kicker: "W.W. JACOBS", Title: "THE MONKEY'S PAW", Duration: 1.0,
		},
		CreditsCard: &TitleCardSpec{
			Kind: "credits", PresetID: "noir",
			Title: "FINIS", Subtitle: "OVERGO BOOKSTUDIO", Duration: 1.0,
		},
		VerifyParity: true,
	}
	ctx := context.Background()
	if err := CompositeWithFFmpeg(ctx, ffmpegPath, workDir, 160, 96, 12, items, opts, outMP4, outSRT); err != nil {
		t.Fatalf("CompositeWithFFmpeg first pass: %v", err)
	}
	rep, err := VerifyMuxedMedia(ctx, outMP4, 160, 96, 0.45)
	if err != nil || !rep.OK {
		t.Fatalf("VerifyMuxedMedia: err=%v rep=%+v", err, rep)
	}
	if rep.AudioSampleHz != 48000 {
		t.Fatalf("expected unified 48000 Hz audio, got %d Hz", rep.AudioSampleHz)
	}

	// Verify cached segments are reused without re-encoding on an identical second pass.
	cacheEntries, err := filepath.Glob(filepath.Join(workDir, "segments", "cache", "seg_*.mp4"))
	if err != nil || len(cacheEntries) != 2 {
		t.Fatalf("expected 2 cached segments, got %v (err=%v)", cacheEntries, err)
	}
	beforeStat, err := os.Stat(cacheEntries[0])
	if err != nil {
		t.Fatalf("stat cached seg: %v", err)
	}
	if err := CompositeWithFFmpeg(ctx, ffmpegPath, workDir, 160, 96, 12, items, opts, outMP4, outSRT); err != nil {
		t.Fatalf("CompositeWithFFmpeg cached pass: %v", err)
	}
	afterStat, err := os.Stat(cacheEntries[0])
	if err != nil {
		t.Fatalf("stat cached seg after: %v", err)
	}
	if !beforeStat.ModTime().Equal(afterStat.ModTime()) {
		t.Fatalf("expected cached segment to be reused untouched, mtime changed %v -> %v", beforeStat.ModTime(), afterStat.ModTime())
	}

	// Verify capped GIF & WebP teaser exports produce valid headers.
	gifOut := filepath.Join(tmp, "teaser.gif")
	if err := ExportShareTeaserGIF(ctx, ffmpegPath, outMP4, gifOut, 12, ShareCaps{MaxWidth: 160, MaxFPS: 6, MaxDurationSec: 2.0}); err != nil {
		t.Fatalf("ExportShareTeaserGIF: %v", err)
	}
	gifBytes, err := os.ReadFile(gifOut)
	if err != nil || len(gifBytes) < 6 || string(gifBytes[:6]) != "GIF89a" {
		t.Fatalf("expected valid GIF89a header, len=%d err=%v", len(gifBytes), err)
	}

	webpOut := filepath.Join(tmp, "preview.webp")
	if err := ExportShareTeaserWebP(ctx, ffmpegPath, outMP4, webpOut, 12, ShareCaps{MaxWidth: 160, MaxFPS: 6, MaxDurationSec: 2.0}); err != nil {
		t.Fatalf("ExportShareTeaserWebP: %v", err)
	}
	webpBytes, err := os.ReadFile(webpOut)
	if err != nil || len(webpBytes) < 12 || string(webpBytes[:4]) != "RIFF" || string(webpBytes[8:12]) != "WEBP" {
		t.Fatalf("expected valid RIFF/WEBP header, len=%d err=%v", len(webpBytes), err)
	}
}
