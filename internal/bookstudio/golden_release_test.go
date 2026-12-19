package bookstudio

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestGoldenReleaseManifestPinVerifyAndTamperRefusal(t *testing.T) {
	tmp := t.TempDir()
	screenplayPath := filepath.Join(tmp, "screenplay", "master.json")
	cardPath := filepath.Join(tmp, "assets", "char_card.png")
	if err := os.MkdirAll(filepath.Dir(screenplayPath), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.MkdirAll(filepath.Dir(cardPath), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(screenplayPath, []byte(`{"title":"The Monkey's Paw","acts":3}`), 0o644); err != nil {
		t.Fatalf("write screenplay: %v", err)
	}
	if err := os.WriteFile(cardPath, []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4}, 0o644); err != nil {
		t.Fatalf("write card: %v", err)
	}

	manifest, err := BuildGoldenManifest(
		"monkeys-paw-v3-krea-r1",
		"proj-20261213-220027-ed96ef",
		tmp,
		"colab-l4-sm89",
		map[string]string{"director": "Swift-Qwen4-35B-A3B", "video": "MiniMax-H3-PRISM"},
		[]GoldenFixtureInput{
			{ID: "screenplay:master", Stage: GoldenStageScreenplay, RelPath: "screenplay/master.json", Deterministic: true},
			{ID: "assets:char-mr-white", Stage: GoldenStageAssets, RelPath: "assets/char_card.png", Model: "FLUX.1-Krea-dev+Kontext", Deterministic: true},
		},
	)
	if err != nil {
		t.Fatalf("BuildGoldenManifest: %v", err)
	}
	manifestPath := filepath.Join(tmp, "manifest.json")
	if err := SaveGoldenManifest(manifest, manifestPath); err != nil {
		t.Fatalf("SaveGoldenManifest: %v", err)
	}

	reader, err := OpenGoldenRelease(manifestPath)
	if err != nil {
		t.Fatalf("OpenGoldenRelease: %v", err)
	}
	if err := reader.VerifyAll(); err != nil {
		t.Fatalf("VerifyAll failed on clean release: %v", err)
	}
	var parsed map[string]any
	if _, err := reader.ReadFixtureJSON("screenplay:master", &parsed); err != nil {
		t.Fatalf("ReadFixtureJSON: %v", err)
	}
	if parsed["title"] != "The Monkey's Paw" {
		t.Fatalf("unexpected fixture JSON: %+v", parsed)
	}
	if len(reader.FixturesByStage(GoldenStageAssets)) != 1 {
		t.Fatalf("expected 1 assets fixture")
	}

	// Flip 1 byte in char_card.png -> reader MUST refuse with digest mismatch.
	if err := os.WriteFile(cardPath, []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 9, 2, 3, 4}, 0o644); err != nil {
		t.Fatalf("tamper card: %v", err)
	}
	if _, _, err := reader.ReadFixtureBytes("assets:char-mr-white"); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("expected digest mismatch on tampered fixture, got %v", err)
	}
	if err := reader.VerifyAll(); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("expected VerifyAll digest mismatch, got %v", err)
	}
}

func TestFreezeProjectGoldenBundleAndVerify(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	p := &Project{
		ID:    "proj-golden-freeze-test",
		Title: "Golden Test",
		Config: ProjectConfig{
			GPUName:     "NVIDIA L4 (24 GB)",
			VideoEngine: EngineMiniMaxH3Ref2VA,
			VideoModel:  "PRISM_DMAD_PDMD_int8.safetensors",
			ImageModel:  "FLUX.1-Krea+Kontext",
			TTSModel:    "minimax-h3-native",
		},
		Characters: []CharacterCard{{
			ID:                  "char-1",
			Handle:              "@hero",
			Name:                "Hero",
			TurnaroundSheetPath: "assets/char-1_card.png",
		}},
		Locations: []AssetCard{{
			ID:        "loc-1",
			Handle:    "@room",
			Kind:      "location",
			Name:      "Room",
			ImagePath: "assets/loc-1.png",
		}},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "ch1-sc1",
				LocationID: "loc-1",
				Shots: []Shot{{
					ID:                "ch1-sc1-sh01",
					Mode:              "t2v",
					TransitionIn:      "dissolve",
					SelectedAttemptID: "take-01",
					Attempts: []ShotAttempt{{
						ID:        "take-01",
						VideoPath: "video/ch1-sc1-sh01/take-01.mp4",
						Seed:      42,
					}},
				}},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("Save: %v", err)
	}
	for _, rel := range []string{"assets/char-1_card.png", "assets/loc-1.png", "video/ch1-sc1-sh01/take-01.mp4"} {
		abs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(abs, []byte("fixture-"+rel), 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
	masterDir := t.TempDir()
	mp4 := filepath.Join(masterDir, "master.mp4")
	srt := filepath.Join(masterDir, "master.srt")
	auditDir := filepath.Join(masterDir, "audit")
	_ = os.MkdirAll(auditDir, 0o755)
	_ = os.WriteFile(mp4, []byte("mp4-bytes"), 0o644)
	_ = os.WriteFile(srt, []byte("1\n00:00:00,000 --> 00:00:02,000\nHello\n"), 0o644)
	_ = os.WriteFile(filepath.Join(auditDir, "audit_report.json"), []byte(`{"pass":true}`), 0o644)
	_ = os.WriteFile(filepath.Join(auditDir, "seam_pairs_01.png"), []byte("png-bytes"), 0o644)

	outDir := filepath.Join(t.TempDir(), "golden_bundle")
	manifest, manifestPath, err := FreezeProjectGoldenBundle(store, p.ID, GoldenFreezeOptions{
		ReleaseID:  "monkeys-paw-v8-colab-l4",
		Provenance: "colab-l4",
		MasterMP4:  mp4,
		MasterSRT:  srt,
		AuditDir:   auditDir,
		OutDir:     outDir,
	})
	if err != nil {
		t.Fatalf("FreezeProjectGoldenBundle: %v", err)
	}
	if manifest.Provenance != "colab-l4" || len(manifest.Fixtures) != 9 {
		t.Fatalf("unexpected frozen manifest: provenance=%q fixtures=%d", manifest.Provenance, len(manifest.Fixtures))
	}
	reader, err := OpenGoldenRelease(manifestPath)
	if err != nil {
		t.Fatalf("OpenGoldenRelease: %v", err)
	}
	if err := reader.VerifyAll(); err != nil {
		t.Fatalf("VerifyAll: %v", err)
	}
}
