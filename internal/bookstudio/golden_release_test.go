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
