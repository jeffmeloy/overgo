//go:build modeltest

package latentimage

import (
	"path/filepath"
	"testing"

	"overgo/internal/hfbpe"
)

// TestRenderKreaTextInputGoldenSHA renders the fox prompt with the real Krea-2-Turbo
// Qwen2 tokenizer and asserts the exact ids + mask (SHA of the LE-int64 encoding)
// against the pinned golden, plus the template-boundary anchors (34 prefix / 5
// suffix tokens per encoder.py) and the pad/mask layout. Gated on the model dir
// because the tokenizer.json is required.
func TestRenderKreaTextInputGoldenSHA(t *testing.T) {
	dir := kreaDirOrSkip(t)
	tok, err := hfbpe.Load(filepath.Join(dir, "tokenizer"))
	if err != nil {
		t.Fatalf("load Qwen2 tokenizer: %v", err)
	}
	tmpl := kreaProfileOrSkip(t).Prompt

	// Live-citation checks: the cited pad token + template counts vs the artifact.
	assertKreaTemplateCitations(t, dir, tok, tmpl)

	in, err := renderTextInput(tok, kreaGoldenPrompt, tmpl)
	if err != nil {
		t.Fatalf("RenderKreaTextInput: %v", err)
	}

	// Row geometry: total = MaxPromptTokens + len(prefix)=34; PromptRows=512.
	wantTotal := tmpl.MaxTokens + tmpl.PrefixTokens // 512 + 34 = 546
	if len(in.IDs) != wantTotal || len(in.Mask) != wantTotal {
		t.Fatalf("ids=%d mask=%d want %d", len(in.IDs), len(in.Mask), wantTotal)
	}
	if in.PromptRows != tmpl.MaxTokens {
		t.Fatalf("PromptRows=%d want %d", in.PromptRows, tmpl.MaxTokens)
	}

	// Layout invariants: prefix rows attended; a pad gap (padID, unattended)
	// precedes the 5 attended suffix rows at [padded:].
	padID, _ := tok.SpecialID(tmpl.PadToken)
	padded := tmpl.MaxTokens + tmpl.PrefixTokens - tmpl.SuffixTokens // 541
	trueMask := 0
	padRows := 0
	for i, id := range in.IDs {
		if in.Mask[i] {
			trueMask++
		}
		if !in.Mask[i] {
			if id != padID {
				t.Fatalf("unattended row %d id=%d != pad %d", i, id, padID)
			}
			padRows++
		}
	}
	for i := padded; i < len(in.IDs); i++ {
		if !in.Mask[i] {
			t.Fatalf("suffix row %d unattended", i)
		}
	}
	// prompt token count P = attended - prefix(34) - suffix(5); pad rows = 507 - P.
	promptLen := trueMask - tmpl.PrefixTokens - tmpl.SuffixTokens
	if padRows != tmpl.MaxTokens-tmpl.SuffixTokens-promptLen {
		t.Fatalf("pad rows=%d inconsistent with prompt len=%d", padRows, promptLen)
	}

	idsSHA := leInt64SHA(in.IDs)
	maskSHA := leInt64SHA(maskInts(in.Mask))
	t.Logf("krea fox golden: total=%d promptRows=%d attended=%d padRows=%d promptTokens=%d",
		len(in.IDs), in.PromptRows, trueMask, padRows, promptLen)
	t.Logf("krea fox ids  LE-int64 sha256 = %s", idsSHA)
	t.Logf("krea fox mask LE-int64 sha256 = %s", maskSHA)

	if kreaGoldenIDsSHA != "PLACEHOLDER_IDS" {
		if idsSHA != kreaGoldenIDsSHA {
			t.Fatalf("ids sha mismatch:\n got %s\nwant %s", idsSHA, kreaGoldenIDsSHA)
		}
		if maskSHA != kreaGoldenMaskSHA {
			t.Fatalf("mask sha mismatch:\n got %s\nwant %s", maskSHA, kreaGoldenMaskSHA)
		}
	}
}
