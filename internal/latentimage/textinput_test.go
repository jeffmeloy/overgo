package latentimage

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/representation"
	"overgo/internal/testcheck"

	"overgo/internal/hfbpe"
)

// leInt64SHA hashes a sequence of ints as concatenated little-endian int64 -- the
// exact-contract encoding used to compare token-id / mask vectors byte-for-byte.
func leInt64SHA(vals []int) string {
	h := sha256.New()
	var b [8]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint64(b[:], uint64(int64(v)))
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func maskInts(m []bool) []int {
	out := make([]int, len(m))
	for i, v := range m {
		if v {
			out[i] = 1
		}
	}
	return out
}

// The Krea golden fox case (dtc brick 1/3). Fixed by the cited template facts +
// the real Qwen2 tokenizer; seed is irrelevant to text input.
const kreaGoldenPrompt = "a red fox licking a vanilla ice cream cone in snow"

// Golden SHAs of the rendered ids + mask (LE-int64 encoding). Pinned from the real
// Krea-2-Turbo tokenizer; ORACLE: adaptive prepareSelectedLayerTextInput reproduced
// from the cited encoder.py template facts + hfbpe (a verbatim port of adaptive's
// tokenizer over the same tokenizer.json). The 34/5 prefix/suffix anchors and these
// SHAs together detect any tokenizer or template drift.
const (
	kreaGoldenIDsSHA  = "b0fe1c0b43f92fc37c3d804791970669f6ac098c60e7ba12f6c82e2b8d527560"
	kreaGoldenMaskSHA = "be1a811db02b1ffb5f5bff0fec67336803eb66c5cbca199e23bea4c1f6799c63"
)

// TestRenderKreaTextInputLayout exercises the pure fixed-row layout math (no
// tokenizer, runs in CI): [prefix][prompt][pad...][suffix] with the pad region
// unattended and PromptRows == maxPromptTokens.
func TestRenderKreaTextInputLayout(t *testing.T) {
	prefix := []int{100, 101, 102} // 3 rows
	prompt := []int{200, 201}      // 2 rows
	suffix := []int{300}           // 1 row
	const maxPrompt = 5
	const padID = 9
	sequence := testcheck.Must(representation.AssemblePaddedSequence(prefix, prompt, suffix, maxPrompt, padID))(t)
	in := textInput{IDs: sequence.IDs, Mask: sequence.Mask, PromptRows: sequence.PromptRows}

	// total = maxPrompt + len(prefix) = 5 + 3 = 8; padded = 5+3-1 = 7.
	wantIDs := []int{100, 101, 102, 200, 201, padID, padID, 300}
	wantMask := []bool{true, true, true, true, true, false, false, true}
	if in.PromptRows != maxPrompt {
		t.Fatalf("PromptRows=%d want %d", in.PromptRows, maxPrompt)
	}
	if len(in.IDs) != len(wantIDs) || len(in.Mask) != len(wantMask) {
		t.Fatalf("len ids=%d mask=%d want %d", len(in.IDs), len(in.Mask), len(wantIDs))
	}
	for i := range wantIDs {
		if in.IDs[i] != wantIDs[i] || in.Mask[i] != wantMask[i] {
			t.Fatalf("row %d: id=%d mask=%v want id=%d mask=%v", i, in.IDs[i], in.Mask[i], wantIDs[i], wantMask[i])
		}
	}

	// Over-long prompt is truncated to maxPrompt (mirrors adaptive).
	long := []int{200, 201, 202, 203, 204, 205, 206}
	sequence = testcheck.Must(representation.AssemblePaddedSequence(prefix, long, suffix, maxPrompt, padID))(t)
	tr := textInput{IDs: sequence.IDs, Mask: sequence.Mask, PromptRows: sequence.PromptRows}
	if len(tr.IDs) != maxPrompt+len(prefix) || tr.PromptRows != maxPrompt {
		t.Fatalf("truncated: ids=%d promptRows=%d", len(tr.IDs), tr.PromptRows)
	}
	// prompt fills the whole maxPrompt budget after prefix, no pad rows remain.
	for i := len(prefix); i < len(prefix)+maxPrompt; i++ {
		if !tr.Mask[i] {
			t.Fatalf("truncated row %d unexpectedly unattended", i)
		}
	}
}

// assertKreaTemplateCitations proves the cited pad-token fact is live against the
// artifact's tokenizer_config.json, and the prefix/suffix tokenize to the reference
// conditioner's asserted counts (encoder.py prompt_template_encode_start_idx=34 /
// suffix_start_idx=5) -- so a stale citation or tokenizer drift fails loudly.
func assertKreaTemplateCitations(t *testing.T, dir string, tok *hfbpe.Tokenizer, tmpl textTemplate) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer", "tokenizer_config.json"))
	if err != nil {
		t.Fatalf("read tokenizer_config.json: %v", err)
	}
	var cfg struct {
		PadToken string `json:"pad_token"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatalf("parse tokenizer_config.json: %v", err)
	}
	if cfg.PadToken != tmpl.PadToken {
		t.Fatalf("cited pad_token %q != artifact %q (stale citation)", tmpl.PadToken, cfg.PadToken)
	}
	if _, ok := tok.SpecialID(tmpl.PadToken); !ok {
		t.Fatalf("pad token %q not resolvable in tokenizer", tmpl.PadToken)
	}
	pre, err := tok.Encode(tmpl.Prefix)
	if err != nil {
		t.Fatalf("encode prefix: %v", err)
	}
	suf, err := tok.Encode(tmpl.Suffix)
	if err != nil {
		t.Fatalf("encode suffix: %v", err)
	}
	if len(pre) != tmpl.PrefixTokens {
		t.Fatalf("prefix tokenized to %d ids, encoder.py asserts %d", len(pre), tmpl.PrefixTokens)
	}
	if len(suf) != tmpl.SuffixTokens {
		t.Fatalf("suffix tokenized to %d ids, encoder.py asserts %d", len(suf), tmpl.SuffixTokens)
	}
}
