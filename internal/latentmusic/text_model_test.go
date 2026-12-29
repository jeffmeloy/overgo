//go:build modeltest

package latentmusic

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/graphruntime"
	"overgo/internal/modelrecipe"
	"overgo/internal/parity"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

type aceCapture struct {
	Runs []struct {
		Name, Text, Lyric, LM, Blueprint string
		TextIDs, LyricIDs, LMIDs, Codes  []int
		Tensors                          map[string]parity.Tensor
	}
}

func loadACECapture(t *testing.T) (string, string, aceCapture) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.ResolveModelPath("Ace-Step1.5")
	testcheck.Must(modelrecipe.ACEStepInventory(t.Context(), root, nil))(t)
	dir := roots.References("ace-step-2e59c9d0", "bf16")
	raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "capture.json")))(t)
	if artifact.SHA256Hex(raw) != "b8b9c653f97ba83aea300f438666197bf8c137e33fc01972fbe957857d610a92" {
		t.Fatal("ACE-Step capture changed")
	}
	var capture aceCapture
	testcheck.NoError(t, json.Unmarshal(raw, &capture))
	return root, dir, capture
}

func loadACECases(t *testing.T, dir string) []Blueprint {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "..", "cases.json")))(t)
	if artifact.SHA256Hex(raw) != "75d35b8b3cebd7237b5bf00d4b02895c69ce9e3cd849474f703ef305ca534deb" {
		t.Fatal("ACE-Step cases changed")
	}
	var cases []Blueprint
	testcheck.NoError(t, json.Unmarshal(raw, &cases))
	if len(cases) != 2 {
		t.Fatal("expected two fixed cases")
	}
	return cases
}

func TestACEStepLMPlannerParity(t *testing.T) {
	root, dir, capture := loadACECapture(t)
	cases := loadACECases(t, dir)
	if len(capture.Runs) != len(cases) {
		t.Fatal("missing reference runs")
	}
	m := testcheck.Must(openText(filepath.Join(root, "acestep-5Hz-lm-1.7B")))(t)
	defer func() { testcheck.NoError(t, m.source.Close()) }()
	s := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, s.Close()) }()
	for i, r := range capture.Runs {
		t.Run(r.Name, func(t *testing.T) {
			p := testcheck.Must(parseBlueprint(r.Blueprint, cases[i].Lyrics))(t)
			if p != cases[i] || p.codePrompt() != r.LM || !slices.Equal(testcheck.Must(m.tokenizer.Encode(p.codePrompt()))(t), r.LMIDs) {
				t.Fatal("planner metadata or input tokens differ")
			}
			// Only the prompt is supplied. Each subsequent input is the model's own previous choice.
			got := testcheck.Must(m.generate(t.Context(), s, p))(t)
			if len(got) != p.Duration*codesPerSecond || len(got) != len(r.Codes) {
				t.Fatalf("generated %d codes, want %d", len(got), len(r.Codes))
			}
			for j, id := range got {
				if id != r.Codes[j] {
					t.Fatalf("first mismatch at code %d: got %d, want %d", j, id, r.Codes[j])
				}
			}
			t.Logf("%d prompt tokens and %d greedy codes matched", len(r.LMIDs), len(got))
		})
	}
}

func TestACEStepTextLyricEncoderParity(t *testing.T) {
	root, dir, capture := loadACECapture(t)
	cases := loadACECases(t, dir)
	m := testcheck.Must(openText(filepath.Join(root, "Qwen3-Embedding-0.6B")))(t)
	defer func() { testcheck.NoError(t, m.source.Close()) }()
	s := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, s.Close()) }()
	for i, r := range capture.Runs {
		t.Run(r.Name, func(t *testing.T) {
			p := cases[i]
			text, lyric := p.prompts()
			if text != r.Text || lyric != r.Lyric || !slices.Equal(testcheck.Must(m.tokenizer.Encode(text))(t), r.TextIDs) || !slices.Equal(testcheck.Must(m.tokenizer.Encode(lyric))(t), r.LyricIDs) {
				t.Fatal("wrong prompt or tokenization")
			}
			caption, lyrics, err := m.encode(t.Context(), s, p)
			testcheck.NoError(t, err)
			want := testcheck.Must(r.Tensors["caption"].Load(dir, r.Name+"-caption.f32"))(t)
			testcheck.RequireSliceClose(t, "lyrics", lyrics, testcheck.Must(r.Tensors["lyric"].Load(dir, r.Name+"-lyric.f32"))(t), 0)
			cosine := evaluation.Cosine(caption, want)
			delta := testcheck.MaxAbsDiff(caption, want)
			peak := math.Max(math.Abs(float64(slices.Min(want))), math.Abs(float64(slices.Max(want))))
			t.Logf("%d caption and %d lyric rows, cosine %.9f, L∞ %g, peak %g", len(r.TextIDs), len(r.LyricIDs), cosine, delta, peak)
			// A comparison budget of one BF16 rounding per residual sum,
			// accumulated in quadrature across attention and MLP blocks.
			// For unit vectors squared distance is twice the cosine loss.
			budget := roundoff.BF16 * math.Sqrt(2*float64(m.plan.LayerCount()))
			if !(cosine >= 1-budget*budget/2 && delta <= peak*budget) {
				t.Fatal("caption hidden states diverged")
			}
		})
	}
}
