//go:build modeltest

package latentimage

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/testcheck"
)

// ComfyUI conditions with the Ultra encoder in float32 (sd1_clip asks the transformer for torch.float32): each ConvRot
// weight decoded into float32 by comfy_kitchen's stages, each zero-centered norm's scale 1 added in BF16, and no
// operation rounded to BF16. overgo computes it so (model.ArithmeticComfyUIF32), the two then differing by the order
// their float32 sums take: read on 2026-11-22, the six prompts' states at 0.0000012 to 0.000038 of ComfyUI's in
// relative L2, each token's at cosine 0.999999984 or nearer (moss-encoder-own). Held there: each token's state within
// cosine 0.999999 of ComfyUI's, each prompt's within 1e-4 in relative L2. Transformers' BF16 arithmetic, which overgo
// had computed, lay at 0.013 to 0.021, and a weight decoded without its rotation, a layer read under the wrong name or
// states taken before the final norm lie far outside both.
const (
	ultraEncoderTokenCosine = 0.999999
	ultraEncoderRelativeL2  = 1e-4
)

// comfyEncoderGolden is ComfyUI's encoding of the MOSS Ultra encoder's golden prompts, recorded by
// scripts/python_golden_references/comfy_moss_encoder_golden.py into fixtures/comfy/moss-ultra/encoder.json: the file it
// encoded with, ComfyUI's commit, and each prompt's token IDs and the SHA-256 of its float32 states under the data
// root's references.
type comfyEncoderGolden struct {
	Encoder string `json:"encoder"`
	SHA256  string `json:"encoder_sha256"`
	Commit  string `json:"comfyui_commit"`
	Type    string `json:"clip_type"`
	Cases   []struct {
		Prompt    string `json:"prompt"`
		Tokenizer string `json:"tokenizer"`
		IDs       []int  `json:"ids"`
		Shape     []int  `json:"shape"`
		States    string `json:"states_sha256"`
	} `json:"cases"`
}

// readComfyEncoderGolden reads ComfyUI's encoding of the golden prompts.
func readComfyEncoderGolden(t *testing.T) comfyEncoderGolden {
	t.Helper()
	var golden comfyEncoderGolden
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "fixtures", "comfy", "moss-ultra", "encoder.json")))(t), &golden))
	if len(golden.Cases) == 0 || golden.Type != "moss_image" {
		t.Fatalf("the golden records %d cases of %q; want moss_image's", len(golden.Cases), golden.Type)
	}
	return golden
}

// TestTheUltraEncoderConditionsAsComfyUIDoes holds the MOSS Ultra workflow's text encoder (moss-ultra-import/encoder)
// to ComfyUI's (comfyEncoderGolden): the abliterated Qwen3.5-9B in int8 ConvRot, read as the Hugging Face language
// model it holds (comfyLanguageView) beside MOSS-Image-SFT's encoder config and tokenizer, renders each golden prompt
// under MOSS's template to ComfyUI's token IDs exactly, and encodes them a block at a time, as a request does, to
// ComfyUI's states within the declared tolerance (holdToComfyEncoder). The fixture names the file the import recipe pins.
func TestTheUltraEncoderConditionsAsComfyUIDoes(t *testing.T) {
	ctx := t.Context()
	repo := testcheck.RepoRoot(t)
	golden := readComfyEncoderGolden(t)
	type pinned struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	}
	var recipe struct {
		Files []pinned `json:"files"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, "internal", "modelrecipe", "moss_ultra_import.json")))(t), &recipe))
	encoderPath := "text_encoder/" + golden.Encoder
	if !slices.Contains(recipe.Files, pinned{Path: encoderPath, SHA256: golden.SHA256}) || ultraFiles["text_encoder"] != encoderPath {
		t.Fatalf("the golden read %s at %s; the import recipe pins no such file, or the Ultra root reads another", golden.Encoder, golden.SHA256)
	}
	root := ultraModelRoot(t)
	conditioner := testcheck.Must(loadModelConditioner(root, textTemplate{MaxTokens: mossConditioningTokens, EnableThinking: true}))(t)
	t.Cleanup(func() { testcheck.NoError(t, conditioner.close()) })
	texts := make([]textInput, len(golden.Cases))
	embeddings := make([][]float32, len(golden.Cases))
	for index, recorded := range golden.Cases {
		text, embedding, err := conditioner.input(recorded.Prompt)
		testcheck.NoError(t, err)
		if !slices.Equal(text.IDs, recorded.IDs) {
			t.Fatalf("%q renders to %v; want ComfyUI's %v", recorded.Prompt, text.IDs, recorded.IDs)
		}
		texts[index], embeddings[index] = text, embedding
	}
	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	hidden := testcheck.Must(conditioner.encodeEach(ctx, session, texts, embeddings, []int{int(conditioner.catalog.Spec.BlockCount) - 1}))(t)

	encoded := make(map[string][]float32, len(golden.Cases))
	for index, recorded := range golden.Cases {
		encoded[recorded.Prompt] = hidden[index][0]
	}
	holdToComfyEncoder(t, golden, encoded, int(conditioner.catalog.Spec.EmbeddingLength))
}

// holdToComfyEncoder holds overgo's states of each prompt encoded names (width values a token) to ComfyUI's states of
// that golden prompt, each token's within cosine ultraEncoderTokenCosine and the prompt's within relative L2
// ultraEncoderRelativeL2, and says the gap each lies at. A prompt the golden does not hold fails the test.
func holdToComfyEncoder(t *testing.T, golden comfyEncoderGolden, encoded map[string][]float32, width int) string {
	t.Helper()
	references := testcheck.Must(dataroot.Resolve())(t).References("comfy", "moss-ultra", "encoder")
	var gaps []string
	for _, recorded := range golden.Cases {
		hidden, held := encoded[recorded.Prompt]
		if !held {
			continue
		}
		data := testcheck.Must(os.ReadFile(filepath.Join(references, recorded.States+".f32")))(t)
		if digest := sha256.Sum256(data); hex.EncodeToString(digest[:]) != recorded.States {
			t.Fatalf("%q: the reference states hash %x; want %s", recorded.Prompt, digest, recorded.States)
		}
		want := make([]float32, len(data)/4)
		for at := range want {
			want[at] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*at:]))
		}
		tokens := len(recorded.IDs)
		if !slices.Equal(recorded.Shape, []int{1, tokens, width}) || len(want) != tokens*width || len(hidden) != tokens*width {
			t.Fatalf("%q: ComfyUI's states hold %d values of shape %v and overgo's %d; want %d tokens of %d", recorded.Prompt, len(want), recorded.Shape, len(hidden), tokens, width)
		}
		var differenceSquares, wantSquares float64
		lowest, lowestToken := 1.0, 0
		for token := range tokens {
			got, reference := hidden[token*width:(token+1)*width], want[token*width:(token+1)*width]
			var dot, gotSquares, referenceSquares float64
			for column, value := range got {
				g, r := float64(value), float64(reference[column])
				dot += g * r
				gotSquares += g * g
				referenceSquares += r * r
				differenceSquares += (g - r) * (g - r)
			}
			wantSquares += referenceSquares
			if cosine := dot / math.Sqrt(gotSquares*referenceSquares); !(cosine >= lowest) {
				lowest, lowestToken = cosine, token
			}
		}
		relative := math.Sqrt(differenceSquares / wantSquares)
		t.Logf("%q: %d tokens, lowest token cosine %.9f (token %d), relative L2 %.7f", recorded.Prompt, tokens, lowest, lowestToken, relative)
		if !(lowest >= ultraEncoderTokenCosine) || !(relative <= ultraEncoderRelativeL2) {
			t.Errorf("%q: token %d's state lies at cosine %.6f of ComfyUI's and the prompt's at relative L2 %.5f; want at least %g and at most %g",
				recorded.Prompt, lowestToken, lowest, relative, ultraEncoderTokenCosine, ultraEncoderRelativeL2)
		}
		gaps = append(gaps, fmt.Sprintf("%q's %d tokens at relative L2 %.3g of ComfyUI's, the lowest token at cosine %.9f", recorded.Prompt, tokens, relative, lowest))
	}
	if len(gaps) != len(encoded) {
		t.Fatalf("the golden (fixtures/comfy/moss-ultra/encoder.json) holds ComfyUI's states of %d of the %d prompts encoded", len(gaps), len(encoded))
	}
	return strings.Join(gaps, "; ")
}
