//go:build modeltest

package inference

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/projector"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func openE4BMedia(t *testing.T) (*Runner, string, projector.MediaPreprocessProfile, modelartifact.ModelConfigDocument) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	modelPath := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "gemma-4-E4B-it-bf16.gguf")
	projectorPath := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "gemma-4-E4B-it-mmproj-bf16.gguf")
	// E4B runs from its own file over a store of the test's own, holding the model config its converter records from
	// the checkpoint's directory: what the live store records of it is no input (store-pins/mixed).
	_, store := overgodbtest.DataRoot(t)
	loaded := testcheck.Must(modelrecipe.ResolveClaimedGGUF(t.Context(), store, modelPath, nil, nil))(t)
	model, hashed := loaded.Hashed()
	if !hashed {
		t.Fatal("E4B's resolution proved no inventory by hashing")
	}
	servingtest.RecordModelConfig(t, store, model, filepath.Join(roots.Models, "gemma-4-E4B-it"))
	runner := testcheck.Must(OpenWithProgram(t.Context(), &loaded, OpenOptions{}))(t)
	t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
	if runner.ModelID().String() != "model:sha256:fb09299dd00edd7ffdcf8cb48e475d2a9c9e30a22c51f79f6d4d793e983c557b" {
		t.Fatal("model differs from native checkpoint binding")
	}
	_, _, processor, err := projector.InspectProjection(t.Context(), projectorPath, nil, testcheck.Must(servingtest.ModelMemo())(t).Claim)
	if err != nil || processor == nil {
		t.Fatalf("processor: %v", err)
	}
	config, found, err := modelrecipe.ResolveModelConfig(t.Context(), store, runner.ModelID())
	if err != nil || !found {
		t.Fatalf("model config: %v", err)
	}
	bound, err := processor.BindModelConfig(config)
	if err != nil || bound.ImageAttention != "causal" {
		t.Fatalf("E4B image attention: %v", err)
	}
	return runner, projectorPath, bound, config
}

// TestE4BImageMaskCausality compares a future-image intervention with the
// pinned native hidden-state capture, including a deliberately wrong mask.
// It establishes influence parity, not full hidden-value or task-quality parity.
func TestE4BImageMaskCausality(t *testing.T) {
	var golden struct {
		ConfigSHA string              `json:"config_sha256"`
		ImageSHA  string              `json:"image_sha256"`
		PromptIDs []tokenizer.TokenID `json:"prompt_ids"`
		Query     int                 `json:"query_position"`
		Future    int                 `json:"future_position"`
		Results   []struct {
			Declaration *string              `json:"declaration"`
			Deltas      map[string]float64   `json:"hidden_max_abs_delta"`
			Baseline    map[string][]float64 `json:"baseline"`
			Perturbed   map[string][]float64 `json:"perturbed"`
		} `json:"results"`
	}
	data := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/e4b_vision/hidden_mask_golden.json")))(t)
	testcheck.NoError(t, json.Unmarshal(data, &golden))
	if len(golden.Results) != 2 || len(golden.Results[0].Deltas) != 2 || len(golden.Results[1].Deltas) != 2 || golden.Results[0].Declaration != nil || golden.Results[1].Declaration == nil || *golden.Results[1].Declaration != "vision" ||
		golden.Results[0].Deltas["0"] != 0 || golden.Results[0].Deltas["5"] != 0 || golden.Results[1].Deltas["0"] <= 0 {
		t.Fatal("native capture does not distinguish causal and wrong vision masks")
	}
	runner, projectorPath, bound, config := openE4BMedia(t)
	if !slices.ContainsFunc(config.Sources, func(source modelartifact.ConfigSource) bool {
		return source.Name == "config.json" && source.SHA256 == golden.ConfigSHA
	}) {
		t.Fatal("model config differs from native capture")
	}
	projection := testcheck.Must(projector.OpenSession(t.Context(), projectorPath, projector.OpenOptions{CUDA: true, MediaPreprocess: &bound}))(t)
	defer projection.Close()
	imageBytes := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/e4b_vision/gemma4_mm_image.png")))(t)
	if fmt.Sprintf("%x", sha256.Sum256(imageBytes)) != golden.ImageSHA {
		t.Fatal("image differs from native capture")
	}
	picture := testcheck.Must(png.Decode(bytes.NewReader(imageBytes)))(t)
	prompt := testcheck.Must(projection.BuildImagePrompt(t.Context(), runner, picture, "", "What is in this image? One word.", false))(t)
	ids, projected, err := modelapi.CompileProjectedInputs(prompt, runner.spec.EmbeddingLength)
	testcheck.NoError(t, err)
	if !slices.Equal(ids, golden.PromptIDs) || len(projected.BidirectionalAttentionBlocks) != 0 ||
		int(prompt.EmbeddingTokenIndices[0]) != golden.Query || int(prompt.EmbeddingTokenIndices[len(prompt.EmbeddingTokenIndices)-1]) != golden.Future {
		t.Fatal("probe prompt or image positions differ from native capture")
	}
	width := int(runner.spec.EmbeddingLength)
	for _, result := range golden.Results {
		for _, layer := range []string{"0", "5"} {
			before, after := result.Baseline[layer], result.Perturbed[layer]
			if len(before) != width || len(after) != width {
				t.Fatal("native hidden-state vector denominator differs")
			}
			maximum := 0.0
			for i, value := range before {
				delta := math.Abs(after[i] - value)
				if math.IsNaN(delta) || math.IsInf(delta, 0) {
					t.Fatal("native capture contains nonfinite hidden state")
				}
				maximum = max(maximum, delta)
			}
			if maximum != result.Deltas[layer] {
				t.Fatal("native hidden-state summary differs from captured vectors")
			}
		}
	}
	for _, wrong := range []bool{false, true} {
		var baseline map[int32][]float32
		for _, perturb := range []bool{false, true} {
			input := projected
			input.EmbeddingOverrides = slices.Clone(projected.EmbeddingOverrides)
			if wrong {
				input.BidirectionalAttentionBlocks = []modelapi.AttentionBlock{{Start: uint32(golden.Query), End: uint32(golden.Future + 1)}}
			}
			if perturb {
				last := len(input.EmbeddingOverrides) - 1
				input.EmbeddingOverrides[last].Embedding = slices.Clone(input.EmbeddingOverrides[last].Embedding)
				for i := range input.EmbeddingOverrides[last].Embedding {
					input.EmbeddingOverrides[last].Embedding[i] *= -1
				}
			}
			capture, err := newLayerInputCapture([]int32{1, 6}, len(runner.weights.Layers))
			testcheck.NoError(t, err)
			runner.mu.Lock()
			_, _, err = heldForTest(runner).forwardCachedProjectedChunkModeLocked(t.Context(), ids, nil, input, false, capture)
			runner.mu.Unlock()
			testcheck.NoError(t, err)
			rows := make(map[int32][]float32)
			for _, layer := range []int32{1, 6} {
				value, ok := capture.values[layer]
				if !ok || len(value.Data) != len(ids)*width {
					t.Fatal("hidden capture missing")
				}
				rows[layer] = slices.Clone(value.Data[golden.Query*width : (golden.Query+1)*width])
			}
			if !perturb {
				baseline = rows
				continue
			}
			for _, layer := range []int32{1, 6} {
				maximum := 0.0
				for i, value := range rows[layer] {
					delta := math.Abs(float64(value - baseline[layer][i]))
					if math.IsNaN(delta) || math.IsInf(delta, 0) {
						t.Fatal("nonfinite hidden state")
					}
					maximum = max(maximum, delta)
				}
				if !wrong && maximum != 0 {
					t.Fatalf("future image leaked to layer %d: %g", layer-1, maximum)
				}
				if wrong && layer == 1 && maximum == 0 {
					t.Fatal("wrong-mask control was insensitive")
				}
				t.Logf("wrong_mask=%t layer=%d future-image hidden delta=%g", wrong, layer-1, maximum)
			}
		}
	}
	t.Log("native influence parity: 2 policies x 2 interventions x 2 captured layers; no complete hidden-value parity or model-quality claim")
}
