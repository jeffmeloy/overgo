//go:build modeltest

package latentvideo

import (
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// The guidance ablations use ComfyUI's saved conditioning, independently
// of the live UMT5, CLIP and VAE results from the same checkpoint.
func recordedInP(t *testing.T, refRoot string, recOff wanRecordingReceipt, ditCfg DenoiserConfig, projWeights projectionWeights, imgProj *WanImageProjector, stats VAELatentStats, plane int) DenoiseRequest {
	t.Helper()
	openNode := func(node string) *safetensors.Source {
		files := wanNodeFiles(recOff, node)
		if len(files) != 1 {
			t.Fatalf("inp-guidance-off: expected 1 %s file, got %v", node, files)
		}
		return testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", "inp-guidance-off", files[0])))(t)
	}
	posSrc := openNode("overgo-save-cond-pos")
	defer posSrc.Close()
	negSrc := openNode("overgo-save-cond-neg")
	defer negSrc.Close()

	posTextRaw := testcheck.Must(safetensors.ReadF32(posSrc.Tensors["0.tensor"]))(t)
	negTextRaw := testcheck.Must(safetensors.ReadF32(negSrc.Tensors["0.tensor"]))(t)
	clipvRaw := testcheck.Must(safetensors.ReadF32(posSrc.Tensors["0.meta.clip_vision_output.penultimate_hidden_states"]))(t)
	concatLat := testcheck.Must(safetensors.ReadF32(posSrc.Tensors["0.meta.concat_latent_image"]))(t)
	concatMask := testcheck.Must(safetensors.ReadF32(posSrc.Tensors["0.meta.concat_mask"]))(t)

	textDim := len(posTextRaw) / ditCfg.TextLen
	posProjected := testcheck.Must(projectCompactTextConditioning(posTextRaw, ditCfg.TextLen, ditCfg.TextLen, textDim, ditCfg.Dim, projWeights, true))(t)
	negProjected := testcheck.Must(projectCompactTextConditioning(negTextRaw, ditCfg.TextLen, ditCfg.TextLen, textDim, ditCfg.Dim, projWeights, true))(t)
	imgTokens := testcheck.Must(imgProj.Project(clipvRaw))(t)
	condCtx := slices.Concat(imgTokens, posProjected)
	uncondCtx := slices.Concat(imgTokens, negProjected)

	normLat := normalizeRecordedLatent(concatLat, stats, len(stats.Mean), plane)
	invMask := make([]float32, len(concatMask))
	for i, v := range concatMask {
		invMask[i] = 1 - v
	}
	condLatent := slices.Concat(invMask, normLat)
	return DenoiseRequest{CondContext: condCtx, UncondContext: uncondCtx, ConditioningLatent: condLatent}
}
