//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
)

// TestTheOfficialWanGuidanceMeetsItsFloors holds each of the official Wan 2.1
// Fun workflows' three guidance nodes on alone — SkipLayerGuidanceDiT (blocks
// 9-10, scale 3, 0.01-0.8), CFGZeroStar (denoised projection), and
// UNetTemporalAttentionMultiply (1, 1, 1.2, 1.3) — plus the guidance-off
// baseline against ComfyUI's recorded pass-1 ablations and seed-2 floors.
func TestTheOfficialWanGuidanceMeetsItsFloors(t *testing.T) {
	cudatest.Require(t)
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	profile := testcheck.Must(declaredProfile())(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_inp_1.3B_bf16.safetensors")
	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	geom := testcheck.Must(ditCfg.CompileLatentGeometry(81, 480, 768))(t)

	readRec := func(run, section string) wanRecordingReceipt {
		var rec wanRecordingReceipt
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		return rec
	}
	recOff := readRec("pass-1", "inp-guidance-off")
	recOffS2 := readRec("seed-2", "inp-guidance-off")
	recSLG := readRec("pass-1", "inp-only-slg")
	recCFG := readRec("pass-1", "inp-only-cfg-zero-star")
	recTA := readRec("pass-1", "inp-only-temp-attn")

	// Project ComfyUI's recorded UMT5 text tensors through Wan's text_embedding
	// and recorded CLIP-vision penultimate hidden states through img_emb.
	projWeights, _, err := loadProjectionWeights(ditPath)
	testcheck.NoError(t, err)
	imgProj := testcheck.Must(LoadWanImageProjector(ditPath))(t)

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

	plane := geom.LatentFrames * geom.LatentHeight * geom.LatentWidth
	normLat := normalizeRecordedLatent(concatLat, profile.LatentStats, len(profile.LatentStats.Mean), plane)
	invMask := make([]float32, len(concatMask))
	for i, v := range concatMask {
		invMask[i] = 1 - v
	}
	condLatent := slices.Concat(invMask, normLat)
	initNoise := testcheck.Must(torchrng.CPUNormal(10201, geom.Elements()))(t)

	weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	program := testcheck.Must(compileDenoiserProgram(
		ditCfg, weights, geom,
		DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
		denoiserHistory{}, sampling.NormalizedAttention{},
	))(t)
	session := testcheck.Must(NewDenoiserCUDASession(program, 0))(t)
	testcheck.NoError(t, weights.Close())
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })

	denorm := func(lat []float32) []float32 {
		out := make([]float32, len(lat))
		for c := range len(profile.LatentStats.Mean) {
			mean, std := profile.LatentStats.Mean[c], profile.LatentStats.Std[c]
			base := c * plane
			for i := range plane {
				out[base+i] = lat[base+i]*std + mean
			}
		}
		return out
	}

	wantOff := readRecordedWanLatent(t, refRoot, "pass-1", "inp-guidance-off", recOff)
	seed2Off := readRecordedWanLatent(t, refRoot, "seed-2", "inp-guidance-off", recOffS2)
	seed2DB := testcheck.Must(testutil.LatentDecibels(seed2Off, wantOff))(t)
	floorDB := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2DB))(t)

	cases := []struct {
		name     string
		section  string
		rec      wanRecordingReceipt
		guidance sampling.Guidance
		distinct bool
	}{
		{
			name:     "only-slg",
			section:  "inp-only-slg",
			rec:      recSLG,
			guidance: sampling.Guidance{SkipLayer: sampling.SkipLayerGuidance{Blocks: "9,10", Scale: 3, StartPercent: 0.01, EndPercent: 0.8, Shift: 8}},
			distinct: true,
		},
		{
			name:     "only-cfg-zero-star",
			section:  "inp-only-cfg-zero-star",
			rec:      recCFG,
			guidance: sampling.Guidance{ProjectedDenoised: true},
			distinct: true,
		},
		{
			name:    "only-temp-attn",
			section: "inp-only-temp-attn",
			rec:     recTA,
			guidance: sampling.Guidance{
				TemporalAttention: sampling.TemporalAttentionMultiply{
					SelfStructural: 1.0, SelfTemporal: 1.0, CrossStructural: 1.2, CrossTemporal: 1.3,
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := testcheck.Must(session.Denoise(t.Context(), DenoiseRequest{
				Steps:              20,
				Shift:              5.0,
				GuideScale:         6.0,
				Sampler:            WanSamplerComfyUniPC,
				Schedule:           sampling.ScheduleSimple,
				Guidance:           tc.guidance,
				CondContext:        condCtx,
				UncondContext:      uncondCtx,
				ConditioningLatent: condLatent,
				InitialSample:      initNoise,
			}))(t)
			got := denorm(res.Latent)
			want := readRecordedWanLatent(t, refRoot, "pass-1", tc.section, tc.rec)
			gotDB := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			vsOffDB := testcheck.Must(testutil.LatentDecibels(got, wantOff))(t)
			t.Logf("%s: got vs want=%.2f dB, got vs guidance-off=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
				tc.name, gotDB, vsOffDB, floorDB, seed2DB)
			if gotDB < floorDB {
				t.Errorf("%s latent %.2f dB fell below floor %.2f dB", tc.name, gotDB, floorDB)
			}
			if tc.distinct && gotDB <= vsOffDB {
				t.Errorf("%s was not closer to its own recording (%.2f dB) than to guidance-off (%.2f dB)", tc.name, gotDB, vsOffDB)
			}
		})
	}
}
