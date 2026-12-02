//go:build modeltest

package latentvideo

import (
	"context"
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
	"overgo/internal/vitencoder"
)

func readRecordedCameraTensor(t *testing.T, refRoot, run, section string) []float32 {
	t.Helper()
	var rec wanRecordingReceipt
	raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &rec))
	for _, f := range rec.Files {
		if f.Node == "overgo-save-camera" {
			src := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, run, section, f.Name)))(t)
			defer src.Close()
			info, ok := src.Tensors["tensor"]
			if !ok {
				t.Fatalf("%s/%s: missing tensor key in %s", run, section, f.Name)
			}
			return testcheck.Must(safetensors.ReadF32(info))(t)
		}
	}
	t.Fatalf("%s/%s: no overgo-save-camera tensor recorded", run, section)
	return nil
}

// TestTheCameraEmbeddingMatchesComfyUIs checks WanCameraEmbedding against
// ComfyUI's recorded overgo-save-camera tensors for both recorded camera moves
// ("Zoom In" and "Pan Right" at 832x480, 81 frames, speed 1.0).
func TestTheCameraEmbeddingMatchesComfyUIs(t *testing.T) {
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")

	cases := []struct {
		section string
		pose    string
	}{
		{section: "camera-zoom-in", pose: "Zoom In"},
		{section: "camera-pan-right", pose: "Pan Right"},
	}
	for _, tc := range cases {
		t.Run(tc.section, func(t *testing.T) {
			want := readRecordedCameraTensor(t, refRoot, "pass-1", tc.section)
			got := testcheck.Must(WanCameraEmbedding(tc.pose, 832, 480, 81, 1.0))(t)
			if len(got) != len(want) {
				t.Fatalf("%s: got %d elements, want %d", tc.section, len(got), len(want))
			}
			var maxAbs float64
			for i := range want {
				if d := math.Abs(float64(got[i] - want[i])); d > maxAbs {
					maxAbs = d
				}
			}
			snr := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			t.Logf("%s (%s): SNR=%.2f dB, maxAbs=%.3e", tc.section, tc.pose, snr, maxAbs)
			if snr < 90 || maxAbs > 1e-4 {
				t.Errorf("%s camera embedding diverged: SNR=%.2f dB, maxAbs=%.3e", tc.section, snr, maxAbs)
			}
		})
	}
}

// TestTheCameraLatentMeetsItsFloor runs wan2.1_fun_camera_v1.1_1.3B_bf16
// (832x480, 81f, shift 8, 20 steps, uni_pc/simple, cfg 6) through overgo's
// shared UMT5 FP8 text encoder, CLIP Vision H + WanImageProjector, Wan VAE +
// BuildWanConditioning(WanConditioningCamera), WanCameraEmbedding +
// WanCamAdapter, and denoiser, holding both "Zoom In" (camera-zoom-in) and
// "Pan Right" (camera-pan-right) latents to ComfyUI's recorded pass-1/seed-2 floors.
func TestTheCameraLatentMeetsItsFloor(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	clipvPath := filepath.Join(wanRoot, "clip_vision", "clip_vision_h.safetensors")

	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	if !ditCfg.HasCameraAdapter {
		t.Fatal("wan2.1_fun_camera_v1.1_1.3B_bf16 was not detected as HasCameraAdapter")
	}
	geom := testcheck.Must(ditCfg.CompileLatentGeometry(81, 832, 480))(t)

	readRec := func(run, section string) wanRecordingReceipt {
		var rec wanRecordingReceipt
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		return rec
	}

	// 1. Encode official Camera positive and negative prompts through UMT5 FP8.
	posPrompt := "a peaceful alpine valley with a red wooden barn beside a winding river and pine trees under soft morning clouds"
	negPrompt := readWanTemplateNegativePrompt(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/video_wan2.1_fun_camera_v1.1_1.3B.json"))
	textSpec := TextConditioningSpec{
		EncoderCheckpoint:   umt5Path,
		SequenceLength:      ditCfg.TextLen,
		RelativeMaxDistance: 128,
		NormEps:             1e-6,
		Card:                true,
	}
	projWeights, projBytes, err := loadProjectionWeights(ditPath)
	testcheck.NoError(t, err)
	conditioned := testcheck.Must(textConditioningsWithWeights(ctx, textSpec, projWeights, projBytes, posPrompt, negPrompt))(t)
	testcheck.Must(ReleaseCardEncoders(ctx))(t)

	// 2. Encode the start picture through shared CLIP Vision H + img_emb.
	startPNG := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_camera_start.png")))(t)
	clipEnc := testcheck.Must(vitencoder.LoadCLIPVision(clipvPath))(t)
	clipCard := testcheck.Must(clipEnc.OpenCard(ctx, 0))(t)
	penultimate := testcheck.Must(clipCard.PenultimateTokens(ctx, startPNG))(t)
	testcheck.NoError(t, clipCard.Close())
	imgProj := testcheck.Must(LoadWanImageProjector(ditPath))(t)
	imgTokens := testcheck.Must(imgProj.Project(penultimate))(t)
	condCtx := slices.Concat(imgTokens, conditioned[0].Context)
	uncondCtx := slices.Concat(imgTokens, conditioned[1].Context)

	// 3. Build WanCameraImageToVideo start-image conditioning latent through Wan VAE.
	startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_camera_start.png"))
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	encPlan := testcheck.Must(CompileVAEEncoderPlan(vaeMetas))(t)
	encSess := testcheck.Must(newVAEEncoderCUDASession(vaePath, encPlan, 0))(t)
	camCond := testcheck.Must(BuildWanConditioning(ctx, func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
		lat, _, encErr := encSess.Encode(c, plan, source)
		return lat, encErr
	}, WanConditioningRequest{
		Mode: WanConditioningCamera,
		Profile: SourceCodecProfile{
			InputChannels:  media.RGBChannels,
			LatentChannels: len(profile.LatentStats.Mean),
			Stride:         profile.Policy.VAEStride,
			LatentStats:    profile.LatentStats,
		},
		Width:       832,
		Height:      480,
		Frames:      81,
		StartImages: []image.Image{startImg},
	}))(t)
	testcheck.NoError(t, encSess.Close())

	// 4. Precompute WanCamAdapter token biases for both camera moves, then free
	// the adapter's GPU session before compiling the denoiser.
	adapter := testcheck.Must(LoadWanCamAdapter(ditPath))(t)
	zoomEmb := testcheck.Must(WanCameraEmbedding("Zoom In", 832, 480, 81, 1.0))(t)
	zoomBias := testcheck.Must(adapter.Project(ctx, zoomEmb, geom.LatentFrames, 480, 832))(t)
	panEmb := testcheck.Must(WanCameraEmbedding("Pan Right", 832, 480, 81, 1.0))(t)
	panBias := testcheck.Must(adapter.Project(ctx, panEmb, geom.LatentFrames, 480, 832))(t)
	testcheck.NoError(t, adapter.Close(ctx))

	// 5. Open the resident BF16 denoiser session once and sample both moves.
	weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	prog := testcheck.Must(compileDenoiserProgram(ditCfg, weights, geom, DenoiserPrecision{
		MatmulWeights:         dtype.BF16,
		RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
	}, denoiserHistory{}, sampling.NormalizedAttention{}))(t)
	sess := testcheck.Must(NewDenoiserCUDASession(prog, 0))(t)
	testcheck.NoError(t, weights.Close())
	t.Cleanup(func() { testcheck.NoError(t, sess.Close()) })

	plane := geom.LatentFrames * geom.LatentHeight * geom.LatentWidth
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

	initNoise := testcheck.Must(torchrng.CPUNormal(10401, geom.Elements()))(t)

	var gotLatents [2][]float32
	cases := []struct {
		idx     int
		section string
		pose    string
		bias    []float32
	}{
		{idx: 0, section: "camera-zoom-in", pose: "Zoom In", bias: zoomBias},
		{idx: 1, section: "camera-pan-right", pose: "Pan Right", bias: panBias},
	}
	for _, tc := range cases {
		t.Run(tc.section, func(t *testing.T) {
			res := testcheck.Must(sess.Denoise(ctx, DenoiseRequest{
				Steps:              20,
				Shift:              8,
				GuideScale:         6,
				Sampler:            WanSamplerComfyUniPC,
				Schedule:           sampling.ScheduleSimple,
				CondContext:        condCtx,
				UncondContext:      uncondCtx,
				ConditioningLatent: camCond.ModelInput,
				CameraBias:         tc.bias,
				InitialSample:      initNoise,
			}))(t)
			got := denorm(res.Latent)
			gotLatents[tc.idx] = got
			want := readRecordedWanLatent(t, refRoot, "pass-1", tc.section, readRec("pass-1", tc.section))
			seed2 := readRecordedWanLatent(t, refRoot, "seed-2", tc.section, readRec("seed-2", tc.section))
			seed2DB := testcheck.Must(testutil.LatentDecibels(seed2, want))(t)
			floorDB := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2DB))(t)
			gotDB := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			gotVsSeed2 := testcheck.Must(testutil.LatentDecibels(got, seed2))(t)
			t.Logf("%s (%s): got=%.2f dB, floor=%.2f dB (seed-2=%.2f dB, got-vs-seed2=%.2f dB)",
				tc.section, tc.pose, gotDB, floorDB, seed2DB, gotVsSeed2)
			if gotDB < floorDB {
				t.Errorf("%s latent %.2f dB fell below floor %.2f dB", tc.section, gotDB, floorDB)
			}
			if gotDB <= gotVsSeed2 {
				t.Errorf("%s latent matched seed-2 (%.2f dB) as closely as seed-1 (%.2f dB)", tc.section, gotVsSeed2, gotDB)
			}
		})
	}
	crossDB := testcheck.Must(testutil.LatentDecibels(gotLatents[0], gotLatents[1]))(t)
	t.Logf("camera-zoom-in vs camera-pan-right separation: %.2f dB", crossDB)
	if crossDB > 20 {
		t.Errorf("Zoom In and Pan Right latents barely differ (%.2f dB)", crossDB)
	}
}
