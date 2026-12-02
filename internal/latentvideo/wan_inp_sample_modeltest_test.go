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
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
	"overgo/internal/vitencoder"
)

// TestThePictureToVideoLatentMeetsItsFloors runs the official Wan 2.1 Fun 1.3B
// InP workflow (480x768, 81f, shift 5, 20 steps, uni_pc/simple, cfg 6) through
// overgo's shared UMT5 text encoder, VAE conditioning builder, CLIP Vision H
// encoder + Wan image projector, denoiser, and official guidance (SLG +
// CFG-Zero*), holding start+end (guidance on and off) and start-only (guidance
// on) to ComfyUI's recorded pass-1/seed-2 floors and verifying another seed
// produces a distinct trajectory.
func TestThePictureToVideoLatentMeetsItsFloors(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_inp_1.3B_bf16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	clipvPath := filepath.Join(wanRoot, "clip_vision", "clip_vision_h.safetensors")

	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	geom := testcheck.Must(ditCfg.CompileLatentGeometry(81, 480, 768))(t)

	// 1. Encode official InP positive and negative prompts through UMT5 FP8.
	posPrompt := "a coastal lighthouse transitioning slowly from golden sunrise to deep twilight sky, calm ocean waves"
	negPrompt := readWanTemplateNegativePrompt(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_inp.json"))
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

	// 2. Encode the start picture through shared CLIP Vision H and project
	// penultimate tokens through Wan's img_emb MLP.
	startPNG := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_inp_start.png")))(t)
	clipEnc := testcheck.Must(vitencoder.LoadCLIPVision(clipvPath))(t)
	clipCard := testcheck.Must(clipEnc.OpenCard(ctx, 0))(t)
	penultimate := testcheck.Must(clipCard.PenultimateTokens(ctx, startPNG))(t)
	testcheck.NoError(t, clipCard.Close())
	imgProj := testcheck.Must(LoadWanImageProjector(ditPath))(t)
	imgTokens := testcheck.Must(imgProj.Project(penultimate))(t)
	condCtx := slices.Concat(imgTokens, conditioned[0].Context)
	uncondCtx := slices.Concat(imgTokens, conditioned[1].Context)

	// 3. Build start+end and start-only conditioning latents through the shared
	// Wan VAE encoder and BuildWanConditioning.
	startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_start.png"))
	endImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_end.png"))
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	encPlan := testcheck.Must(CompileVAEEncoderPlan(vaeMetas))(t)
	encSession := testcheck.Must(newVAEEncoderCUDASession(vaePath, encPlan, 0))(t)
	encode := func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
		lat, _, encErr := encSession.Encode(c, plan, source)
		return lat, encErr
	}
	codecProfile := SourceCodecProfile{
		InputChannels:  media.RGBChannels,
		LatentChannels: len(profile.LatentStats.Mean),
		Stride:         profile.Policy.VAEStride,
		LatentStats:    profile.LatentStats,
	}
	condBoth := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
		Mode: WanConditioningInP, Profile: codecProfile, Width: 480, Height: 768, Frames: 81,
		StartImages: []image.Image{startImg}, EndImages: []image.Image{endImg},
	}))(t)
	condStartOnly := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
		Mode: WanConditioningInP, Profile: codecProfile, Width: 480, Height: 768, Frames: 81,
		StartImages: []image.Image{startImg},
	}))(t)
	testcheck.NoError(t, encSession.Close())

	// 4. Open wan2.1_fun_inp_1.3B_bf16 once and run the three full official
	// trajectories plus a different-seed check.
	weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	program := testcheck.Must(compileDenoiserProgram(
		ditCfg, weights, geom,
		DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
		denoiserHistory{}, sampling.NormalizedAttention{},
	))(t)
	session := testcheck.Must(NewDenoiserCUDASession(program, 0))(t)
	testcheck.NoError(t, weights.Close())
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })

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
	readRec := func(run, section string) wanRecordingReceipt {
		var rec wanRecordingReceipt
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		return rec
	}

	initSeed1 := testcheck.Must(torchrng.CPUNormal(10201, geom.Elements()))(t)
	initSeed2 := testcheck.Must(torchrng.CPUNormal(20201, geom.Elements()))(t)
	officialGuidance := sampling.Guidance{
		SkipLayer:         sampling.SkipLayerGuidance{Blocks: "9,10", Scale: 3, StartPercent: 0.01, EndPercent: 0.8, Shift: 8},
		ProjectedDenoised: true,
	}

	cases := []struct {
		name       string
		section    string
		condLatent []float32
		guidance   sampling.Guidance
	}{
		{name: "start-and-end-guidance-on", section: "inp-published", condLatent: condBoth.ModelInput, guidance: officialGuidance},
		{name: "start-only-guidance-on", section: "inp-start-only", condLatent: condStartOnly.ModelInput, guidance: officialGuidance},
		{name: "start-and-end-guidance-off", section: "inp-guidance-off", condLatent: condBoth.ModelInput},
	}

	var pubFloorDB float64
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := testcheck.Must(session.Denoise(ctx, DenoiseRequest{
				Steps:              20,
				Shift:              5.0,
				GuideScale:         6.0,
				Sampler:            WanSamplerComfyUniPC,
				Schedule:           sampling.ScheduleSimple,
				Guidance:           tc.guidance,
				CondContext:        condCtx,
				UncondContext:      uncondCtx,
				ConditioningLatent: tc.condLatent,
				InitialSample:      initSeed1,
			}))(t)
			got := denorm(res.Latent)
			want := readRecordedWanLatent(t, refRoot, "pass-1", tc.section, readRec("pass-1", tc.section))
			seed2 := readRecordedWanLatent(t, refRoot, "seed-2", tc.section, readRec("seed-2", tc.section))
			seed2DB := testcheck.Must(testutil.LatentDecibels(seed2, want))(t)
			floorDB := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2DB))(t)
			if tc.section == "inp-published" {
				pubFloorDB = floorDB
			}
			gotDB := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			vsSeed2DB := testcheck.Must(testutil.LatentDecibels(got, seed2))(t)
			t.Logf("%s (%s): got=%.2f dB, floor=%.2f dB (seed-2=%.2f dB, got-vs-seed2=%.2f dB)",
				tc.name, tc.section, gotDB, floorDB, seed2DB, vsSeed2DB)
			if gotDB < floorDB {
				t.Errorf("%s latent %.2f dB fell below floor %.2f dB (seed-2=%.2f dB)", tc.name, gotDB, floorDB, seed2DB)
			}
			if gotDB <= vsSeed2DB {
				t.Errorf("%s latent matched seed-2 (%.2f dB) as closely as seed-1 (%.2f dB)", tc.name, vsSeed2DB, gotDB)
			}
		})
	}

	t.Run("another-seed-differs", func(t *testing.T) {
		runShort := func(initSample []float32) []float32 {
			res := testcheck.Must(session.Denoise(ctx, DenoiseRequest{
				Steps:              2,
				Shift:              5.0,
				GuideScale:         6.0,
				Sampler:            WanSamplerComfyUniPC,
				Schedule:           sampling.ScheduleSimple,
				Guidance:           officialGuidance,
				CondContext:        condCtx,
				UncondContext:      uncondCtx,
				ConditioningLatent: condBoth.ModelInput,
				InitialSample:      initSample,
			}))(t)
			return res.Latent
		}
		a := runShort(initSeed1)
		b := runShort(initSeed2)
		diffDB := testcheck.Must(testutil.LatentDecibels(b, a))(t)
		t.Logf("another-seed-differs (2 steps, seed 10201 vs 20201): %.2f dB (floor=%.2f dB)", diffDB, pubFloorDB)
		if diffDB >= pubFloorDB {
			t.Errorf("different seeds stayed at %.2f dB >= same-seed floor %.2f dB", diffDB, pubFloorDB)
		}
	})
}
