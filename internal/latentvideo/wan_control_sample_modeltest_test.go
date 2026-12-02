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

// TestTheControlLatentMeetsItsFloor runs wan2.1_fun_control_1.3B_bf16
// (960x544, 77f, shift 5, 20 steps, uni_pc/simple, cfg 6) through overgo's
// shared UMT5 FP8 text encoder, CLIP Vision H + WanImageProjector, Wan VAE +
// BuildWanConditioning (control slot fed with ComfyUI's recorded Canny frames
// plus the start picture), denoiser, and official guidance, holding both
// guidance-on (control-published) and guidance-off (control-guidance-off)
// latents to ComfyUI's recorded pass-1/seed-2 floors.
func TestTheControlLatentMeetsItsFloor(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_control_1.3B_bf16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	clipvPath := filepath.Join(wanRoot, "clip_vision", "clip_vision_h.safetensors")

	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	geom := testcheck.Must(ditCfg.CompileLatentGeometry(77, 960, 544))(t)

	readRec := func(run, section string) wanRecordingReceipt {
		var rec wanRecordingReceipt
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		return rec
	}
	recPub := readRec("pass-1", "control-published")

	// 1. Encode official Control positive and negative prompts through UMT5 FP8.
	posPrompt := "a red and white sailboat gliding across bright blue water under drifting white clouds, clear daylight"
	negPrompt := readWanTemplateNegativePrompt(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_control.json"))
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
	startPNG := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_control_start.png")))(t)
	clipEnc := testcheck.Must(vitencoder.LoadCLIPVision(clipvPath))(t)
	clipCard := testcheck.Must(clipEnc.OpenCard(ctx, 0))(t)
	penultimate := testcheck.Must(clipCard.PenultimateTokens(ctx, startPNG))(t)
	testcheck.NoError(t, clipCard.Close())
	imgProj := testcheck.Must(LoadWanImageProjector(ditPath))(t)
	imgTokens := testcheck.Must(imgProj.Project(penultimate))(t)
	condCtx := slices.Concat(imgTokens, conditioned[0].Context)
	uncondCtx := slices.Concat(imgTokens, conditioned[1].Context)

	// 3. Load ComfyUI's 77 recorded Canny frames and build control + start
	// conditioning through Wan VAE encoder and BuildWanConditioning.
	var cannyFrames []image.Image
	for _, f := range recPub.Files {
		if f.Node == "overgo-save-canny" {
			cannyFrames = append(cannyFrames, loadPNGImage(t, filepath.Join(refRoot, "pass-1", "control-published", f.Name)))
		}
	}
	if len(cannyFrames) != 77 {
		t.Fatalf("expected 77 recorded canny frames, got %d", len(cannyFrames))
	}
	startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_control_start.png"))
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
	condBuilt := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
		Mode:          WanConditioningControl,
		Profile:       codecProfile,
		Width:         960,
		Height:        544,
		Frames:        77,
		StartImages:   []image.Image{startImg},
		ControlFrames: cannyFrames,
	}))(t)
	testcheck.NoError(t, encSession.Close())

	// 4. Open wan2.1_fun_control_1.3B_bf16 once and run guidance-on and guidance-off.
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

	initNoise := testcheck.Must(torchrng.CPUNormal(10301, geom.Elements()))(t)
	officialGuidance := sampling.Guidance{
		SkipLayer:         sampling.SkipLayerGuidance{Blocks: "9,10", Scale: 3, StartPercent: 0.01, EndPercent: 0.8, Shift: 8},
		ProjectedDenoised: true,
		TemporalAttention: sampling.TemporalAttentionMultiply{
			SelfStructural: 1.0, SelfTemporal: 1.0, CrossStructural: 1.2, CrossTemporal: 1.3,
		},
	}

	cases := []struct {
		name     string
		section  string
		rec      wanRecordingReceipt
		guidance sampling.Guidance
	}{
		{name: "guidance-on", section: "control-published", rec: recPub, guidance: officialGuidance},
		{name: "guidance-off", section: "control-guidance-off", rec: readRec("pass-1", "control-guidance-off")},
	}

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
				ConditioningLatent: condBuilt.ModelInput,
				InitialSample:      initNoise,
			}))(t)
			got := denorm(res.Latent)
			want := readRecordedWanLatent(t, refRoot, "pass-1", tc.section, tc.rec)
			seed2 := readRecordedWanLatent(t, refRoot, "seed-2", tc.section, readRec("seed-2", tc.section))
			seed2DB := testcheck.Must(testutil.LatentDecibels(seed2, want))(t)
			floorDB := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2DB))(t)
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
}
