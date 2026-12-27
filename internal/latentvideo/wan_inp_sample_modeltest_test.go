//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
	"overgo/internal/vitencoder"
)

// TestWanInPAndGuidanceFloors runs the official Wan 2.1 Fun 1.3B
// InP workflow (480x768, 81f, shift 5, 20 steps, uni_pc/simple, cfg 6) through
// overgo's shared UMT5 text encoder, VAE conditioning builder, CLIP Vision H
// encoder + Wan image projector, denoiser, and official guidance (SLG +
// CFG-Zero*), holding start+end (guidance on and off) and start-only (guidance
// on) to ComfyUI's recorded pass-1/seed-2 floors and verifying another seed
// produces a distinct trajectory.
func TestWanInPAndGuidanceFloors(t *testing.T) {
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	refRoot := roots.References("comfy", "wan-official")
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
	negPrompt := readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_inp.json"))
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
	codecProfile := profile.codecProfile()
	condBoth := testcheck.Must(encSession.conditioning(ctx, WanConditioningRequest{
		Mode: WanConditioningInP, Profile: codecProfile, Width: 480, Height: 768, Frames: 81,
		StartImages: []image.Image{startImg}, EndImages: []image.Image{endImg},
	}))(t)
	condStartOnly := testcheck.Must(encSession.conditioning(ctx, WanConditioningRequest{
		Mode: WanConditioningInP, Profile: codecProfile, Width: 480, Height: 768, Frames: 81,
		StartImages: []image.Image{startImg},
	}))(t)
	testcheck.NoError(t, encSession.Close())

	// 4. Open wan2.1_fun_inp_1.3B_bf16 once and run three live and two
	// recorded-conditioning trajectories plus a different-seed check.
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
	readRec := func(t *testing.T, run, section string) wanRecordingReceipt {
		var rec wanRecordingReceipt
		raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		return rec
	}

	initSeed1 := testcheck.Must(torchrng.CPUNormal(10201, geom.Elements()))(t)
	initSeed2 := testcheck.Must(torchrng.CPUNormal(20201, geom.Elements()))(t)
	officialGuidance := sampling.Guidance{
		SkipLayer:         sampling.SkipLayerGuidance{Blocks: "9,10", Scale: 3, StartPercent: 0.01, EndPercent: 0.8, Shift: 8},
		ProjectedDenoised: true,
	}

	live := DenoiseRequest{CondContext: condCtx, UncondContext: uncondCtx, ConditioningLatent: condBoth.ModelInput, Guidance: officialGuidance}
	start := live
	start.ConditioningLatent = condStartOnly.ModelInput
	off := live
	off.Guidance = sampling.Guidance{}
	recOff := readRec(t, "pass-1", "inp-guidance-off")
	slg := recordedInP(t, refRoot, recOff, ditCfg, projWeights, imgProj, profile.LatentStats, plane)
	cfg := slg
	slg.Guidance.SkipLayer = officialGuidance.SkipLayer
	cfg.Guidance.ProjectedDenoised = true

	run := func(t *testing.T, req DenoiseRequest, steps int, noise []float32) []float32 {
		t.Helper()
		req.Steps, req.Shift, req.GuideScale = steps, 5.0, 6.0
		req.Sampler, req.Schedule, req.InitialSample = WanSamplerComfyUniPC, sampling.ScheduleSimple, noise
		return testcheck.Must(session.Denoise(t.Context(), req))(t).Latent
	}
	reference := func(t *testing.T, pass, section string) []float32 {
		t.Helper()
		return readRecordedWanLatent(t, refRoot, pass, section, readRec(t, pass, section))
	}
	wantOff := readRecordedWanLatent(t, refRoot, "pass-1", "inp-guidance-off", recOff)
	type pair struct {
		first, second []float32
		spread, floor float64
	}
	compare := func(section string, first []float32) pair {
		second := reference(t, "seed-2", section)
		spread := testcheck.Must(testutil.LatentDecibels(second, first))(t)
		return pair{first, second, spread, testcheck.Must(testutil.FloorFromSpread(math.Inf(1), spread))(t)}
	}
	published := compare("inp-published", reference(t, "pass-1", "inp-published"))
	startOnly := compare("inp-start-only", reference(t, "pass-1", "inp-start-only"))
	disabled := compare("inp-guidance-off", wantOff)
	for _, tc := range []struct {
		name, section string
		request       DenoiseRequest
		control       pair
		ablation      bool
	}{
		{"start-and-end-guidance-on", "inp-published", live, published, false},
		{"start-only-guidance-on", "inp-start-only", start, startOnly, false},
		{"start-and-end-guidance-off", "inp-guidance-off", off, disabled, false},
		{"only-slg", "inp-only-slg", slg, disabled, true},
		{"only-cfg-zero-star", "inp-only-cfg-zero-star", cfg, disabled, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := denorm(run(t, tc.request, 20, initSeed1))
			want, against, label := tc.control.first, tc.control.second, "seed-2"
			// Ablations share the guidance-off seed spread and must also
			// match their own recording more closely than guidance-off.
			if tc.ablation {
				want, against, label = reference(t, "pass-1", tc.section), wantOff, "guidance-off"
			}
			floorDB, seed2DB := tc.control.floor, tc.control.spread
			gotDB := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			otherDB := testcheck.Must(testutil.LatentDecibels(got, against))(t)
			t.Logf("%s (%s): got=%.2f dB, floor=%.2f dB (seed-2=%.2f dB, got-vs-%s=%.2f dB)", tc.name, tc.section, gotDB, floorDB, seed2DB, label, otherDB)
			if gotDB < floorDB {
				t.Errorf("%s latent %.2f dB fell below floor %.2f dB (seed-2=%.2f dB)", tc.name, gotDB, floorDB, seed2DB)
			}
			if gotDB <= otherDB {
				t.Errorf("%s was not closer to its own recording (%.2f dB) than to %s (%.2f dB)", tc.name, gotDB, label, otherDB)
			}
		})
	}
	t.Run("another-seed-differs", func(t *testing.T) {
		a := run(t, live, 2, initSeed1)
		b := run(t, live, 2, initSeed2)
		diffDB := testcheck.Must(testutil.LatentDecibels(b, a))(t)
		t.Logf("another-seed-differs (2 steps, seed 10201 vs 20201): %.2f dB (floor=%.2f dB)", diffDB, published.floor)
		if diffDB >= published.floor {
			t.Errorf("different seeds stayed at %.2f dB >= same-seed floor %.2f dB", diffDB, published.floor)
		}
	})
}
