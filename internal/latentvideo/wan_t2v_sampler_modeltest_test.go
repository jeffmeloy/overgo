//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
)

func wanNodeFiles(rec wanRecordingReceipt, node string) []string {
	var names []string
	for _, f := range rec.Files {
		if f.Node == node {
			names = append(names, f.Name)
		}
	}
	return names
}

func readRecordedWanLatent(t *testing.T, refRoot, run, section string, rec wanRecordingReceipt) []float32 {
	t.Helper()
	files := wanNodeFiles(rec, "overgo-latent-3")
	if len(files) != 1 {
		t.Fatalf("%s/%s: expected 1 sampler latent, got %v", run, section, files)
	}
	src := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, run, section, files[0])))(t)
	defer src.Close()
	return testcheck.Must(safetensors.ReadF32(src.Tensors["latent_tensor"]))(t)
}

// TestTheOfficialWanLatentMeetsItsFloor holds overgo's official Wan 2.1 1.3B
// T2V trajectory (832x480, 33 frames, 30 steps of ComfyUI uni_pc on the simple
// schedule at shift 8 and guidance 6, from ComfyUI's published safetensors) to
// ComfyUI's recorded pass-1/t2v-33f latent floor against seed-2, and verifies
// that oversized geometries exceeding live free VRAM are refused at session open.
func TestTheOfficialWanLatentMeetsItsFloor(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	profile := testcheck.Must(declaredProfile())(t)

	var recP1, recS2 wanRecordingReceipt
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/recordings/pass-1/t2v-33f.json")))(t), &recP1))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/recordings/seed-2/t2v-33f.json")))(t), &recS2))

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")

	// 1. Live free VRAM refusal at session open: the largest square geometry of
	// the profile's clip the kernels address (its widest activation, FFNDim
	// values a token, within uint32 elements) is refused before uploading
	// weights where its working set exceeds live free VRAM.
	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	widest := uint64(max(ditCfg.FFNDim, ditCfg.Dim))
	bounds := profileControlBounds(profile, ditCfg)
	widthStep, heightStep := bounds["width"].Step, bounds["height"].Step
	oneToken := testcheck.Must(ditCfg.CompileLatentGeometry(profile.Generation.Frames, widthStep, heightStep))(t)
	side := int(math.Sqrt(float64(math.MaxUint32 / widest / uint64(oneToken.Seq))))
	oversizedGeom := testcheck.Must(ditCfg.CompileLatentGeometry(profile.Generation.Frames, side*widthStep, side*heightStep))(t)
	if uint64(oversizedGeom.Seq)*widest > math.MaxUint32 {
		t.Fatalf("the oversized geometry's %d tokens of %d values pass uint32 elements", oversizedGeom.Seq, widest)
	}
	oversizedWeights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	oversizedProg := testcheck.Must(compileDenoiserProgram(
		ditCfg, oversizedWeights, oversizedGeom,
		DenoiserPrecision{MatmulWeights: dtype.F32, RoundAttentionStorage: false},
		denoiserHistory{}, sampling.NormalizedAttention{},
	))(t)
	oversizedSess, memErr := NewDenoiserCUDASession(oversizedProg, 0)
	if oversizedSess != nil {
		_ = oversizedSess.Close()
	}
	testcheck.NoError(t, oversizedWeights.Close())
	if _, ok := errors.AsType[*executor.MemoryCapacityError](memErr); !ok {
		t.Fatalf("oversized %dx%dx%d F32 session open (%d tokens) returned %v; want *executor.MemoryCapacityError", side*widthStep, side*heightStep, profile.Generation.Frames, oversizedGeom.Seq, memErr)
	}
	t.Logf("oversized session refused at open: %v", memErr)

	// 2. Encode the official T2V positive and negative prompts through UMT5 FP8
	// and project through Wan's text_embedding into [512, 1536] contexts.
	posPrompt := "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"
	negPrompt := readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/text_to_video_wan.json"))
	spec := TextConditioningSpec{
		EncoderCheckpoint:   umt5Path,
		SequenceLength:      ditCfg.TextLen,
		RelativeMaxDistance: 128,
		NormEps:             1e-6,
		Card:                true,
	}
	projWeights, projBytes, err := loadProjectionWeights(ditPath)
	testcheck.NoError(t, err)
	conditioned := testcheck.Must(textConditioningsWithWeights(t.Context(), spec, projWeights, projBytes, posPrompt, negPrompt))(t)
	testcheck.Must(ReleaseCardEncoders(t.Context()))(t)

	// 3. Draw ComfyUI's exact CPU MT19937 initial noise for pass-1/t2v-33f (seed 10101).
	geom := testcheck.Must(ditCfg.CompileLatentGeometry(33, 832, 480))(t)
	initNoise := testcheck.Must(torchrng.CPUNormal(10101, geom.Elements()))(t)

	// 4. Denoise 832x480, 33 frames, 30 steps of ComfyUI uni_pc on the simple
	// schedule at shift 8 and guidance 6.
	weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	program := testcheck.Must(compileDenoiserProgram(
		ditCfg, weights, geom,
		DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
		denoiserHistory{}, sampling.NormalizedAttention{},
	))(t)
	session := testcheck.Must(NewDenoiserCUDASession(program, 0))(t)
	testcheck.NoError(t, weights.Close())
	defer func() {
		if session != nil {
			testcheck.NoError(t, session.Close())
		}
	}()

	denoiseRes := testcheck.Must(session.Denoise(t.Context(), DenoiseRequest{
		Steps:         30,
		Shift:         8.0,
		GuideScale:    6.0,
		Schedule:      sampling.ScheduleSimple,
		CondContext:   conditioned[0].Context,
		UncondContext: conditioned[1].Context,
		InitialSample: initNoise,
	}))(t)
	testcheck.NoError(t, session.Close())
	session = nil

	// Compare denormalized latent (matching ComfyUI KSampler's process_latent_out)
	// against ComfyUI's pass-1/t2v-33f recorded latent and seed-2 spread floor.
	gotDenorm := make([]float32, len(denoiseRes.Latent))
	plane := geom.LatentFrames * geom.LatentHeight * geom.LatentWidth
	for c := range len(profile.LatentStats.Mean) {
		mean, std := profile.LatentStats.Mean[c], profile.LatentStats.Std[c]
		base := c * plane
		for i := range plane {
			gotDenorm[base+i] = denoiseRes.Latent[base+i]*std + mean
		}
	}
	wantLatent := readRecordedWanLatent(t, refRoot, "pass-1", "t2v-33f", recP1)
	seed2Latent := readRecordedWanLatent(t, refRoot, "seed-2", "t2v-33f", recS2)
	seed2LatentDB := testcheck.Must(testutil.LatentDecibels(seed2Latent, wantLatent))(t)
	latentFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2LatentDB))(t)
	gotLatentDB := testcheck.Must(testutil.LatentDecibels(gotDenorm, wantLatent))(t)
	t.Logf("Wan 2.1 T2V 33f latent parity vs ComfyUI: got=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)", gotLatentDB, latentFloor, seed2LatentDB)
	if gotLatentDB < latentFloor {
		t.Errorf("T2V 33f denoised latent %.2f dB fell below floor %.2f dB (seed-2=%.2f dB)", gotLatentDB, latentFloor, seed2LatentDB)
	}

	// 5. Decode the denoised latent through Wan 2.1 VAE and check frame floor.
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	vaePlan := testcheck.Must(CompileVAEDecoderPlan(vaeMetas))(t)
	vaeSession := testcheck.Must(NewVAEDecoderCUDASession(vaePath, vaePlan, 0))(t)
	vaeSession.adoptLibrary(libraryClipValues)
	defer func() {
		testcheck.NoError(t, vaeSession.Close())
	}()
	var decodedPNGs [][]byte
	_ = testcheck.Must(vaeSession.DecodeContext(t.Context(), profile.LatentStats, denoiseRes.Latent, geom.LatentFrames, geom.LatentHeight, geom.LatentWidth, func(_ int, frame []float32, h, w int) error {
		decodedPNGs = append(decodedPNGs, encodeSignedFramePNG(t, frame, h, w))
		return nil
	}))(t)
	readPNGs := func(run string, rec wanRecordingReceipt) [][]byte {
		names := wanNodeFiles(rec, "overgo-save-frames-png")
		out := make([][]byte, len(names))
		for i, name := range names {
			out[i] = testcheck.Must(os.ReadFile(filepath.Join(refRoot, run, "t2v-33f", name)))(t)
		}
		return out
	}
	wantFrames := readPNGs("pass-1", recP1)
	seed2Frames := readPNGs("seed-2", recS2)
	seed2MinDB, _, err := testutil.ClipFramesDecibels(seed2Frames, wantFrames, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	frameFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2MinDB))(t)
	gotMinDB, perFrameDB, err := testutil.ClipFramesDecibels(decodedPNGs, wantFrames, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	t.Logf("Wan 2.1 T2V 33f decoded frames vs ComfyUI (%d frames): frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
		len(decodedPNGs), perFrameDB[0], gotMinDB, frameFloor, seed2MinDB)
	if gotMinDB < frameFloor {
		t.Errorf("T2V 33f decoded frames min %.2f dB fell below floor %.2f dB (seed-2=%.2f dB)", gotMinDB, frameFloor, seed2MinDB)
	}
}
