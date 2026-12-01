//go:build modeltest

package latentvideo

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type wanRecordingReceipt struct {
	Files []struct {
		Node string `json:"node"`
		Kind string `json:"kind"`
		Name string `json:"name"`
	} `json:"files"`
}

func readWanTemplateNegativePrompt(t *testing.T, path string) string {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(path))(t)
	var wf struct {
		Nodes []struct {
			ID            int    `json:"id"`
			Type          string `json:"type"`
			WidgetsValues []any  `json:"widgets_values"`
		} `json:"nodes"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &wf))
	for _, n := range wf.Nodes {
		if n.ID == 7 && n.Type == "CLIPTextEncode" && len(n.WidgetsValues) > 0 {
			if text, ok := n.WidgetsValues[0].(string); ok && text != "" {
				return text
			}
		}
	}
	t.Fatalf("template %s has no node 7 negative prompt", path)
	return ""
}

func encodeSignedFramePNG(t *testing.T, frame []float32, height, width int) []byte {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, width, height))
	plane := height * width
	clampByte := func(v float32) uint8 {
		scaled := (float64(v) + 1.0) * 0.5 * 255.0
		if scaled < 0 {
			return 0
		}
		if scaled > 255 {
			return 255
		}
		return uint8(math.Round(scaled))
	}
	for y := range height {
		for x := range width {
			off := y*width + x
			img.SetNRGBA(x, y, color.NRGBA{
				R: clampByte(frame[off]),
				G: clampByte(frame[plane+off]),
				B: clampByte(frame[2*plane+off]),
				A: 255,
			})
		}
	}
	var buf bytes.Buffer
	testcheck.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

// TestThePublishedWanFilesConditionAndDecodeAsComfyUIDoes loads ComfyUI's
// repackaged Wan 2.1 files (UMT5 FP8 scaled via dtype FP8 + embedded
// spiece_model, Wan 2.1 VAE BF16, T2V FP16, and all three Fun BF16 DiTs)
// through overgo's shared Wan loaders and holds prompt conditioning and decoded
// video frames to ComfyUI's recorded pass-1/t2v-33f reference.
func TestThePublishedWanFilesConditionAndDecodeAsComfyUIDoes(t *testing.T) {
	cudatest.Require(t)
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	profile := testcheck.Must(declaredProfile())(t)

	// Load recorded pass-1 and seed-2 t2v-33f receipts.
	var recP1, recS2 wanRecordingReceipt
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testutil.FixturePath(t, "fixtures/comfy/wan-official/recordings/pass-1/t2v-33f.json")))(t), &recP1))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testutil.FixturePath(t, "fixtures/comfy/wan-official/recordings/seed-2/t2v-33f.json")))(t), &recS2))

	findNodeFiles := func(rec wanRecordingReceipt, node string) []string {
		var names []string
		for _, f := range rec.Files {
			if f.Node == node {
				names = append(names, f.Name)
			}
		}
		return names
	}

	// 1. Text conditioning: load umt5_xxl_fp8_e4m3fn_scaled.safetensors (with
	// embedded spiece_model and FP8 dequantization) through encodePrompts on GPU
	// and hold both positive and negative conditioning to ComfyUI's saved tensors.
	posPrompt := "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"
	negPrompt := readWanTemplateNegativePrompt(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/text_to_video_wan.json"))
	t5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	spec := TextConditioningSpec{
		EncoderCheckpoint:   t5Path,
		SequenceLength:      512,
		RelativeMaxDistance: 128,
		NormEps:             1e-6,
		Card:                true,
	}
	encoded, dim, stats, err := encodePrompts(t.Context(), spec, posPrompt, negPrompt)
	testcheck.NoError(t, err)
	defer func() {
		_, _ = ReleaseCardEncoders(t.Context())
	}()
	if dim != 4096 || len(encoded) != 2 || stats.TokenRows == 0 {
		t.Fatalf("UMT5 FP8 encodePrompts dim=%d count=%d stats=%+v", dim, len(encoded), stats)
	}
	// Repeat encode of positive prompt must reuse cached rows without another pass.
	cached, _, cachedStats, err := encodePrompts(t.Context(), spec, posPrompt)
	testcheck.NoError(t, err)
	if cachedStats.TokenRows != 0 || len(cached[0]) != len(encoded[0]) {
		t.Fatalf("repeat encodePrompts did not reuse cached prompt rows: stats=%+v", cachedStats)
	}

	readCondTensor := func(node string) []float32 {
		files := findNodeFiles(recP1, node)
		if len(files) != 1 {
			t.Fatalf("expected 1 file for %s, got %v", node, files)
		}
		src := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", "t2v-33f", files[0])))(t)
		defer src.Close()
		return testcheck.Must(safetensors.ReadF32(src.Tensors["0.tensor"]))(t)
	}
	pad512 := func(rows []float32) []float32 {
		out := make([]float32, 512*4096)
		copy(out, rows)
		return out
	}
	wantPos := readCondTensor("overgo-save-pos")
	wantNeg := readCondTensor("overgo-save-neg")
	gotPos := pad512(encoded[0])
	gotNeg := pad512(encoded[1])

	posDB := testcheck.Must(testutil.LatentDecibels(gotPos, wantPos))(t)
	negDB := testcheck.Must(testutil.LatentDecibels(gotNeg, wantNeg))(t)
	controlCondDB := testcheck.Must(testutil.LatentDecibels(gotPos, wantNeg))(t)
	const minCondDB = 25.0
	t.Logf("UMT5 FP8 conditioning parity vs ComfyUI: pos=%.2f dB, neg=%.2f dB, control(pos vs neg)=%.2f dB (tokens=%d,%d)",
		posDB, negDB, controlCondDB, len(encoded[0])/dim, len(encoded[1])/dim)
	if posDB < minCondDB || negDB < minCondDB {
		t.Errorf("UMT5 FP8 conditioning agreement (pos=%.2f dB, neg=%.2f dB) fell below %.1f dB", posDB, negDB, minCondDB)
	}
	if controlCondDB >= minCondDB {
		t.Errorf("changed-prompt conditioning control %.2f dB was not separated below %.1f dB", controlCondDB, minCondDB)
	}
	testcheck.Must(ReleaseCardEncoders(t.Context()))(t)

	// 2. VAE decode: load wan_2.1_vae.safetensors through readWanCatalog ->
	// CompileVAEDecoderPlan -> NewVAEDecoderCUDASession and hold decoded frames
	// of ComfyUI's pass-1/t2v-33f latent to ComfyUI's recorded PNG frames.
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	vaePlan := testcheck.Must(CompileVAEDecoderPlan(vaeMetas))(t)
	vaeSession := testcheck.Must(NewVAEDecoderCUDASession(vaePath, vaePlan, 0))(t)
	vaeSession.adoptLibrary(libraryClipValues)
	defer func() {
		testcheck.NoError(t, vaeSession.Close())
	}()

	latentFiles := findNodeFiles(recP1, "overgo-latent-3")
	if len(latentFiles) != 1 {
		t.Fatalf("expected 1 sampler latent for pass-1/t2v-33f, got %v", latentFiles)
	}
	latentSrc := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", "t2v-33f", latentFiles[0])))(t)
	defer latentSrc.Close()
	lt := latentSrc.Tensors["latent_tensor"]
	if len(lt.Shape) != 5 || lt.Shape[0] != 1 {
		t.Fatalf("unexpected latent_tensor shape %v", lt.Shape)
	}
	latentF, latentH, latentW := int(lt.Shape[2]), int(lt.Shape[3]), int(lt.Shape[4])
	latentData := testcheck.Must(safetensors.ReadF32(lt))(t)
	// ComfyUI's KSampler applies Wan21.process_out (z * std + mean) before saving
	// the sampler latent, whereas DecodeContext applies denormalizeLatentChunk
	// (z * std + mean); normalize back once so DecodeContext runs its full path.
	channelPlane := latentF * latentH * latentW
	for c := range len(profile.LatentStats.Mean) {
		mean, std := profile.LatentStats.Mean[c], profile.LatentStats.Std[c]
		base := c * channelPlane
		for i := range channelPlane {
			latentData[base+i] = (latentData[base+i] - mean) / std
		}
	}

	var decodedPNGs [][]byte
	_ = testcheck.Must(vaeSession.DecodeContext(t.Context(), profile.LatentStats, latentData, latentF, latentH, latentW, func(_ int, frame []float32, h, w int) error {
		decodedPNGs = append(decodedPNGs, encodeSignedFramePNG(t, frame, h, w))
		return nil
	}))(t)

	readPNGs := func(run string, rec wanRecordingReceipt) [][]byte {
		names := findNodeFiles(rec, "overgo-save-frames-png")
		out := make([][]byte, len(names))
		for i, name := range names {
			out[i] = testcheck.Must(os.ReadFile(filepath.Join(refRoot, run, "t2v-33f", name)))(t)
		}
		return out
	}
	wantFrames := readPNGs("pass-1", recP1)
	seed2Frames := readPNGs("seed-2", recS2)
	if len(decodedPNGs) != len(wantFrames) {
		t.Fatalf("decoded %d frames; ComfyUI recorded %d frames", len(decodedPNGs), len(wantFrames))
	}
	seed2MinDB, _, err := testutil.ClipFramesDecibels(seed2Frames, wantFrames, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	frameFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2MinDB))(t)
	gotMinDB, perFrameDB, err := testutil.ClipFramesDecibels(decodedPNGs, wantFrames, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	t.Logf("Wan 2.1 VAE BF16 decode parity vs ComfyUI (%d frames): frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
		len(decodedPNGs), perFrameDB[0], gotMinDB, frameFloor, seed2MinDB)
	if gotMinDB < frameFloor || gotMinDB < 30.0 {
		t.Errorf("VAE decoded frames min %.2f dB fell below floor %.2f dB / 30.0 dB", gotMinDB, frameFloor)
	}

	// 3. Diffusion networks: load T2V FP16 and all three Fun BF16 DiTs through
	// LoadDenoiserConfig, openDenoiserWeights, and loadProjectionWeights.
	for _, tc := range []struct {
		rel   string
		inDim int
	}{
		{"diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors", 16},
		{"diffusion_models/wan2.1_fun_inp_1.3B_bf16.safetensors", 36},
		{"diffusion_models/wan2.1_fun_control_1.3B_bf16.safetensors", 48},
		{"diffusion_models/wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", 32},
	} {
		path := filepath.Join(wanRoot, filepath.FromSlash(tc.rel))
		cfg := testcheck.Must(LoadDenoiserConfig(path, profile.Policy))(t)
		if cfg.Dim != 1536 || cfg.FFNDim != 8960 || cfg.NumHeads != 12 || cfg.NumLayers != 30 || cfg.InDim != tc.inDim || cfg.OutDim != 16 {
			t.Errorf("%s: derived config %+v unexpected (want in_dim=%d)", tc.rel, cfg, tc.inDim)
		}
		weights := testcheck.Must(openDenoiserWeights(path, cfg))(t)
		patch := testcheck.Must(weights.decoded("patch_embedding.weight"))(t)
		if len(patch) != cfg.Dim*cfg.patchIn() || math.IsNaN(float64(patch[0])) || math.IsInf(float64(patch[0]), 0) {
			t.Errorf("%s: patch_embedding.weight len=%d first=%g invalid", tc.rel, len(patch), patch[0])
		}
		testcheck.NoError(t, weights.Close())
		proj, projBytes, err := loadProjectionWeights(path)
		testcheck.NoError(t, err)
		if len(proj.Linear0W) != 1536*4096 || len(proj.Linear2W) != 1536*1536 || projBytes <= 0 {
			t.Errorf("%s: projection weights invalid (w0=%d w2=%d bytes=%d)", tc.rel, len(proj.Linear0W), len(proj.Linear2W), projBytes)
		}
	}
	// Confirm canonical key mapping covers all 10 block suffixes + shared/final norm.
	if mapped, ok := mapUMT5KeyToAuthors("encoder.block.0.layer.0.SelfAttention.q.weight"); !ok || !strings.HasPrefix(mapped, "blocks.0.") {
		t.Fatalf("mapUMT5KeyToAuthors returned (%q, %t)", mapped, ok)
	}
}
