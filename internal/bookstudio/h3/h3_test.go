package h3

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestInspectSafetensorsClassifiesPrunedH3AndLoRA(t *testing.T) {
	// Write a tiny valid safetensors file mimicking a pruned int8_convrot H3 Ref2VA checkpoint.
	h3Path := filepath.Join(t.TempDir(), "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
	writeFakeSafetensors(t, h3Path, map[string]any{
		"blocks.0.attn.qkv.weight": map[string]any{"dtype": "I8", "shape": []int{1024, 1024}, "data_offsets": []int{0, 1048576}},
		"blocks.1.attn.qkv.weight": map[string]any{"dtype": "I8", "shape": []int{1024, 1024}, "data_offsets": []int{1048576, 2097152}},
		"blocks.1.convrot_scale":   map[string]any{"dtype": "F16", "shape": []int{1024}, "data_offsets": []int{2097152, 2099200}},
	})

	rep, err := InspectSafetensors(h3Path)
	if err != nil {
		t.Fatalf("InspectSafetensors: %v", err)
	}
	if rep.Kind != KindH3Ref2VA || !rep.PrunedAdaLN || rep.QuantLayout != "int8_convrot" || rep.TransformerBlocks != 2 {
		t.Fatalf("unexpected H3 report: %+v", rep)
	}
	if rep.TotalWeightBytes != 2099200 || rep.AvgBlockBytes <= 0 {
		t.Fatalf("unexpected weight bytes: %+v", rep)
	}

	// Write a tiny LoRA safetensors header.
	loraPath := filepath.Join(t.TempDir(), "faceswap_ref2va.safetensors")
	writeFakeSafetensors(t, loraPath, map[string]any{
		"blocks.0.attn.lora_a.weight": map[string]any{"dtype": "BF16", "shape": []int{16, 1024}, "data_offsets": []int{0, 32768}},
		"blocks.0.attn.lora_b.weight": map[string]any{"dtype": "BF16", "shape": []int{1024, 16}, "data_offsets": []int{32768, 65536}},
	})
	lrep, err := InspectSafetensors(loraPath)
	if err != nil {
		t.Fatalf("InspectSafetensors lora: %v", err)
	}
	if lrep.Kind != KindH3LoRA || lrep.QuantLayout != "bf16" {
		t.Fatalf("unexpected LoRA report: %+v", lrep)
	}
}

func TestAVTailStateSaveAndCompatibilityFallback(t *testing.T) {
	dir := t.TempDir()
	manifest := filepath.Join(dir, "sh01_tail.json")
	st := AVTailState{
		ShotID: "sh01", AttemptID: "take-01", Engine: "minimax-h3-ref2va",
		Width: 1280, Height: 720, FPS: 24, VAEDigest: "sha256:vae1",
		HasAudioLatent: true,
	}
	if err := SaveTailState(manifest, st, []byte("fake-av-latent-bytes")); err != nil {
		t.Fatalf("SaveTailState: %v", err)
	}

	okRes := ResolveContinuation(manifest, 1280, 720, 24, "sha256:vae1")
	if okRes.Mode != "native_latent_tail" {
		t.Fatalf("expected native_latent_tail, got %+v", okRes)
	}

	// Changing resolution or VAE digest must explicitly fall back to last_frame_handoff.
	mismatch := ResolveContinuation(manifest, 832, 480, 24, "sha256:vae1")
	if mismatch.Mode != "last_frame_handoff" || !strings.Contains(mismatch.Reason, "geometry mismatch") {
		t.Fatalf("expected geometry fallback, got %+v", mismatch)
	}
	vaeMismatch := ResolveContinuation(manifest, 1280, 720, 24, "sha256:vae2")
	if vaeMismatch.Mode != "last_frame_handoff" || !strings.Contains(vaeMismatch.Reason, "VAE digest") {
		t.Fatalf("expected VAE fallback, got %+v", vaeMismatch)
	}
}

func TestComfyWorkerEndToEndMock(t *testing.T) {
	var sawUpload, sawPrompt bool
	var gotSteps, gotLength int
	var gotSampler, gotScheduler, gotCondClass, gotGuideClass, gotUpscaleClass string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/system_stats":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"system":{"os":"posix"}}`))
		case r.URL.Path == "/upload/image":
			sawUpload = true
			_, _ = w.Write([]byte(`{"name":"uploaded_ref.png"}`))
		case r.URL.Path == "/prompt":
			sawPrompt = true
			var body struct {
				Prompt map[string]struct {
					ClassType string         `json:"class_type"`
					Inputs    map[string]any `json:"inputs"`
				} `json:"prompt"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			if sparse := body.Prompt["47"]; sparse.ClassType != "BlockSparseAttention" || sparse.Inputs["verbose"] != false {
				t.Errorf("expected BlockSparseAttention with verbose=false, got %+v", sparse)
			}
			if s, ok := body.Prompt["58"].Inputs["steps"].(float64); ok {
				gotSteps = int(s)
			}
			if sc, ok := body.Prompt["58"].Inputs["scheduler"].(string); ok {
				gotScheduler = sc
			}
			if sm, ok := body.Prompt["57"].Inputs["sampler_name"].(string); ok {
				gotSampler = sm
			}
			gotCondClass = body.Prompt["50"].ClassType
			if l, ok := body.Prompt["50"].Inputs["length"].(float64); ok {
				gotLength = int(l)
			}
			gotGuideClass = body.Prompt["52"].ClassType
			gotUpscaleClass = body.Prompt["81"].ClassType
			_, _ = w.Write([]byte(`{"prompt_id":"pid-42"}`))
		case r.URL.Path == "/history/pid-42":
			_, _ = w.Write([]byte(`{"pid-42":{"outputs":{"70":{"images":[{"filename":"clip.mp4","subfolder":"","type":"output"}]}}}}`))
		case r.URL.Path == "/view":
			_, _ = w.Write([]byte("FAKE-MP4-BYTES"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	refPNG := filepath.Join(t.TempDir(), "ref.png")
	guidePNG := filepath.Join(t.TempDir(), "last_frame.png")
	_ = os.WriteFile(refPNG, []byte("png"), 0o644)
	_ = os.WriteFile(guidePNG, []byte("png"), 0o644)

	worker := NewComfyWorker(srv.URL)
	if !worker.Ping(context.Background()) {
		t.Fatalf("expected worker Ping=true")
	}
	mp4, err := worker.Render(context.Background(), RenderSpec{
		Graph: "ref2va", Prompt: "Picture 1 is Mara", Width: 960, Height: 544, Frames: 107, FPS: 24,
		UseSpeedLoRA:        true,
		LoRAs:               []LoRANodeSpec{{File: "faceswap_ref2va.safetensors", Strength: 0.8}},
		RefImagePaths:       []string{refPNG},
		StartGuideImagePath: guidePNG,
		LatentUpscaleModel:  "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
		RefineWidth:         1600,
		RefineHeight:        896,
		UseSparseAttention:  true,
	})
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	if !sawUpload || !sawPrompt || gotSteps != 8 || gotSampler != "res_multistep" || gotScheduler != "simple" ||
		gotCondClass != "MiniMaxH3ReferenceToVideo" || gotGuideClass != "MiniMaxH3AddGuide" ||
		gotUpscaleClass != "MiniMaxH3LatentUpscaleWithModel" || gotLength%17 != 5 || string(mp4) != "FAKE-MP4-BYTES" {
		t.Fatalf("unexpected render state: upload=%v prompt=%v steps=%d sampler=%q sched=%q cond=%q guide=%q upscale=%q len=%d bytes=%q",
			sawUpload, sawPrompt, gotSteps, gotSampler, gotScheduler, gotCondClass, gotGuideClass, gotUpscaleClass, gotLength, string(mp4))
	}
}

func writeFakeSafetensors(t *testing.T, path string, header map[string]any) {
	t.Helper()
	raw, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint64(len(raw))); err != nil {
		t.Fatalf("write len: %v", err)
	}
	if _, err := f.Write(raw); err != nil {
		t.Fatalf("write header: %v", err)
	}
}

func TestBuildWorkflowGraphHalfClipVideoGuideAndContextWindows(t *testing.T) {
	spec := RenderSpec{
		Graph:                  "ref2va",
		Prompt:                 "Continuous Victorian parlour shot.",
		Width:                  960,
		Height:                 544,
		Frames:                 532, // ~22.2s (>362f triggers MiniMaxH3ContextWindows)
		FPS:                    24,
		Steps:                  8,
		Seed:                   777,
		UseSparseAttention:     true,
		ContextWindowFrames:    362, // 15.08s window
		ContextWindowOverlap:   175, // 7.29s half-window overlap
		ContextSequentialSteps: 4,
	}
	graph := BuildWorkflowGraphWithGuides(spec, []string{"mr_white_card.png"}, "prev_tail_clip_175f.mp4", nil, "")

	// Verify LoadVideo -> GetVideoComponents -> MiniMaxH3AddGuide(frame_idx=0)
	var loadVidID, compID string
	for id, raw := range graph {
		node := raw.(map[string]any)
		switch node["class_type"] {
		case "LoadVideo":
			loadVidID = id
			inputs := node["inputs"].(map[string]any)
			if inputs["file"] != "prev_tail_clip_175f.mp4" {
				t.Fatalf("LoadVideo file = %v, want prev_tail_clip_175f.mp4", inputs["file"])
			}
		case "GetVideoComponents":
			compID = id
		}
	}
	if loadVidID == "" || compID == "" {
		t.Fatalf("expected LoadVideo and GetVideoComponents nodes, got loadVidID=%q compID=%q", loadVidID, compID)
	}
	guide, ok := graph["52"].(map[string]any)
	if !ok || guide["class_type"] != "MiniMaxH3AddGuide" {
		t.Fatalf("expected MiniMaxH3AddGuide at node 52, got %+v", guide)
	}
	gIn := guide["inputs"].(map[string]any)
	if gIn["frame_idx"] != 0 {
		t.Fatalf("expected frame_idx=0, got %v", gIn["frame_idx"])
	}
	imgRef, _ := gIn["image"].([]any)
	audRef, _ := gIn["audio"].([]any)
	if len(imgRef) != 2 || imgRef[0] != compID || imgRef[1] != 0 {
		t.Fatalf("expected MiniMaxH3AddGuide image from GetVideoComponents:0, got %+v", imgRef)
	}
	if len(audRef) != 2 || audRef[0] != compID || audRef[1] != 1 {
		t.Fatalf("expected MiniMaxH3AddGuide audio from GetVideoComponents:1, got %+v", audRef)
	}

	// Verify MiniMaxH3ContextWindows at node 48 with half-window carry_frames
	cw, ok := graph["48"].(map[string]any)
	if !ok || cw["class_type"] != "MiniMaxH3ContextWindows" {
		t.Fatalf("expected MiniMaxH3ContextWindows at node 48, got %+v", cw)
	}
	cwIn := cw["inputs"].(map[string]any)
	if cwIn["context_length"] != 362 || cwIn["context_overlap"] != 175 || cwIn["carry_frames"] != 175 || cwIn["sequential_steps"] != 4 {
		t.Fatalf("unexpected MiniMaxH3ContextWindows inputs: %+v", cwIn)
	}
}

func TestPollHistoryPrefersSaveVideoOverLoadVideoInputPreview(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/history/"):
			w.Header().Set("Content-Type", "application/json")
			// Simulate LoadVideo emitting type="input" alongside SaveVideo ("65") emitting type="output".
			_, _ = w.Write([]byte(`{"pid-1":{"status":{"status_str":"success"},"outputs":{"14":{"images":[{"filename":"prev_tail_clip_175f.mp4","subfolder":"","type":"input"}]},"65":{"images":[{"filename":"bookstudio_h3_final_362f.mp4","subfolder":"video","type":"output"}]}}}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	worker := NewComfyWorker(srv.URL)
	for i := 0; i < 20; i++ {
		fn, sf, mt, _, ready, err := worker.pollHistory(context.Background(), "pid-1")
		if err != nil || !ready {
			t.Fatalf("pollHistory: ready=%v err=%v", ready, err)
		}
		if fn != "bookstudio_h3_final_362f.mp4" || sf != "video" || mt != "output" {
			t.Fatalf("pollHistory picked wrong node output: fn=%q sf=%q mt=%q", fn, sf, mt)
		}
	}
}

func TestBuildFluxKreaAndKontextGraphs(t *testing.T) {
	krea := BuildFluxKreaWorkflowGraph(FluxImageSpec{
		Prompt: "35mm studio portrait of Mr. White",
		Width:  1024,
		Height: 1024,
		Seed:   123,
	})
	if krea["1"].(map[string]any)["inputs"].(map[string]any)["unet_name"] != "flux1-krea-dev_fp8_scaled.safetensors" {
		t.Fatalf("unexpected krea unet: %+v", krea["1"])
	}
	if krea["90"].(map[string]any)["class_type"] != "SaveImage" {
		t.Fatalf("expected SaveImage at node 90, got %+v", krea["90"])
	}

	kontext := BuildFluxKontextWorkflowGraph(FluxImageSpec{
		Prompt: "Full-body standing portrait matching reference",
		Width:  768,
		Height: 1024,
		Seed:   456,
	}, "portrait.png")
	if kontext["1"].(map[string]any)["inputs"].(map[string]any)["unet_name"] != "flux1-dev-kontext_fp8_scaled.safetensors" {
		t.Fatalf("unexpected kontext unet: %+v", kontext["1"])
	}
	if kontext["11"].(map[string]any)["class_type"] != "FluxKontextImageScale" {
		t.Fatalf("expected FluxKontextImageScale at node 11, got %+v", kontext["11"])
	}
	if kontext["13"].(map[string]any)["class_type"] != "ReferenceLatent" {
		t.Fatalf("expected ReferenceLatent at node 13, got %+v", kontext["13"])
	}
	if kontext["90"].(map[string]any)["class_type"] != "SaveImage" {
		t.Fatalf("expected SaveImage at node 90, got %+v", kontext["90"])
	}
}

func TestBuildWorkflowGraphMotionContextAndSparseHold(t *testing.T) {
	spec := RenderSpec{
		Graph:                    "ref2va",
		Prompt:                   "Continuation clip inside parlour",
		Width:                    1344,
		Height:                   768,
		Frames:                   243,
		FPS:                      24,
		Steps:                    20,
		Seed:                     4242,
		UseSparseAttention:       true,
		UseMotionContext:         true,
		UploadedMotionLatent:     "parent_mc_latent.safetensors",
		MotionContextSavePrefix:  "bookstudio_mc/ch1-sc1-sh02",
		MotionContextLength:      22,
		MotionContextAudioLength: 120,
		MotionContextGeiruDrop:   true,
		MotionContextSoundRelease: 12,
		MotionContextLastClip:    false,
	}
	g := BuildWorkflowGraphWithGuides(spec, []string{"char1.png"}, "", nil, "")
	loadNode, ok := g["51"].(map[string]any)
	if !ok || loadNode["class_type"] != "MiniMaxH3MotionContextLoadLatent" {
		t.Fatalf("expected MiniMaxH3MotionContextLoadLatent at node 51, got %+v", g["51"])
	}
	if loadNode["inputs"].(map[string]any)["folder"] != "input" {
		t.Fatalf("expected portable input folder on LoadLatent, got %+v", loadNode["inputs"])
	}
	mcNode, ok := g["52"].(map[string]any)
	if !ok || mcNode["class_type"] != "MiniMaxH3MotionContext" {
		t.Fatalf("expected MiniMaxH3MotionContext at node 52, got %+v", g["52"])
	}
	mcIn := mcNode["inputs"].(map[string]any)
	if mcIn["hold"] != "masked" || mcIn["context_length"] != "22" || mcIn["audio_context_length"] != 120 || mcIn["geiru_drop"] != true || mcIn["sound_release"] != 12 {
		t.Fatalf("unexpected MotionContext inputs: %+v", mcIn)
	}
	shNode, ok := g["47b"].(map[string]any)
	if !ok || shNode["class_type"] != "MiniMaxH3SparseHold" {
		t.Fatalf("expected MiniMaxH3SparseHold at node 47b, got %+v", g["47b"])
	}
	if g["47"].(map[string]any)["inputs"].(map[string]any)["end_percent"] != 1.0 ||
		g["47"].(map[string]any)["inputs"].(map[string]any)["selection.keep_percent"] != 20.0 {
		t.Fatalf("expected BlockSparseAttention keep_percent=20.0 end_percent=1.0, got %+v", g["47"])
	}
	trimNode, ok := g["67"].(map[string]any)
	if !ok || trimNode["class_type"] != "MiniMaxH3MotionContextTrim" {
		t.Fatalf("expected MiniMaxH3MotionContextTrim at node 67, got %+v", g["67"])
	}
	saveNode, ok := g["95"].(map[string]any)
	if !ok || saveNode["class_type"] != "MiniMaxH3MotionContextSaveLatent" {
		t.Fatalf("expected MiniMaxH3MotionContextSaveLatent at node 95, got %+v", g["95"])
	}
}

func TestBuildWorkflowGraphMotionContextWith2PassLatentUpscale(t *testing.T) {
	spec := RenderSpec{
		Graph:                     "ref2va",
		UNETFile:                  "PRISM_DMAD_PDMD_int8.safetensors",
		Prompt:                    "Continuation clip inside parlour",
		Width:                     960,
		Height:                    544,
		Frames:                    345,
		FPS:                       24,
		Steps:                     8,
		Seed:                      7777,
		SamplerName:               "euler",
		SchedulerName:             "beta",
		ShiftVideo:                12.0,
		ShiftAudio:                3.0,
		UseSparseAttention:        true,
		UseMotionContext:          true,
		UploadedMotionLatent:      "parent_mc_latent.safetensors",
		MotionContextSavePrefix:   "bookstudio_mc/ch1-sc1-sh02",
		MotionContextLength:       22,
		MotionContextAudioLength:  120,
		MotionContextGeiruDrop:    true,
		MotionContextSoundRelease: 12,
		LatentUpscaleModel:        "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
		RefineWidth:               1344,
		RefineHeight:              768,
		RefineSteps:               6,
		RefineDenoise:             0.45,
	}
	g := BuildWorkflowGraphWithGuides(spec, []string{"char1.png"}, "", nil, "")
	// Pass-2 upscale must refine to 1344x768 while SaveLatent saves Pass-1 (node "60") for next clip's Pass-1!
	saveNode := g["95"].(map[string]any)
	saveLatentRef := saveNode["inputs"].(map[string]any)["latent"].([]any)
	if saveLatentRef[0] != "60" {
		t.Fatalf("MotionContextSaveLatent must save Pass-1 node 60 (960x544), got %+v", saveLatentRef)
	}
	// Pass-2 guider must also carry MiniMaxH3SparseHold (node 47b) so join stays dense during refine.
	refineGuider := g["85"].(map[string]any)["inputs"].(map[string]any)["model"].([]any)
	if refineGuider[0] != "47b" {
		t.Fatalf("Pass-2 refine guider should inherit MiniMaxH3SparseHold 47b, got %+v", refineGuider)
	}
	// Final video decode separates Pass-2 (node 87) while audio separates Pass-1 (node 60).
	vidSep := g["62"].(map[string]any)["inputs"].(map[string]any)["av_latent"].([]any)
	audSep := g["63"].(map[string]any)["inputs"].(map[string]any)["av_latent"].([]any)
	if vidSep[0] != "87" || audSep[0] != "60" {
		t.Fatalf("expected video from 87 and audio from 60, got vid=%+v aud=%+v", vidSep, audSep)
	}
}
