package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/vitencoder"
)

// wanNodeSurface records either overgo's live counterpart for a ComfyUI node type
// in the four official Wan 2.1 1.3B workflows or the explicit reason overgo does
// not mirror that node directly.
type wanNodeSurface struct {
	controls     []string
	presets      []string
	requestField []string
	resultField  []string
	guidance     []string
	page         []string
	importFile   string
	liveCheck    func(t *testing.T, controls map[string]mediacapability.Control)
	exclusion    string
	mustBypass   bool
}

var officialWanWorkflowFiles = []string{
	"text_to_video_wan.json",
	"wan2.1_fun_inp.json",
	"wan2.1_fun_control.json",
	"video_wan2.1_fun_camera_v1.1_1.3B.json",
}

// wanWorkflowNodes accounts for every node type across the four official ComfyUI
// Wan 2.1 1.3B workflows (T2V, Fun InP, Fun Control, Fun Camera).
var wanWorkflowNodes = map[string]wanNodeSurface{
	"UNETLoader": {
		presets:    []string{"comfy-official", latentvideo.OfficialPresetInP, latentvideo.OfficialPresetControl, latentvideo.OfficialPresetCamera},
		importFile: "diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.LoadWanRuntime).IsNil() || reflect.ValueOf(latentvideo.LoadDenoiserConfig).IsNil() {
				t.Error("latentvideo denoiser loader symbols are missing")
			}
		},
	},
	"CLIPLoader": {
		importFile: "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			spec := reflect.TypeFor[latentvideo.TextConditioningSpec]()
			if _, ok := spec.FieldByName("EncoderCheckpoint"); !ok {
				t.Error("latentvideo.TextConditioningSpec missing EncoderCheckpoint")
			}
		},
	},
	"CLIPTextEncode": {
		controls:     []string{"prompt", "negative_prompt"},
		requestField: []string{"Prompt", "NegativePrompt"},
		page:         []string{"Prompt used"},
	},
	"VAELoader": {
		importFile: "vae/wan_2.1_vae.safetensors",
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.CompileVAEDecoderPlan).IsNil() || reflect.ValueOf(latentvideo.CompileVAEEncoderPlan).IsNil() {
				t.Error("latentvideo VAE loader/planner symbols are missing")
			}
		},
	},
	"VAEDecode": {
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.NewVAEDecoderCUDASession).IsNil() {
				t.Error("latentvideo.NewVAEDecoderCUDASession is missing")
			}
		},
	},
	"CLIPVisionLoader": {
		importFile: "clip_vision/clip_vision_h.safetensors",
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(vitencoder.LoadCLIPVision).IsNil() {
				t.Error("vitencoder.LoadCLIPVision is missing")
			}
		},
	},
	"CLIPVisionEncode": {
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.LoadWanImageProjector).IsNil() {
				t.Error("latentvideo.LoadWanImageProjector is missing")
			}
			if _, ok := reflect.TypeFor[*vitencoder.Card]().MethodByName("PenultimateTokens"); !ok {
				t.Error("vitencoder.Card missing PenultimateTokens")
			}
		},
	},
	"EmptyHunyuanLatentVideo": {
		controls:     []string{"width", "height", "frames"},
		presets:      []string{"comfy-official"},
		requestField: []string{"Width", "Height", "Frames"},
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if _, ok := reflect.TypeFor[latentvideo.DenoiserConfig]().MethodByName("CompileLatentGeometry"); !ok {
				t.Error("latentvideo.DenoiserConfig missing CompileLatentGeometry")
			}
		},
	},
	"WanFunInpaintToVideo": {
		controls:     []string{"start_image", "end_image"},
		presets:      []string{latentvideo.OfficialPresetInP},
		requestField: []string{"StartImage", "EndImage"},
		page:         []string{"Make a clip from this", "Use as end picture"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.BuildWanConditioning).IsNil() {
				t.Error("latentvideo.BuildWanConditioning is missing")
			}
			shows := controls["preset"].Shows[latentvideo.OfficialPresetInP]
			if !slices.Contains(shows, "start_image") || !slices.Contains(shows, "end_image") {
				t.Errorf("preset %s shows = %v, want start_image and end_image", latentvideo.OfficialPresetInP, shows)
			}
		},
	},
	"WanFunControlToVideo": {
		controls:     []string{"source_clip", "control_clip", "start_image"},
		presets:      []string{latentvideo.OfficialPresetControl},
		requestField: []string{"SourceClip", "ControlClip", "StartImage"},
		resultField:  []string{"SourceClip", "DepthReading"},
		page:         []string{"Redraw this clip"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			shows := controls["preset"].Shows[latentvideo.OfficialPresetControl]
			for _, want := range []string{"source_clip", "control_clip", "start_image"} {
				if !slices.Contains(shows, want) {
					t.Errorf("preset %s shows = %v, missing %q", latentvideo.OfficialPresetControl, shows, want)
				}
			}
		},
	},
	"WanCameraImageToVideo": {
		controls:     []string{"start_image"},
		presets:      []string{latentvideo.OfficialPresetCamera},
		requestField: []string{"StartImage"},
		page:         []string{"Move camera from this"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			shows := controls["preset"].Shows[latentvideo.OfficialPresetCamera]
			if !slices.Contains(shows, "start_image") {
				t.Errorf("preset %s shows = %v, missing start_image", latentvideo.OfficialPresetCamera, shows)
			}
		},
	},
	"WanCameraEmbedding": {
		controls:     []string{"camera_move", "camera_speed"},
		presets:      []string{latentvideo.OfficialPresetCamera},
		requestField: []string{"CameraMove", "CameraSpeed"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			if reflect.ValueOf(latentvideo.WanCameraEmbedding).IsNil() || reflect.ValueOf(latentvideo.LoadWanCamAdapter).IsNil() {
				t.Error("latentvideo camera embedding/adapter symbols are missing")
			}
			moves := latentvideo.WanCameraMoves()
			if len(moves) == 0 || !slices.Equal(controls["camera_move"].Choices, moves) {
				t.Errorf("camera_move choices = %v, want %v", controls["camera_move"].Choices, moves)
			}
		},
	},
	"LoadImage": {
		controls:     []string{"start_image", "end_image"},
		requestField: []string{"StartImage", "EndImage"},
		page:         []string{"Use paused frame as start picture", "Use paused frame as end picture"},
	},
	"LoadVideo": {
		controls:     []string{"source_clip", "control_clip"},
		requestField: []string{"SourceClip", "ControlClip"},
		page:         []string{"Redraw this clip"},
	},
	"GetVideoComponents": {
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(media.DecodeEncodedVideoCovering).IsNil() {
				t.Error("media.DecodeEncodedVideoCovering is missing")
			}
		},
	},
	"ModelSamplingSD3": {
		controls:     []string{"shift"},
		requestField: []string{"Shift"},
	},
	"SkipLayerGuidanceDiT": {
		presets:  []string{latentvideo.OfficialPresetInP, latentvideo.OfficialPresetControl},
		guidance: []string{"SkipLayer"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			for _, p := range []string{latentvideo.OfficialPresetInP, latentvideo.OfficialPresetControl} {
				if !strings.Contains(string(controls["preset"].Settings[p]), "skip_layer") {
					t.Errorf("preset %s settings missing skip_layer", p)
				}
			}
		},
	},
	"CFGZeroStar": {
		presets:  []string{latentvideo.OfficialPresetInP, latentvideo.OfficialPresetControl},
		guidance: []string{"ProjectedDenoised"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			for _, p := range []string{latentvideo.OfficialPresetInP, latentvideo.OfficialPresetControl} {
				if !strings.Contains(string(controls["preset"].Settings[p]), "projected_denoised") {
					t.Errorf("preset %s settings missing projected_denoised", p)
				}
			}
		},
	},
	"KSampler": {
		controls:     []string{"steps", "seed", "guide_scale", "sampler", "schedule"},
		requestField: []string{"Steps", "Seed", "GuideScale", "Sampler", "Schedule"},
		liveCheck: func(t *testing.T, controls map[string]mediacapability.Control) {
			if !slices.Contains(controls["sampler"].Choices, latentvideo.WanSamplerComfyUniPC) {
				t.Errorf("sampler choices = %v, missing %q", controls["sampler"].Choices, latentvideo.WanSamplerComfyUniPC)
			}
			if !slices.Contains(controls["schedule"].Choices, sampling.ScheduleSimple) {
				t.Errorf("schedule choices = %v, missing %q", controls["schedule"].Choices, sampling.ScheduleSimple)
			}
		},
	},
	"CreateVideo": {
		controls:    []string{"format"},
		resultField: []string{"Data", "MediaType", "Frames", "FPS"},
	},
	"SaveVideo": {
		page:        []string{"workbench-output", "held-clips"},
		resultField: []string{"Data", "MediaType"},
	},
	"Canny": {
		exclusion:    "replaced in served Control requests by Depth Anything V2 Small depth estimation on source_clip while control_clip still accepts pre-computed Canny or depth clips directly",
		controls:     []string{"source_clip", "control_clip"},
		requestField: []string{"SourceClip", "ControlClip"},
		resultField:  []string{"DepthReading"},
		liveCheck: func(t *testing.T, _ map[string]mediacapability.Control) {
			if reflect.ValueOf(vitencoder.LoadDepthAnything).IsNil() {
				t.Error("vitencoder.LoadDepthAnything (depth replacement for Canny) is missing")
			}
		},
	},
	"UNetTemporalAttentionMultiply": {
		exclusion: "verified bit-exact no-op on Wan DiT checkpoints because ComfyUI's temporal attention patch targets UNet temporal modules absent from Wan DiT blocks",
	},
	"PreviewImage": {
		exclusion: "UI preview-only node; overgo displays held pictures, clips, and side-by-side A/B comparisons directly in the generation workbench",
		page:      []string{"workbench-output", "ab-compare", "held-clips"},
	},
	"MarkdownNote": {
		exclusion: "static model-download documentation note; overgo declares and verifies official Wan weights via internal/modelrecipe/wan_official_import.json",
	},
	"SaveAnimatedWEBP": {
		exclusion:  "bypassed (mode=4) alternate clip writer in ComfyUI's official Camera workflow; overgo writes MP4 via CreateVideo/SaveVideo and exposes format selection",
		mustBypass: true,
		controls:   []string{"format"},
	},
}

func makeOfficialWanStubDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, sub), 0o755))
	}
	saveStubDiT := func(name string, inCh int, imgBranch, camAdapter bool) {
		tensors := map[string][]float32{
			"patch_embedding.weight":      make([]float32, 128*inCh*1*2*2),
			"head.head.weight":            make([]float32, 64*128),
			"blocks.0.modulation":         make([]float32, 6*128),
			"blocks.0.ffn.0.weight":       make([]float32, 256*128),
			"blocks.0.self_attn.q.weight": make([]float32, 128*128),
			"text_embedding.0.weight":     make([]float32, 128*16),
			"time_embedding.0.weight":     make([]float32, 128*16),
		}
		shapes := map[string][]int{
			"patch_embedding.weight":      {128, inCh, 1, 2, 2},
			"head.head.weight":            {64, 128},
			"blocks.0.modulation":         {1, 6, 128},
			"blocks.0.ffn.0.weight":       {256, 128},
			"blocks.0.self_attn.q.weight": {128, 128},
			"text_embedding.0.weight":     {128, 16},
			"time_embedding.0.weight":     {128, 16},
		}
		if imgBranch {
			tensors["blocks.0.cross_attn.k_img.weight"] = make([]float32, 128*128)
			shapes["blocks.0.cross_attn.k_img.weight"] = []int{128, 128}
		}
		if camAdapter {
			tensors["control_adapter.conv.weight"] = make([]float32, 128*128*2*2)
			shapes["control_adapter.conv.weight"] = []int{128, 128, 2, 2}
		}
		testcheck.NoError(t, safetensors.Save(filepath.Join(dir, "diffusion_models", name), tensors, shapes, nil))
	}
	saveStubDiT("wan2.1_t2v_1.3B_fp16.safetensors", 16, false, false)
	saveStubDiT("wan2.1_fun_inp_1.3B_bf16.safetensors", 36, true, false)
	saveStubDiT("wan2.1_fun_control_1.3B_bf16.safetensors", 48, true, false)
	saveStubDiT("wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", 32, true, true)
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "wan_2.1_vae.safetensors"), []byte("vae"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors"), []byte("clipv"), 0o600))
	return dir
}

// TestEveryWanWorkflowNodeHasACounterpart holds wan-workflows-surface: every
// node across the four official ComfyUI Wan 2.1 1.3B workflow JSONs
// (fixtures/comfy/wan-official) maps to a live overgo counterpart (controls,
// presets, request/result/guidance fields, Go entry points, and video-page UI
// hooks) or an explicit exclusion reason (Canny replaced by depth, UNet
// temporal attention no-op on DiT, PreviewImage, MarkdownNote, and bypassed
// SaveAnimatedWEBP).
func TestEveryWanWorkflowNodeHasACounterpart(t *testing.T) {
	t.Parallel()
	repository := testutil.RepoRoot(t)
	wanDir := makeOfficialWanStubDir(t)

	rawControls, refusal := mediacapability.Controls(modelrecipe.ModuleLatentVideoPrepare, wanDir)
	if refusal != "" {
		t.Fatalf("mediacapability.Controls refused official Wan stub: %s", refusal)
	}
	controls := make(map[string]mediacapability.Control, len(rawControls))
	for _, c := range rawControls {
		controls[c.Name] = c
	}
	presetCtrl, ok := controls["preset"]
	if !ok {
		t.Fatal("official Wan controls missing preset")
	}

	var scripts strings.Builder
	for _, script := range []string{"workflow.js", "forms.js", filepath.Join("mod", "generation.js")} {
		scripts.Write(testcheck.Must(os.ReadFile(filepath.Join(repository, "internal", "server", "webui", script)))(t))
	}
	importRaw := string(testcheck.Must(os.ReadFile(filepath.Join(repository, "internal", "modelrecipe", "wan_official_import.json")))(t))

	reqType := reflect.TypeFor[latentvideo.WanRequest]()
	resType := reflect.TypeFor[latentvideo.EncodedVideo]()
	guidType := reflect.TypeFor[sampling.Guidance]()

	// 1. Verify every declared counterpart / exclusion in wanWorkflowNodes against live code.
	for nodeType, surface := range wanWorkflowNodes {
		hasCounterpart := len(surface.controls) > 0 || len(surface.presets) > 0 ||
			len(surface.requestField) > 0 || len(surface.resultField) > 0 ||
			len(surface.guidance) > 0 || len(surface.page) > 0 ||
			surface.importFile != "" || surface.liveCheck != nil
		if !hasCounterpart && strings.TrimSpace(surface.exclusion) == "" {
			t.Errorf("node %q declares neither a live counterpart nor an exclusion reason", nodeType)
		}
		for _, ctrl := range surface.controls {
			if _, exists := controls[ctrl]; !exists {
				t.Errorf("node %q counterpart control %q not exposed by mediacapability.Controls", nodeType, ctrl)
			}
		}
		for _, preset := range surface.presets {
			if !slices.Contains(presetCtrl.Choices, preset) {
				t.Errorf("node %q counterpart preset %q not in official Wan presets %v", nodeType, preset, presetCtrl.Choices)
			}
		}
		for _, field := range surface.requestField {
			if _, exists := reqType.FieldByName(field); !exists {
				t.Errorf("node %q counterpart field %q missing from latentvideo.WanRequest", nodeType, field)
			}
		}
		for _, field := range surface.resultField {
			if _, exists := resType.FieldByName(field); !exists {
				t.Errorf("node %q counterpart field %q missing from latentvideo.EncodedVideo", nodeType, field)
			}
		}
		for _, field := range surface.guidance {
			if _, exists := guidType.FieldByName(field); !exists {
				t.Errorf("node %q counterpart field %q missing from sampling.Guidance", nodeType, field)
			}
		}
		for _, ui := range surface.page {
			if !strings.Contains(scripts.String(), ui) {
				t.Errorf("node %q counterpart UI element %q missing from generation page scripts", nodeType, ui)
			}
		}
		if surface.importFile != "" && !strings.Contains(importRaw, surface.importFile) {
			t.Errorf("node %q counterpart weight %q missing from wan_official_import.json", nodeType, surface.importFile)
		}
		if surface.liveCheck != nil {
			surface.liveCheck(t, controls)
		}
	}

	// 2. Parse all four official Wan workflow JSONs and check every node is accounted for.
	type graphWorkflow struct {
		Nodes []struct {
			ID    int    `json:"id"`
			Type  string `json:"type"`
			Mode  int    `json:"mode"`
			Title string `json:"title"`
		} `json:"nodes"`
	}
	seen := map[string]int{}
	fixtureDir := filepath.Join(repository, "fixtures", "comfy", "wan-official")
	for _, file := range officialWanWorkflowFiles {
		raw := testcheck.Must(os.ReadFile(filepath.Join(fixtureDir, file)))(t)
		var wf graphWorkflow
		testcheck.NoError(t, json.Unmarshal(raw, &wf))
		if len(wf.Nodes) == 0 {
			t.Fatalf("%s has no nodes", file)
		}
		for _, node := range wf.Nodes {
			surface, ok := wanWorkflowNodes[node.Type]
			if !ok {
				t.Errorf("%s node %d (%s %q) has neither a counterpart nor an exclusion in wanWorkflowNodes", file, node.ID, node.Type, node.Title)
				continue
			}
			if surface.mustBypass && node.Mode != 4 {
				t.Errorf("%s node %d (%s) has mode=%d; exclusion requires bypassed mode=4", file, node.ID, node.Type, node.Mode)
			}
			seen[node.Type]++
		}
	}

	// 3. Refuse stale entries in wanWorkflowNodes that no official workflow contains.
	for nodeType := range wanWorkflowNodes {
		if seen[nodeType] == 0 {
			t.Errorf("wanWorkflowNodes entry %q does not appear in any of the four official Wan workflows", nodeType)
		}
	}
	t.Logf("accounted for %d distinct node types across %d official Wan workflows: %v", len(seen), len(officialWanWorkflowFiles), seen)
}
