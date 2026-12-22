package mediacapability

import (
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPresetChoiceCarriesItsSettings holds what a preset's choice carries (moss-ultra-compare/preset-values): MOSS's
// preset control carries, for each preset it offers and none other, the fields the preset fills in a request that sets
// nothing, as a request states them: image to image Turbo its 8 steps at guidance 1 on ER-SDE and bong_tangent, its
// denoise of 0.72, DMD2 and the SFT adapter, its 16:9 size, its sharpening and the backup negative; depth control its
// moss-control adapter and no skipped block; and no preset's settings name a prompt, a seed or a field it leaves unset.
func TestAPresetChoiceCarriesItsSettings(t *testing.T) {
	t.Parallel()
	root := testutil.ExtractTarGzip(t, testcheck.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	controls, refusal := Controls(modelrecipe.ModuleLatentImagePrepare, root)
	if refusal != "" {
		t.Fatal(refusal)
	}
	at := slices.IndexFunc(controls, func(c Control) bool { return c.Name == presetControl })
	if at < 0 {
		t.Fatal("MOSS's page offers no preset")
	}
	preset := controls[at]
	if !slices.Equal(slices.Sorted(maps.Keys(preset.Settings)), slices.Sorted(slices.Values(preset.Choices))) {
		t.Fatalf("the preset control carries settings for %v; want its choices %v", slices.Sorted(maps.Keys(preset.Settings)), preset.Choices)
	}
	settings := func(name string) map[string]json.RawMessage {
		t.Helper()
		var fields map[string]json.RawMessage
		testcheck.NoError(t, json.Unmarshal(preset.Settings[name], &fields))
		return fields
	}
	for name := range preset.Settings {
		for _, unset := range []string{"prompt", "seed", "preset", "image", "prompt_mode", "control", "layout"} {
			if _, named := settings(name)[unset]; named {
				t.Errorf("%s's settings name %s, which it does not fill: %s", name, unset, preset.Settings[name])
			}
		}
	}
	turbo := settings("ultra-image-to-image-turbo")
	var section struct {
		Steps    int     `json:"steps"`
		Guidance float32 `json:"guidance_scale"`
		Schedule struct{ Sampler, Name string }
		Denoise  float64 `json:"denoise"`
		Adapters []struct {
			Name string `json:"name"`
		} `json:"adapters"`
		Width, Height int
		Sharpen       struct{ Radius int }
		Negative      string `json:"negative_prompt"`
	}
	testcheck.NoError(t, json.Unmarshal(preset.Settings["ultra-image-to-image-turbo"], &section))
	canvas := testcheck.Must(func() ([2]int, error) {
		width, height, err := media.Canvas{Aspect: "16:9", Megapixels: 3, Multiple: 32}.Size()
		return [2]int{width, height}, err
	}())(t)
	if section.Steps != 8 || section.Guidance != 1 || section.Schedule.Sampler != "er_sde" || section.Schedule.Name != "bong_tangent" || section.Denoise != 0.72 ||
		len(section.Adapters) != 2 || section.Adapters[0].Name != "8-steps-dmd2-lora" || section.Adapters[1].Name != "moss_image_sft" ||
		[2]int{section.Width, section.Height} != canvas || section.Sharpen.Radius != 1 || section.Negative == "" {
		t.Errorf("image to image Turbo carries %s; want its section's recorded settings", preset.Settings["ultra-image-to-image-turbo"])
	}
	if _, skips := turbo["skip_blocks"]; skips {
		t.Errorf("image to image Turbo names its skipped blocks %s; it skips the profile's", turbo["skip_blocks"])
	}
	depth := settings("ultra-depth-control")
	if string(depth["skip_blocks"]) != "[]" || !json.Valid(depth["adapters"]) || !slices.Contains(slices.Collect(maps.Keys(depth)), "adapters") {
		t.Errorf("depth control carries %s; want moss-control and no skipped block", preset.Settings["ultra-depth-control"])
	}
}

// TestTheOfficialWanPresetCarriesItsSettings holds Wan's preset control (wan-t2v-run/served): Wan's page offers
// comfy-official beside its admitted speed tier, carries Settings for every offered choice with no prompt, seed or
// preset name among them, sets the official workflow's 832x480x33 30-step shift-8 cfg-6 simple schedule, and offers
// simple on its schedule control.
func TestTheOfficialWanPresetCarriesItsSettings(t *testing.T) {
	t.Parallel()
	wanDir := t.TempDir()
	cfg := `{"dim":16,"ffn_dim":32,"freq_dim":16,"in_dim":16,"out_dim":16,"num_heads":2,"num_layers":1,"text_len":512,"eps":1e-6}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(wanDir, "config.json"), []byte(cfg), 0o600))
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(wanDir, "diffusion_pytorch_model.safetensors"),
		map[string][]float32{"patch_embedding.weight": make([]float32, 16*16*1*2*2)},
		map[string][]int{"patch_embedding.weight": {16, 16, 1, 2, 2}},
		nil,
	))
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, wanDir)
	if refusal != "" {
		t.Fatal(refusal)
	}
	presetAt := slices.IndexFunc(controls, func(c Control) bool { return c.Name == presetControl })
	if presetAt < 0 {
		t.Fatal("Wan's page offers no preset control")
	}
	preset := controls[presetAt]
	if !slices.Contains(preset.Choices, "comfy-official") {
		t.Fatalf("Wan's preset choices = %v, want comfy-official among them", preset.Choices)
	}
	if !slices.Equal(slices.Sorted(maps.Keys(preset.Settings)), slices.Sorted(slices.Values(preset.Choices))) {
		t.Fatalf("Wan's preset settings cover %v, want choices %v", slices.Sorted(maps.Keys(preset.Settings)), preset.Choices)
	}
	for name, raw := range preset.Settings {
		var fields map[string]json.RawMessage
		testcheck.NoError(t, json.Unmarshal(raw, &fields))
		for _, unset := range []string{"prompt", "seed", "preset"} {
			if _, named := fields[unset]; named {
				t.Errorf("%s's settings name %s, which it does not fill: %s", name, unset, raw)
			}
		}
	}
	var official struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(preset.Settings["comfy-official"], &official))
	if official.Frames != 33 || official.Width != 832 || official.Height != 480 || official.Steps != 30 ||
		official.Shift != 8 || official.GuideScale != 6 || official.Sampler != "uni_pc" || official.Schedule != "simple" {
		t.Fatalf("comfy-official carries %s, want official workflow settings", preset.Settings["comfy-official"])
	}
	samplerAt := slices.IndexFunc(controls, func(c Control) bool { return c.Name == "sampler" })
	if samplerAt < 0 || !slices.Contains(controls[samplerAt].Choices, "uni_pc") {
		t.Fatalf("Wan's sampler control = %+v, want choice uni_pc", controls)
	}
	scheduleAt := slices.IndexFunc(controls, func(c Control) bool { return c.Name == "schedule" })
	if scheduleAt < 0 || !slices.Contains(controls[scheduleAt].Choices, "simple") {
		t.Fatalf("Wan's schedule control = %+v, want choice simple", controls)
	}
	if slices.ContainsFunc(controls, func(c Control) bool {
		return c.Name == "start_image" || c.Name == "end_image" || c.Name == "source_clip" || c.Name == "control_clip" || c.Name == "camera_move" || c.Name == "camera_speed"
	}) {
		t.Fatalf("plain T2V Wan unexpectedly exposes conditioned slots: %+v", controls)
	}
}

// TestOfficialWanInPControlsExposePictureSlotsAndPreset verifies that an
// official Wan directory holding Wan2.1-Fun-1.3B-InP exposes both stored
// picture slots (start_image, end_image) and the wan-fun-inp preset carrying
// the official workflow settings.
func TestOfficialWanInPControlsExposePictureSlotsAndPreset(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, sub), 0o755))
	}
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(dir, "diffusion_models", "wan2.1_fun_inp_1.3B_bf16.safetensors"),
		map[string][]float32{
			"patch_embedding.weight":           make([]float32, 128*36*1*2*2),
			"head.head.weight":                 make([]float32, 64*128),
			"blocks.0.modulation":              make([]float32, 6*128),
			"blocks.0.ffn.0.weight":            make([]float32, 256*128),
			"blocks.0.self_attn.q.weight":      make([]float32, 128*128),
			"blocks.0.cross_attn.k_img.weight": make([]float32, 128*128),
			"text_embedding.0.weight":          make([]float32, 128*16),
			"time_embedding.0.weight":          make([]float32, 128*16),
		},
		map[string][]int{
			"patch_embedding.weight":           {128, 36, 1, 2, 2},
			"head.head.weight":                 {64, 128},
			"blocks.0.modulation":              {1, 6, 128},
			"blocks.0.ffn.0.weight":            {256, 128},
			"blocks.0.self_attn.q.weight":      {128, 128},
			"blocks.0.cross_attn.k_img.weight": {128, 128},
			"text_embedding.0.weight":          {128, 16},
			"time_embedding.0.weight":          {128, 16},
		},
		nil,
	))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "wan_2.1_vae.safetensors"), []byte("vae"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors"), []byte("clipv"), 0o600))

	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, dir)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	for _, want := range []struct {
		name, label string
	}{{"start_image", "start picture"}, {"end_image", "end picture"}} {
		c, ok := byName[want.name]
		if !ok || c.Type != ControlArtifact || c.Media != "image" || c.Label != want.label || c.Required != (want.name == "start_image") {
			t.Fatalf("slot %s = %+v, want image artifact labelled %q with only the starting picture required", want.name, c, want.label)
		}
	}
	preset, ok := byName[presetControl]
	if !ok || !slices.Contains(preset.Choices, latentvideo.OfficialPresetInP) {
		t.Fatalf("preset control = %+v, want %q among choices", preset, latentvideo.OfficialPresetInP)
	}
	if !slices.Equal(preset.Shows[latentvideo.OfficialPresetInP], []string{"start_image", "end_image"}) {
		t.Fatalf("preset shows[%s] = %v, want [start_image end_image]", latentvideo.OfficialPresetInP, preset.Shows[latentvideo.OfficialPresetInP])
	}
	var inp struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(preset.Settings[latentvideo.OfficialPresetInP], &inp))
	if inp.Frames != 81 || inp.Width != 480 || inp.Height != 768 || inp.Steps != 20 ||
		inp.Shift != 5 || inp.GuideScale != 6 || inp.Sampler != "uni_pc" || inp.Schedule != "simple" {
		t.Fatalf("wan-fun-inp settings = %s, want official InP workflow settings", preset.Settings[latentvideo.OfficialPresetInP])
	}
}

// TestOfficialWanControlControlsAndBesideDepth verifies that an official Wan
// directory holding Wan2.1-Fun-1.3B-Control exposes source_clip, control_clip,
// start_image, and the wan-fun-control preset, and that source_clip binds the
// shared Depth Anything V2 Small checkpoint into Beside while control_clip does not.
func TestOfficialWanControlControlsAndBesideDepth(t *testing.T) {
	t.Parallel()
	modelsRoot := t.TempDir()
	dir := filepath.Join(modelsRoot, "wan-official")
	depthDir := filepath.Join(modelsRoot, "depth-anything-v2-small")
	for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, sub), 0o755))
	}
	testcheck.NoError(t, os.MkdirAll(depthDir, 0o755))
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(dir, "diffusion_models", "wan2.1_fun_control_1.3B_bf16.safetensors"),
		map[string][]float32{
			"patch_embedding.weight":           make([]float32, 128*48*1*2*2),
			"head.head.weight":                 make([]float32, 64*128),
			"blocks.0.modulation":              make([]float32, 6*128),
			"blocks.0.ffn.0.weight":            make([]float32, 256*128),
			"blocks.0.self_attn.q.weight":      make([]float32, 128*128),
			"blocks.0.cross_attn.k_img.weight": make([]float32, 128*128),
			"text_embedding.0.weight":          make([]float32, 128*16),
			"time_embedding.0.weight":          make([]float32, 128*16),
		},
		map[string][]int{
			"patch_embedding.weight":           {128, 48, 1, 2, 2},
			"head.head.weight":                 {64, 128},
			"blocks.0.modulation":              {1, 6, 128},
			"blocks.0.ffn.0.weight":            {256, 128},
			"blocks.0.self_attn.q.weight":      {128, 128},
			"blocks.0.cross_attn.k_img.weight": {128, 128},
			"text_embedding.0.weight":          {128, 16},
			"time_embedding.0.weight":          {128, 16},
		},
		nil,
	))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "wan_2.1_vae.safetensors"), []byte("vae"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors"), []byte("clipv"), 0o600))
	depthFile := filepath.Join(depthDir, "depth_anything_v2_vits.pth")
	testcheck.NoError(t, os.WriteFile(depthFile, []byte("depth-v1"), 0o600))

	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, dir)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	for _, want := range []struct {
		name, media, label string
	}{
		{"source_clip", "video", "source clip"},
		{"control_clip", "video", "control clip"},
		{"start_image", "image", "start picture"},
	} {
		c, ok := byName[want.name]
		if !ok || c.Type != ControlArtifact || c.Media != want.media || c.Label != want.label || c.Required {
			t.Fatalf("slot %s = %+v, want optional %s artifact labelled %q", want.name, c, want.media, want.label)
		}
	}
	if _, hasEnd := byName["end_image"]; hasEnd {
		t.Fatal("control-only official Wan directory unexpectedly exposes end_image")
	}
	preset, ok := byName[presetControl]
	if !ok || !slices.Contains(preset.Choices, latentvideo.OfficialPresetControl) {
		t.Fatalf("preset control = %+v, want %q among choices", preset, latentvideo.OfficialPresetControl)
	}
	if !slices.Equal(preset.Shows[latentvideo.OfficialPresetControl], []string{"source_clip", "control_clip", "start_image"}) {
		t.Fatalf("preset shows[%s] = %v, want [source_clip control_clip start_image]", latentvideo.OfficialPresetControl, preset.Shows[latentvideo.OfficialPresetControl])
	}
	var ctrl struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(preset.Settings[latentvideo.OfficialPresetControl], &ctrl))
	if ctrl.Frames != 77 || ctrl.Width != 960 || ctrl.Height != 544 || ctrl.Steps != 20 ||
		ctrl.Shift != 5 || ctrl.GuideScale != 6 || ctrl.Sampler != "uni_pc" || ctrl.Schedule != "simple" {
		t.Fatalf("wan-fun-control settings = %s, want official Control workflow settings", preset.Settings[latentvideo.OfficialPresetControl])
	}

	clipID := testutil.ArtifactID(t, artifact.KindFile, "control-source-clip")
	naming := capabilityruntime.Contents(nil, wanVideoFiles)
	sourceReq := string(testcheck.Must(json.Marshal(latentvideo.WanRequest{
		Prompt:     "clay sailboat",
		Preset:     latentvideo.OfficialPresetControl,
		SourceClip: clipID,
	}))(t))
	controlReq := string(testcheck.Must(json.Marshal(latentvideo.WanRequest{
		Prompt:      "clay sailboat",
		Preset:      latentvideo.OfficialPresetControl,
		ControlClip: clipID,
	}))(t))
	srcKey1 := nameHeldFixture(t, naming, dir, sourceReq)
	ctrlKey1 := nameHeldFixture(t, naming, dir, controlReq)
	testcheck.NoError(t, os.WriteFile(depthFile, []byte("depth-v2"), 0o600))
	srcKey2 := nameHeldFixture(t, naming, dir, sourceReq)
	ctrlKey2 := nameHeldFixture(t, naming, dir, controlReq)
	if srcKey1 == "" || srcKey1 == srcKey2 {
		t.Fatalf("source_clip Beside key did not track depth checkpoint bytes: %q -> %q", srcKey1, srcKey2)
	}
	if ctrlKey1 == "" || ctrlKey1 != ctrlKey2 {
		t.Fatalf("control_clip Beside key unexpectedly depended on depth checkpoint: %q -> %q", ctrlKey1, ctrlKey2)
	}
}

// TestOfficialWanCameraControlsAndUnlistedMoveRefusal verifies that an official
// Wan directory holding Wan2.1-Fun-1.3B-Camera exposes start_image, camera_move
// (choices read from latentvideo.WanCameraMoves), camera_speed, and the
// wan-fun-camera preset, and that an unlisted move is refused at validation time.
func TestOfficialWanCameraControlsAndUnlistedMoveRefusal(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, sub), 0o755))
	}
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(dir, "diffusion_models", "wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors"),
		map[string][]float32{
			"patch_embedding.weight":           make([]float32, 128*32*1*2*2),
			"head.head.weight":                 make([]float32, 64*128),
			"blocks.0.modulation":              make([]float32, 6*128),
			"blocks.0.ffn.0.weight":            make([]float32, 256*128),
			"blocks.0.self_attn.q.weight":      make([]float32, 128*128),
			"blocks.0.cross_attn.k_img.weight": make([]float32, 128*128),
			"text_embedding.0.weight":          make([]float32, 128*16),
			"time_embedding.0.weight":          make([]float32, 128*16),
			"control_adapter.conv.weight":      make([]float32, 128*128*2*2),
		},
		map[string][]int{
			"patch_embedding.weight":           {128, 32, 1, 2, 2},
			"head.head.weight":                 {64, 128},
			"blocks.0.modulation":              {1, 6, 128},
			"blocks.0.ffn.0.weight":            {256, 128},
			"blocks.0.self_attn.q.weight":      {128, 128},
			"blocks.0.cross_attn.k_img.weight": {128, 128},
			"text_embedding.0.weight":          {128, 16},
			"time_embedding.0.weight":          {128, 16},
			"control_adapter.conv.weight":      {128, 128, 2, 2},
		},
		nil,
	))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "vae", "wan_2.1_vae.safetensors"), []byte("vae"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors"), []byte("clipv"), 0o600))

	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, dir)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	if start, ok := byName["start_image"]; !ok || start.Type != ControlArtifact || start.Media != "image" || start.Label != "start picture" {
		t.Fatalf("start_image control = %+v, want image artifact labelled start picture", start)
	}
	moveCtrl, ok := byName["camera_move"]
	if !ok || !slices.Equal(moveCtrl.Choices, latentvideo.WanCameraMoves()) {
		t.Fatalf("camera_move choices = %v, want %v", moveCtrl.Choices, latentvideo.WanCameraMoves())
	}
	if speedCtrl, ok := byName["camera_speed"]; !ok || speedCtrl.Type != ControlNumber {
		t.Fatalf("camera_speed control = %+v, want number control", speedCtrl)
	}
	preset, ok := byName[presetControl]
	if !ok || !slices.Contains(preset.Choices, latentvideo.OfficialPresetCamera) {
		t.Fatalf("preset control = %+v, want %q among choices", preset, latentvideo.OfficialPresetCamera)
	}
	if !slices.Equal(preset.Shows[latentvideo.OfficialPresetCamera], []string{"start_image", "camera_move", "camera_speed"}) {
		t.Fatalf("preset shows[%s] = %v, want [start_image camera_move camera_speed]", latentvideo.OfficialPresetCamera, preset.Shows[latentvideo.OfficialPresetCamera])
	}
	var cam struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(preset.Settings[latentvideo.OfficialPresetCamera], &cam))
	if cam.Frames != 81 || cam.Width != 832 || cam.Height != 480 || cam.Steps != 20 ||
		cam.Shift != 8 || cam.GuideScale != 6 || cam.Sampler != "uni_pc" || cam.Schedule != "simple" {
		t.Fatalf("wan-fun-camera settings = %s, want official Camera workflow settings", preset.Settings[latentvideo.OfficialPresetCamera])
	}
	if err := latentvideo.ValidateWanRequestForm(latentvideo.WanRequest{
		Prompt:     "alpine barn",
		Preset:     latentvideo.OfficialPresetCamera,
		StartImage: testutil.ArtifactID(t, artifact.KindFile, "cam-start"),
		CameraMove: "Barrel Roll",
	}); err == nil {
		t.Fatal("unlisted camera move was accepted by ValidateWanRequestForm")
	}
}
