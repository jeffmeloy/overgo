package mediacapability

import (
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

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
	root := testutil.ExtractTarGzip(t, testutil.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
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
}
