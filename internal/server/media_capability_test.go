package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestEveryImageAndVideoCapabilityStatesItsDefaultsShapesAndSlots reads the page's public listing over
// activated recipes, including two profiles sharing an entry module and the nested picture slots.
func TestEveryImageAndVideoCapabilityStatesItsDefaultsShapesAndSlots(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	moss := testutil.ExtractTarGzip(t, testcheck.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	flow, edit, diffusion := t.TempDir(), t.TempDir(), t.TempDir()
	testutil.WriteImageProfileFixture(t, flow)
	testcheck.NoError(t, os.WriteFile(filepath.Join(edit, "ar-forcing_002000.pt"), nil, 0o600))
	testcheck.NoError(t, safetensors.Save(filepath.Join(diffusion, "model.safetensors"),
		map[string][]float32{"patch_embed.weight": make([]float32, 4), "encoders.0.blocks.0.norm1.weight": {1}, "encoders.2.blocks.0.norm1.weight": {1}},
		map[string][]int{"patch_embed.weight": {1, 1, 2, 2}, "encoders.0.blocks.0.norm1.weight": {1}, "encoders.2.blocks.0.norm1.weight": {1}}, nil))
	oscillator := filepath.Dir(writeOscillator(t, roots.Models))
	student, base := t.TempDir(), filepath.Join(roots.Models, "Wan2.1-T2V-1.3B")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(student, "checkpoints"), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(student, "checkpoints", "self_forcing_dmd.pt"), nil, 0o600))
	testcheck.NoError(t, os.MkdirAll(base, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(base, "Wan2.1_VAE.pth"), nil, 0o600))
	writeWanDenoiser(t, base)
	only := func(variant string) string {
		dir := makeOfficialWanStubDir(t)
		folder := filepath.Join(dir, "diffusion_models")
		for _, file := range testcheck.Must(os.ReadDir(folder))(t) {
			if !strings.Contains(file.Name(), "_fun_"+variant+"_") {
				testcheck.NoError(t, os.Remove(filepath.Join(folder, file.Name())))
			}
		}
		return dir
	}
	profile := testutil.ArtifactID(t, artifact.KindProfile, "generation profile")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "profile", Artifacts: []artifact.Descriptor{{ID: profile}}}))(t)
	type page struct {
		entry                                      recipe.ModuleID
		directory                                  string
		width, height, stride, frames, rate, steps int
		slots                                      []string
	}
	pages := map[string]page{
		"flow":       {modelrecipe.ModuleLatentImagePrepare, flow, 2048, 2048, 16, 0, 0, 8, nil},
		"rotary":     {modelrecipe.ModuleLatentImagePrepare, moss, 1024, 1024, 16, 0, 0, 50, []string{"image:image", "control.picture:image", "control.map:image"}},
		"routed":     {modelrecipe.ModuleRoutedImagePrepare, t.TempDir(), 2048, 2048, 32, 0, 0, 50, nil},
		"diffusion":  {modelrecipe.ModuleDiffusionImagePrepare, diffusion, 256, 256, 4, 0, 0, 50, nil},
		"rae":        {modelrecipe.ModuleRAEImagePrepare, t.TempDir(), 256, 256, 0, 0, 0, 50, nil},
		"oscillator": {modelrecipe.ModuleOscillatorImagePrepare, oscillator, 8, 8, 0, 0, 0, 0, nil},
		"clip":       {modelrecipe.ModuleOscillatorVideoPrepare, oscillator, 8, 8, 0, 8, 8, 0, nil},
		"video":      {modelrecipe.ModuleLatentVideoPrepare, makeOfficialWanStubDir(t), 832, 480, 16, 81, 16, 50, []string{"start_image:image", "end_image:image", "source_clip:video", "control_clip:video"}},
		"inp":        {modelrecipe.ModuleLatentVideoPrepare, only("inp"), 480, 768, 16, 81, 16, 20, []string{"start_image:image", "end_image:image"}},
		"control":    {modelrecipe.ModuleLatentVideoPrepare, only("control"), 960, 544, 16, 77, 16, 20, []string{"start_image:image", "source_clip:video", "control_clip:video"}},
		"camera":     {modelrecipe.ModuleLatentVideoPrepare, only("camera"), 832, 480, 16, 81, 16, 20, []string{"start_image:image"}},
		"base":       {modelrecipe.ModuleLatentVideoPrepare, base, 832, 480, 16, 81, 16, 50, nil},
		"student":    {modelrecipe.ModuleLatentVideoPrepare, student, 832, 480, 16, 81, 16, 4, nil},
		"edit":       {modelrecipe.ModuleReferenceVideoPrepare, edit, 832, 480, 0, 0, 16, 0, []string{"source_artifact:video"}},
	}
	names := map[artifact.ID]string{}
	for name, p := range pages {
		if p.directory != oscillator && p.directory != base {
			dir := filepath.Join(roots.Models, name)
			testcheck.NoError(t, os.Rename(p.directory, dir))
			p.directory = dir
		}
		path := filepath.Join(p.directory, name+".weights")
		testcheck.NoError(t, os.WriteFile(path, []byte(name), 0o600))
		id := activateModelAt(t, store, path, func(model artifact.ID) (recipe.Definition, error) {
			switch p.entry {
			case modelrecipe.ModuleReferenceVideoPrepare:
				return modelrecipe.ReferenceVideoEditDefinition(model, profile)
			case modelrecipe.ModuleLatentVideoPrepare, modelrecipe.ModuleLatentImagePrepare, modelrecipe.ModuleRoutedImagePrepare:
				return modelrecipe.GenerationDefinition(p.entry, model, profile)
			}
			return modelrecipe.GenerationDefinition(p.entry, model, artifact.ID{})
		})
		names[id] = name
	}
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 256)
	handler := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	response := serveTestRequest(handler, http.MethodGet, "/generation/capabilities", "")
	if response.Code != http.StatusOK {
		t.Fatalf("%d %s", response.Code, response.Body)
	}
	type field struct {
		Name, Type, Media, Label string
		Required                 bool
		Default                  json.RawMessage
		Bounds                   *workflowControlBounds
		Shape                    *struct {
			Width, Height, Rate, Step int
			MinFrames                 int `json:"min_frames"`
			MaxFrames                 int `json:"max_frames"`
		}
		Fields []field
		Item   *field
	}
	var listed []struct {
		Model    artifact.ID
		Refusal  string
		Controls []field
	}
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &listed))
	for _, c := range listed {
		name := names[c.Model]
		p, ok := pages[name]
		if !ok || c.Refusal != "" {
			t.Fatalf("%s: %s %s", name, c.Model, c.Refusal)
		}
		delete(pages, name)
		fields := map[string]field{}
		var slots []string
		var walk func(string, []field)
		walk = func(prefix string, controls []field) {
			for _, f := range controls {
				key := prefix + f.Name
				fields[key] = f
				if !f.Required && f.Default == nil && f.Bounds == nil {
					t.Errorf("%s: no default for %s", name, key)
				}
				if f.Type == "artifact" {
					if f.Label == "" {
						t.Errorf("%s: unlabelled slot %s", name, key)
					}
					slots = append(slots, key+":"+f.Media)
				}
				walk(key+".", f.Fields)
				if f.Item != nil {
					walk(key+".", f.Item.Fields)
				}
			}
		}
		walk("", c.Controls)
		if !slices.Equal(slots, p.slots) {
			t.Errorf("%s: slots %v, want %v", name, slots, p.slots)
		}
		bound := func(key string, value, step, rate int) {
			b := fields[key].Bounds
			if b == nil || b.Default != value || step > 0 && b.Step != step || b.Rate != rate {
				t.Errorf("%s: %s bounds %+v, want default %d step %d rate %d", name, key, b, value, step, rate)
			}
		}
		if p.stride > 0 {
			bound("width", p.width, p.stride, 0)
			bound("height", p.height, p.stride, 0)
		} else {
			shape := fields["class"].Shape
			if name == "edit" {
				shape = fields["source_artifact"].Shape
				if !fields["source_artifact"].Required || !fields["prompt"].Required || shape == nil || shape.MinFrames != 21 || shape.MaxFrames != 93 || shape.Step != 12 || shape.Rate != p.rate {
					t.Errorf("edit needs a prompt and a clip of 21..93 frames by 12 at 16 fps, got %+v", shape)
				}
			}
			if shape == nil || shape.Width != p.width || shape.Height != p.height {
				t.Errorf("%s: shape %+v, want %dx%d", name, shape, p.width, p.height)
			}
		}
		if p.steps > 0 {
			bound("steps", p.steps, 0, 0)
		}
		if p.frames > 0 {
			bound("frames", p.frames, 0, p.rate)
		}
		switch name {
		case "inp", "camera":
			if !fields["start_image"].Required || fields["end_image"].Required || string(fields["sampler"].Default) != `"uni_pc"` {
				t.Error("picture-to-video needs a start image, optional end image and official sampler")
			}
		case "student":
			bound("frames", 81, 12, 16)
			for _, key := range []string{"guide_scale", "sampler", "schedule", "shift"} {
				if fields[key].Name != "" {
					t.Errorf("student offers %s", key)
				}
			}
		case "video":
			if string(fields["sampler"].Default) != `"flow UniPC"` || len(fields["negative_prompt"].Default) < 3 || string(fields["camera_move"].Default) != `"Static"` {
				t.Error("video lacks sampling, negative prompt or camera defaults")
			}
			if !fields["prompt"].Required || fields["start_image"].Required {
				t.Error("the combined video recipe needs a prompt and allows text alone")
			}
			bound("frames", 81, 4, 16)
			bound("seed", 31, 0, 0)
			bound("guide_scale", 6, 0, 0)
			bound("shift", 5, 0, 0)
		case "routed":
			bound("cfg_scale", 4, 0, 0)
			bound("timestep_shift", 3, 0, 0)
		case "diffusion":
			bound("batch", 1, 0, 0)
		}
	}
	if len(pages) != 0 {
		t.Fatalf("missing recipes %v", pages)
	}
}
