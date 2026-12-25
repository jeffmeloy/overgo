package mediacapability

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestControlsDeclareTheWanPromptForm pins the page forms of the video
// requests: Wan's prompts, seed and generation parameters are typed
// controls with its optional tensors and noise plan omitted rather than
// refused, and LiveEdit declares its prompt, seed and source clip artifact
// with its compiled condition and decoded source omitted. Each offers the
// formats its clip is written in as an optional choice.
func TestControlsDeclareTheWanPromptForm(t *testing.T) {
	// Serial because the request's default comes from the process data root.
	roots, _ := overgodbtest.DataRoot(t)
	base, notes := filepath.Dir(roots.Store), filepath.Join(t.TempDir(), "reads")
	t.Setenv(dataroot.Env, base)
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, "")
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, control := range controls {
		byName[control.Name] = control
	}
	for _, slot := range []struct{ name, media, label string }{
		{"start_image", "image", "start picture"}, {"end_image", "image", "end picture"},
		{"source_clip", "video", "source clip"}, {"control_clip", "video", "control clip"},
	} {
		if c := byName[slot.name]; c.Type != ControlArtifact || c.Media != slot.media || c.Label != slot.label {
			t.Errorf("slot %s = %+v, want %s labelled %q", slot.name, c, slot.media, slot.label)
		}
	}
	if reads := testcheck.Must(dataroot.ReadNotes(notes, base))(t); slices.Contains(reads, filepath.Base(latentvideo.UpscaleReadingPath(roots))) {
		t.Fatalf("listing Wan controls read the upscale result: %v", reads)
	}
	testcheck.Must(latentvideo.WriteUpscaleReading(roots, latentvideo.UpscaleReading{
		Levels: []latentvideo.LevelReading{{Level: "high", Factor: 2, VMAF: 95}},
	}))(t)
	if got := byName["upscale_level"].Defaulted(); got != "high" {
		t.Errorf("requested upscale default = %q, want high", got)
	}
	for name, kind := range map[string]media.ControlType{
		"prompt": ControlText, "negative_prompt": ControlText, "seed": ControlInteger,
		"frames": ControlInteger, "width": ControlInteger, "height": ControlInteger, "steps": ControlInteger,
		"shift": ControlNumber, "guide_scale": ControlNumber, "camera_speed": ControlNumber,
	} {
		if byName[name].Type != kind {
			t.Errorf("control %s = %+v want type %s", name, byName[name], kind)
		}
	}
	for _, name := range []string{"cond_context", "uncond_context", "initial_sample", "noise"} {
		if _, listed := byName[name]; listed {
			t.Errorf("optional tensor field %s is listed as a control", name)
		}
	}
	edit, refusal := Controls(modelrecipe.ModuleReferenceVideoPrepare, "")
	if refusal != "" {
		t.Fatalf("LiveEdit refusal = %q", refusal)
	}
	names := make([]string, 0, len(edit))
	editByName := map[string]Control{}
	for _, control := range edit {
		names = append(names, control.Name+":"+string(control.Type))
		editByName[control.Name] = control
	}
	// The page lists the common controls in their order, the source clip before the seed, and the clip's finish after
	// them: an upscale and its level, a denoise and a deblur (latentvideo.ClipFinish), which name no common control.
	if joined := strings.Join(names, ","); joined != "prompt:text,source_artifact:artifact,seed:integer,format:text,"+
		"upscale:integer,upscale_level:text,denoise:integer,deblur:integer" {
		t.Fatalf("LiveEdit controls = %s", joined)
	}
	for request, format := range map[string]Control{"Wan": byName["format"], "LiveEdit": editByName["format"]} {
		if format.Required || strings.Join(format.Choices, ",") != "gif,mp4" {
			t.Errorf("%s format control = %+v, want an optional choice of gif and mp4", request, format)
		}
	}
}
