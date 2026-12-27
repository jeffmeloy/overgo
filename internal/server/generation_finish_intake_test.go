package server

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/oscillatorimage"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestAClipAskingNoUpscaleIsTakenIn holds the intake to the requests a clip's finish was added beside
// (rtx-vsr/clips): a clip request that asks for no upscale, as every page request did before, is taken in as it was,
// given its format's default and no upscale level, and its own validation passes; one that asks for an upscale is
// given the level a request naming none runs at, the one the data root's upscale reading scores highest. The
// oscillator's video, which builds without a device, carries the same finish as every clip request.
func TestAClipAskingNoUpscaleIsTakenIn(t *testing.T) {
	// Serial: the level is read from the data root the process names, which keeps a reading of its own.
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	testcheck.Must(latentvideo.WriteUpscaleReading(roots, latentvideo.UpscaleReading{Levels: []latentvideo.LevelReading{
		{Level: "high", Factor: 2, VMAF: 99}, {Level: "clean-high", Factor: 2, VMAF: 99.5},
	}}))(t)
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	list := func() ([]workflowControl, string) {
		controls, refusal := catalog.Controls(modelrecipe.ModuleOscillatorVideoPrepare, "")
		if refusal != "" {
			t.Fatal(refusal)
		}
		var shown struct{ Unavailable string }
		for _, c := range controls {
			if c.Name == "upscale" {
				testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(c))(t), &shown))
			}
		}
		return controls, shown.Unavailable
	}
	controls, missing := list()
	t.Setenv("NV_VIDEO_EFFECTS_PATH", t.TempDir())
	if _, incomplete := list(); missing == "" || incomplete == "" || incomplete == missing {
		t.Fatalf("a missing runtime (%q) and incomplete installation (%q) need distinct remedies", missing, incomplete)
	}
	for _, c := range controls {
		switch c.Name {
		case "upscale":
			if !slices.Equal(c.Choices, []string{"2", "3", "4"}) {
				t.Errorf("unexpected scale choices: %v", c.Choices)
			}
		case "denoise", "deblur":
			if !slices.Equal(c.Choices, []string{"1", "2", "3", "4"}) {
				t.Errorf("unexpected repair strengths for %s: %v", c.Name, c.Choices)
			}
		}
	}
	for asked, wantLevel := range map[string]string{
		`{"class":1,"frames":4,"scale":1}`:                                    "",
		`{"class":1,"frames":4,"scale":1,"upscale":0}`:                        "",
		`{"class":1,"frames":4,"scale":1,"denoise":2,"deblur":1}`:             "",
		`{"class":1,"frames":4,"scale":1,"upscale":2}`:                        "clean-high",
		`{"class":1,"frames":4,"scale":1,"upscale":4}`:                        "clean-high",
		`{"class":1,"frames":4,"scale":1,"upscale":2,"upscale_level":"high"}`: "high",
	} {
		filled := testcheck.Must(withDefaults(controls, json.RawMessage(asked)))(t)
		var request oscillatorimage.VideoRequest
		testcheck.NoError(t, json.Unmarshal(filled, &request))
		if err := oscillatorimage.ValidateVideoRequest(request); err != nil {
			t.Errorf("the intake took %s in as %s, which is refused: %v", asked, filled, err)
		}
		if string(request.UpscaleLevel) != wantLevel || request.Format != "mp4" {
			t.Errorf("the intake took %s in as %s; want the level %q and an MP4", asked, filled, wantLevel)
		}
	}
}
