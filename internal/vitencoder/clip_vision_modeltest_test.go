//go:build modeltest

package vitencoder

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type wanClipRecording struct {
	Files []struct {
		Node string `json:"node"`
		Name string `json:"name"`
	} `json:"files"`
}

// TestTheClipVisionReadingMatchesComfyUIs loads clip_vision_h.safetensors
// through vitencoder's clip_vision_h declaration and CUDA card, encodes the
// start pictures of all three conditioned Wan workflows (crop=none), and holds
// penultimate_hidden_states ([257, 1280]) to ComfyUI's recorded CLIPVisionEncode
// tensors. A read that opens the card for itself gives the same rows and leaves
// none of the card's memory held.
func TestTheClipVisionReadingMatchesComfyUIs(t *testing.T) {
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	clipPath := filepath.Join(roots.Models, declared.Name, "clip_vision", "clip_vision_h.safetensors")
	refRoot := roots.References("comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")

	enc := testcheck.Must(LoadCLIPVision(clipPath))(t)
	card := testcheck.Must(enc.OpenCard(ctx, 0))(t)
	t.Cleanup(func() { testcheck.NoError(t, card.Close()) })

	input, grid, hidden := card.Shape()
	if input != 224 || grid != 16 || hidden != 1280 {
		t.Fatalf("clip_vision_h shape = (%d, %d, %d); want (224, 16, 1280)", input, grid, hidden)
	}

	cases := []struct {
		section   string
		imageFile string
		minDB     float64
	}{
		// clip_vision_h late-layer patch tokens on portrait/smooth regions vary
		// by ~18 dB even between ComfyUI's own CPU F32 and CUDA runs, while CLS
		// holds >= 44 dB and different images separate at ~-1.5 dB.
		{"inp-published", "overgo_wan_inp_start.png", 15.0},
		{"control-published", "overgo_wan_control_start.png", 25.0},
		{"camera-zoom-in", "overgo_wan_camera_start.png", 25.0},
	}

	var firstGot []float32
	for _, tc := range cases {
		t.Run(tc.section, func(t *testing.T) {
			var rec wanClipRecording
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings/pass-1", tc.section+".json"))))(t), &rec))
			var clipFile string
			for _, f := range rec.Files {
				if f.Node == "overgo-save-clipv" {
					clipFile = f.Name
					break
				}
			}
			if clipFile == "" {
				t.Fatalf("recording %s missing overgo-save-clipv", tc.section)
			}
			src := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", tc.section, clipFile)))(t)
			defer src.Close()
			want := testcheck.Must(safetensors.ReadF32(src.Tensors["penultimate_hidden_states"]))(t)

			imgBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, tc.imageFile)))(t)
			got := testcheck.Must(card.PenultimateTokens(ctx, imgBytes))(t)
			if len(got) != len(want) {
				t.Fatalf("penultimate len=%d, want %d", len(got), len(want))
			}
			held := driver.ProcessCurrentBytes()
			if once := testcheck.Must(enc.ReadPenultimate(ctx, 0, imgBytes))(t); !slices.Equal(once, got) {
				t.Error("a read that opens the card for itself gives other rows")
			}
			if after := driver.ProcessCurrentBytes(); after != held {
				t.Errorf("a read that opens the card for itself leaves %d bytes held, want %d", after, held)
			}
			db := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			clsDB := testcheck.Must(testutil.LatentDecibels(got[:1280], want[:1280]))(t)
			t.Logf("%s (%s) clip_vision_h penultimate parity: total=%.2f dB, cls=%.2f dB", tc.section, tc.imageFile, db, clsDB)
			if db < tc.minDB || clsDB < 40.0 {
				t.Errorf("%s clip_vision_h parity fell short: total=%.2f dB (want >= %.1f), cls=%.2f dB (want >= 40.0)",
					tc.section, db, tc.minDB, clsDB)
			}
			if firstGot == nil {
				firstGot = got
			} else {
				ctrlDB := testcheck.Must(testutil.LatentDecibels(got, firstGot))(t)
				t.Logf("%s vs %s separation control: %.2f dB", tc.section, cases[0].section, ctrlDB)
				if ctrlDB >= 10.0 {
					t.Errorf("different start images not separated: %.2f dB", ctrlDB)
				}
			}
		})
	}
}
