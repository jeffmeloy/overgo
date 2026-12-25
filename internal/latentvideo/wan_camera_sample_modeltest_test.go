//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func readRecordedCameraTensor(t *testing.T, refRoot, run, section string) []float32 {
	t.Helper()
	var rec wanRecordingReceipt
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &rec))
	for _, f := range rec.Files {
		if f.Node == "overgo-save-camera" {
			src := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, run, section, f.Name)))(t)
			defer src.Close()
			info, ok := src.Tensors["tensor"]
			if !ok {
				t.Fatalf("%s/%s: missing tensor key in %s", run, section, f.Name)
			}
			return testcheck.Must(safetensors.ReadF32(info))(t)
		}
	}
	t.Fatalf("%s/%s: no overgo-save-camera tensor recorded", run, section)
	return nil
}

// TestTheCameraEmbeddingMatchesComfyUIs checks WanCameraEmbedding against
// ComfyUI's recorded overgo-save-camera tensors for both recorded camera moves
// ("Zoom In" and "Pan Right" at 832x480, 81 frames, speed 1.0).
func TestTheCameraEmbeddingMatchesComfyUIs(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	refRoot := roots.References("comfy", "wan-official")

	cases := []struct {
		section string
		pose    string
	}{
		{section: "camera-zoom-in", pose: "Zoom In"},
		{section: "camera-pan-right", pose: "Pan Right"},
	}
	for _, tc := range cases {
		t.Run(tc.section, func(t *testing.T) {
			want := readRecordedCameraTensor(t, refRoot, "pass-1", tc.section)
			got := testcheck.Must(WanCameraEmbedding(tc.pose, 832, 480, 81, 1.0))(t)
			if len(got) != len(want) {
				t.Fatalf("%s: got %d elements, want %d", tc.section, len(got), len(want))
			}
			var maxAbs float64
			for i := range want {
				if d := math.Abs(float64(got[i] - want[i])); d > maxAbs {
					maxAbs = d
				}
			}
			snr := testcheck.Must(testutil.LatentDecibels(got, want))(t)
			t.Logf("%s (%s): SNR=%.2f dB, maxAbs=%.3e", tc.section, tc.pose, snr, maxAbs)
			if snr < 90 || maxAbs > 1e-4 {
				t.Errorf("%s camera embedding diverged: SNR=%.2f dB, maxAbs=%.3e", tc.section, snr, maxAbs)
			}
		})
	}
}
