//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func loadPNGImage(t testing.TB, path string) image.Image {
	t.Helper()
	f := testcheck.Must(os.Open(path))(t)
	defer f.Close()
	return testcheck.Must(png.Decode(f))(t)
}

func normalizeRecordedLatent(raw []float32, stats VAELatentStats, channels, plane int) []float32 {
	out := make([]float32, len(raw))
	nStats := len(stats.Mean)
	for c := range channels {
		mean := stats.Mean[c%nStats]
		std := stats.Std[c%nStats]
		base := c * plane
		for i := range plane {
			out[base+i] = (raw[base+i] - mean) / std
		}
	}
	return out
}

// TestTheConditioningLatentAndMaskMatchComfyUIs exercises the shared Wan
// conditioning builder for start+end pictures (InP), start-only picture (InP),
// control clip + start picture (Control, no mask), and start picture (Camera),
// holding every normalized conditioning latent and 4-channel frame mask to
// ComfyUI's recorded pass-1 conditioning tensors.
func TestTheConditioningLatentAndMaskMatchComfyUIs(t *testing.T) {
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	refRoot := roots.References("comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)

	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	encPlan := testcheck.Must(CompileVAEEncoderPlan(vaeMetas))(t)
	encSession := testcheck.Must(newVAEEncoderCUDASession(vaePath, encPlan, 0))(t)
	t.Cleanup(func() { testcheck.NoError(t, encSession.Close()) })

	codecProfile := profile.codecProfile()

	readCondFiles := func(t *testing.T, section string) (rec wanRecordingReceipt, condSrc *safetensors.Source) {
		raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings/pass-1", section+".json"))))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &rec))
		for _, f := range rec.Files {
			if f.Node == "overgo-save-cond-pos" {
				condSrc = testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", section, f.Name)))(t)
				return rec, condSrc
			}
		}
		t.Fatalf("recording %s missing overgo-save-cond-pos", section)
		return rec, nil
	}

	// Keep each recording's own source, expected channel layout and tensors.
	for _, tc := range []struct {
		name, section, start                           string
		mode                                           WanConditioningMode
		width, height, frames, channels, modelChannels int
	}{
		{"inp-start-and-end", "inp-published", "inp", WanConditioningInP, 480, 768, 81, 16, 20},
		{"inp-start-only", "inp-start-only", "inp", WanConditioningInP, 480, 768, 81, 16, 20},
		{"control-clip-and-start", "control-published", "control", WanConditioningControl, 960, 544, 77, 32, 32},
		{"camera-start", "camera-zoom-in", "camera", WanConditioningCamera, 832, 480, 81, 16, 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec, condSrc := readCondFiles(t, tc.section)
			defer condSrc.Close()
			req := WanConditioningRequest{
				Mode: tc.mode, Profile: codecProfile, Width: tc.width, Height: tc.height, Frames: tc.frames,
				StartImages: []image.Image{loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_"+tc.start+"_start.png"))},
			}
			if tc.section == "inp-published" {
				req.EndImages = []image.Image{loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_end.png"))}
			}
			if tc.mode == WanConditioningControl {
				for _, f := range rec.Files {
					if f.Node == "overgo-save-canny" {
						req.ControlFrames = append(req.ControlFrames, loadPNGImage(t, filepath.Join(refRoot, "pass-1", tc.section, f.Name)))
					}
				}
				if len(req.ControlFrames) != tc.frames {
					t.Fatalf("expected %d recorded canny frames, got %d", tc.frames, len(req.ControlFrames))
				}
			}
			got := testcheck.Must(encSession.conditioning(ctx, req))(t)
			plane := got.LatentFrames * got.LatentHeight * got.LatentWidth
			wantRaw := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_latent_image"]))(t)
			want := normalizeRecordedLatent(wantRaw, profile.LatentStats, tc.channels, plane)
			check := func(part string, values, reference []float32) {
				t.Helper()
				db := testcheck.Must(testutil.LatentDecibels(values, reference))(t)
				t.Logf("%s %s parity %.2f dB", tc.section, part, db)
				if db < 35.0 {
					t.Errorf("%s parity %.2f dB < 35.0 dB", part, db)
				}
			}
			check("conditioning latent", got.Latent, want)
			if len(got.ModelInput) != tc.modelChannels*plane {
				t.Fatalf("ModelInput len=%d, want %d", len(got.ModelInput), tc.modelChannels*plane)
			}
			if tc.mode == WanConditioningControl {
				if got.Mask != nil {
					t.Fatalf("control conditioning must have no mask, got len=%d", len(got.Mask))
				}
				check("control", got.Latent[:16*plane], want[:16*plane])
				check("start", got.Latent[16*plane:], want[16*plane:])
				return
			}
			mask := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_mask"]))(t)
			if !slices.Equal(got.Mask, mask) {
				t.Fatalf("mask differs from %s (%d values, want %d)", tc.section, len(got.Mask), len(mask))
			}
			if tc.mode == WanConditioningInP {
				for i, value := range mask {
					if got.ModelInput[i] != 1-value {
						t.Fatalf("inp ModelInput mask channel[%d]=%g, want %g", i, got.ModelInput[i], 1-value)
					}
				}
			}
		})
	}
}
