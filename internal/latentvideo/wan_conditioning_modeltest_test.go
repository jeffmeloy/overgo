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
	"time"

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

func readWanRecording(t *testing.T, run, section string) wanRecordingReceipt {
	t.Helper()
	var rec wanRecordingReceipt
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &rec))
	return rec
}

// Check all four conditioning layouts on one encoder, then pass the two live
// InP inputs to the denoiser. The served workflows use the library codec,
// so their encoded inputs cannot stand in for these kernel results.
func checkWanConditioning(t *testing.T, wanRoot, refRoot string, profile Profile) (both, start []float32) {
	t.Helper()
	ctx := t.Context()
	loaded := time.Now()
	inputsDir := filepath.Join(refRoot, "inputs")

	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	encPlan := testcheck.Must(CompileVAEEncoderPlan(vaeMetas))(t)
	encSession := testcheck.Must(newVAEEncoderCUDASession(vaePath, encPlan, 0))(t)
	defer func() { testcheck.NoError(t, encSession.Close()) }()
	t.Logf("VAE load=%s", time.Since(loaded))

	codecProfile := profile.codecProfile()

	// Keep each recording's own source, expected channel layout and tensors.
	for _, tc := range []struct {
		name, section, start                           string
		mode                                           WanConditioningMode
		width, height, frames, channels, modelChannels int
		input                                          *[]float32
	}{
		{"inp-start-and-end", "inp-published", "inp", WanConditioningInP, 480, 768, 81, 16, 20, &both},
		{"inp-start-only", "inp-start-only", "inp", WanConditioningInP, 480, 768, 81, 16, 20, &start},
		{"control-clip-and-start", "control-published", "control", WanConditioningControl, 960, 544, 77, 32, 32, nil},
		{"camera-start", "camera-zoom-in", "camera", WanConditioningCamera, 832, 480, 81, 16, 16, nil},
	} {
		rec := readWanRecording(t, "pass-1", tc.section)
		req := WanConditioningRequest{
			Mode: tc.mode, Profile: codecProfile, Width: tc.width, Height: tc.height, Frames: tc.frames,
			StartImages: []image.Image{loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_"+tc.start+"_start.png"))},
		}
		if tc.section == "inp-published" {
			req.EndImages = []image.Image{loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_end.png"))}
		}
		if tc.mode == WanConditioningControl {
			for _, file := range wanNodeFiles(rec, "overgo-save-canny") {
				req.ControlFrames = append(req.ControlFrames, loadPNGImage(t, filepath.Join(refRoot, "pass-1", tc.section, file)))
			}
			if len(req.ControlFrames) != tc.frames {
				t.Fatalf("expected %d recorded canny frames, got %d", tc.frames, len(req.ControlFrames))
			}
		}
		encoded := time.Now()
		got := testcheck.Must(encSession.conditioning(ctx, req))(t)
		t.Logf("%s VAE encode=%s", tc.section, time.Since(encoded))
		// A filtered guidance subtest still needs its live inputs.
		if tc.input != nil {
			*tc.input = got.ModelInput
		}
		t.Run(tc.name, func(t *testing.T) {
			files := wanNodeFiles(rec, "overgo-save-cond-pos")
			if len(files) != 1 {
				t.Fatalf("%s: expected one overgo-save-cond-pos file, got %v", tc.section, files)
			}
			condSrc := testcheck.Must(safetensors.OpenFile(filepath.Join(refRoot, "pass-1", tc.section, files[0])))(t)
			defer condSrc.Close()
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
	return both, start
}
