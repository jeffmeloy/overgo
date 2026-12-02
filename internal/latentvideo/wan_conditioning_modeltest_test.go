//go:build modeltest

package latentvideo

import (
	"context"
	"encoding/json"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func loadPNGImage(t *testing.T, path string) image.Image {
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
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)

	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	vaeMetas := testcheck.Must(readWanCatalog(vaePath))(t)
	encPlan := testcheck.Must(CompileVAEEncoderPlan(vaeMetas))(t)
	encSession := testcheck.Must(newVAEEncoderCUDASession(vaePath, encPlan, 0))(t)
	t.Cleanup(func() { testcheck.NoError(t, encSession.Close()) })

	encode := func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
		lat, _, err := encSession.Encode(c, plan, source)
		return lat, err
	}
	codecProfile := SourceCodecProfile{
		InputChannels:  media.RGBChannels,
		LatentChannels: len(profile.LatentStats.Mean),
		Stride:         profile.Policy.VAEStride,
		LatentStats:    profile.LatentStats,
	}

	readCondFiles := func(section string) (rec wanRecordingReceipt, condSrc *safetensors.Source) {
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings/pass-1", section+".json"))))(t)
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

	checkMaskExact := func(t *testing.T, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("mask len=%d, want %d", len(got), len(want))
		}
		maxDiff := 0.0
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff != 0 {
			t.Fatalf("mask max abs diff = %g; want 0 (bit-exact)", maxDiff)
		}
	}

	t.Run("inp-start-and-end", func(t *testing.T) {
		_, condSrc := readCondFiles("inp-published")
		defer condSrc.Close()
		startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_start.png"))
		endImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_end.png"))

		got := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
			Mode:        WanConditioningInP,
			Profile:     codecProfile,
			Width:       480,
			Height:      768,
			Frames:      81,
			StartImages: []image.Image{startImg},
			EndImages:   []image.Image{endImg},
		}))(t)

		wantRaw := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_latent_image"]))(t)
		wantMask := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_mask"]))(t)
		plane := got.LatentFrames * got.LatentHeight * got.LatentWidth
		wantNorm := normalizeRecordedLatent(wantRaw, profile.LatentStats, 16, plane)

		checkMaskExact(t, got.Mask, wantMask)
		db := testcheck.Must(testutil.LatentDecibels(got.Latent, wantNorm))(t)
		t.Logf("inp-published conditioning latent parity: %.2f dB, mask exact (len=%d, modelInput=%d)", db, len(got.Mask), len(got.ModelInput))
		if db < 35.0 {
			t.Errorf("inp-published conditioning latent parity %.2f dB < 35.0 dB", db)
		}
		if len(got.ModelInput) != 20*plane {
			t.Errorf("inp-published ModelInput len=%d, want %d", len(got.ModelInput), 20*plane)
		}
		for i := range len(got.Mask) {
			if got.ModelInput[i] != 1.0-got.Mask[i] {
				t.Fatalf("inp ModelInput mask channel[%d]=%g, want %g", i, got.ModelInput[i], 1.0-got.Mask[i])
			}
		}
	})

	t.Run("inp-start-only", func(t *testing.T) {
		_, condSrc := readCondFiles("inp-start-only")
		defer condSrc.Close()
		startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_start.png"))

		got := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
			Mode:        WanConditioningInP,
			Profile:     codecProfile,
			Width:       480,
			Height:      768,
			Frames:      81,
			StartImages: []image.Image{startImg},
		}))(t)

		wantRaw := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_latent_image"]))(t)
		wantMask := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_mask"]))(t)
		plane := got.LatentFrames * got.LatentHeight * got.LatentWidth
		wantNorm := normalizeRecordedLatent(wantRaw, profile.LatentStats, 16, plane)

		checkMaskExact(t, got.Mask, wantMask)
		db := testcheck.Must(testutil.LatentDecibels(got.Latent, wantNorm))(t)
		t.Logf("inp-start-only conditioning latent parity: %.2f dB, mask exact", db)
		if db < 35.0 {
			t.Errorf("inp-start-only conditioning latent parity %.2f dB < 35.0 dB", db)
		}
	})

	t.Run("control-clip-and-start", func(t *testing.T) {
		rec, condSrc := readCondFiles("control-published")
		defer condSrc.Close()
		var cannyFrames []image.Image
		for _, f := range rec.Files {
			if f.Node == "overgo-save-canny" {
				cannyFrames = append(cannyFrames, loadPNGImage(t, filepath.Join(refRoot, "pass-1", "control-published", f.Name)))
			}
		}
		if len(cannyFrames) != 77 {
			t.Fatalf("expected 77 recorded canny frames, got %d", len(cannyFrames))
		}
		startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_control_start.png"))

		got := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
			Mode:          WanConditioningControl,
			Profile:       codecProfile,
			Width:         960,
			Height:        544,
			Frames:        77,
			StartImages:   []image.Image{startImg},
			ControlFrames: cannyFrames,
		}))(t)

		if got.Mask != nil {
			t.Fatalf("control conditioning must have no mask, got len=%d", len(got.Mask))
		}
		wantRaw := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_latent_image"]))(t)
		plane := got.LatentFrames * got.LatentHeight * got.LatentWidth
		wantNorm := normalizeRecordedLatent(wantRaw, profile.LatentStats, 32, plane)

		db := testcheck.Must(testutil.LatentDecibels(got.Latent, wantNorm))(t)
		ctrlDB := testcheck.Must(testutil.LatentDecibels(got.Latent[:16*plane], wantNorm[:16*plane]))(t)
		startDB := testcheck.Must(testutil.LatentDecibels(got.Latent[16*plane:], wantNorm[16*plane:]))(t)
		t.Logf("control-published conditioning latent parity: total=%.2f dB (control=%.2f dB, start=%.2f dB)", db, ctrlDB, startDB)
		if db < 35.0 || ctrlDB < 35.0 || startDB < 35.0 {
			t.Errorf("control-published conditioning parity fell below 35.0 dB: total=%.2f ctrl=%.2f start=%.2f", db, ctrlDB, startDB)
		}
		if len(got.ModelInput) != 32*plane {
			t.Errorf("control-published ModelInput len=%d, want %d", len(got.ModelInput), 32*plane)
		}
	})

	t.Run("camera-start", func(t *testing.T) {
		_, condSrc := readCondFiles("camera-zoom-in")
		defer condSrc.Close()
		startImg := loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_camera_start.png"))

		got := testcheck.Must(BuildWanConditioning(ctx, encode, WanConditioningRequest{
			Mode:        WanConditioningCamera,
			Profile:     codecProfile,
			Width:       832,
			Height:      480,
			Frames:      81,
			StartImages: []image.Image{startImg},
		}))(t)

		wantRaw := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_latent_image"]))(t)
		wantMask := testcheck.Must(safetensors.ReadF32(condSrc.Tensors["0.meta.concat_mask"]))(t)
		plane := got.LatentFrames * got.LatentHeight * got.LatentWidth
		wantNorm := normalizeRecordedLatent(wantRaw, profile.LatentStats, 16, plane)

		checkMaskExact(t, got.Mask, wantMask)
		db := testcheck.Must(testutil.LatentDecibels(got.Latent, wantNorm))(t)
		t.Logf("camera-zoom-in conditioning latent parity: %.2f dB, mask exact (modelInput=%d)", db, len(got.ModelInput))
		if db < 35.0 {
			t.Errorf("camera-zoom-in conditioning latent parity %.2f dB < 35.0 dB", db)
		}
		if len(got.ModelInput) != 16*plane {
			t.Errorf("camera-zoom-in ModelInput len=%d, want %d", len(got.ModelInput), 16*plane)
		}
	})
}
