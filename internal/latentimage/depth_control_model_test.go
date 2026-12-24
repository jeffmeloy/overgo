//go:build modeltest

package latentimage

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/png"
	"path/filepath"
	"testing"

	"overgo/internal/media"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/vitencoder"
)

// The depth section's nodes (fixtures/comfy/moss-ultra/requests/depth-control.json): its sampler, its control
// (MOSSImageControl), its depth estimator (DepthAnythingV2Preprocessor), its LoRA loader and its sharpening.
const (
	depthControlSampler   = "443"
	depthControlNode      = "612:441"
	depthControlEstimator = "612:438"
	depthControlLoader    = "668"
	depthControlSharpen   = "609"
)

// depthControlSection is the depth section's request as its recording asks it, at 1024 x 576 from the recorder's
// picture, and the depth map it reads, a PNG of overgo's Depth Anything V2 map at the section's resolution, made on the
// host before the request.
func depthControlSection(t testing.TB, recording comfySection) (Request, []byte) {
	t.Helper()
	request := depthControlRequest(t, recording)
	const width, height = 1024, 576
	picture := testcheck.Must(png.Decode(bytes.NewReader(ultraPictureBytes(t))))(t)
	levels := testcheck.Must(media.ScaleLikeComfyUI(picture, width, height))(t)
	unit := make([]float32, len(levels))
	for index, level := range levels {
		unit[index] = float32(level) / media.UnitLevels
	}
	estimate := testcheck.Must(vitencoder.LoadDepthAnything(filepath.Join(testutil.ModelArtifactDir(t, "depth-anything-v2-small"), "depth_anything_v2_vits.pth")))(t)
	depth, mapHeight, mapWidth, err := estimate.DepthMap(unit, height, width, depthResolution)
	testcheck.NoError(t, err)
	gray := image.NewGray(image.Rect(0, 0, mapWidth, mapHeight))
	copy(gray.Pix, depth)
	var depthPNG bytes.Buffer
	testcheck.NoError(t, png.Encode(&depthPNG, gray))
	request.Control.Map, request.Control.Picture = base64.StdEncoding.EncodeToString(depthPNG.Bytes()), ""
	return request, depthPNG.Bytes()
}

// depthControlRequest is the depth section's request as ComfyUI's run asked it, at 1024 x 576 from the recorder's
// picture, its depth map estimated as the request is drawn (612:438 at depthResolution), its adapters its loader's and
// its finishing's sharpening.
func depthControlRequest(t testing.TB, recording comfySection) Request {
	t.Helper()
	sampler, control, estimator := recording.inputs(depthControlSampler), recording.inputs(depthControlNode), recording.inputs(depthControlEstimator)
	if recording.Set["513.image"] != "overgo-recorder-input.png" || recording.Set["690.megapixels"] != 0.5625 || sampler["sampler_name"] != "er_sde" ||
		sampler["scheduler"] != sampling.ScheduleBongTangent || len(recording.Texts["607"]) != 1 || len(recording.Texts["608"]) != 1 ||
		estimator["resolution"] != float64(depthResolution) {
		t.Fatalf("the recording set %v over a sampler of %v and an estimate of %v with prompts %v; want the section at 1024 x 576 from the recorder's picture",
			recording.Set, sampler, estimator, recording.Texts)
	}
	const width, height = 1024, 576
	guidance := float32(sampler["cfg"].(float64))
	strength := float32(control["strength"].(float64))
	end := control["end_percent"].(float64)
	none := []int{}
	return Request{Prompt: recording.Texts["607"][0], NegativePrompt: recording.Texts["608"][0], GuidanceScale: &guidance, Width: width, Height: height,
		Steps: int(sampler["steps"].(float64)), Seed: int64(sampler["seed"].(float64)), Adapters: loaderAdapters(t, recording, depthControlLoader), SkipBlocks: &none,
		Schedule: &sampling.Schedule{Sampler: sampling.SamplerERSDE, Name: sampling.ScheduleBongTangent},
		Control: &DepthControl{Picture: base64.StdEncoding.EncodeToString(ultraPictureBytes(t)), Strength: &strength,
			Start: control["start_percent"].(float64), End: &end},
		Sharpen: textSection(t, recording, depthControlSampler, "607", "608", depthControlSharpen).Sharpen}
}
