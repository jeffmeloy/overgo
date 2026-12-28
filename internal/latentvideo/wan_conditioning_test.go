package latentvideo

import (
	"context"
	"image"
	"image/color"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func solidImage(w, h int, c color.NRGBA) image.Image {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA(x, y, c)
		}
	}
	return img
}

func TestWanSpatialMask(t *testing.T) {
	t.Parallel()
	const width, height, frames = 16, 8, 9
	const frame = width * height
	req := WanConditioningRequest{
		Mode: WanConditioningInP, Width: width, Height: height, Frames: frames,
		Profile: SourceCodecProfile{
			InputChannels: media.RGBChannels, LatentChannels: 1, Stride: [3]int{4, 4, 8},
			LatentStats: VAELatentStats{Mean: []float32{0}, Std: []float32{1}},
		},
		StartImages: slices.Repeat([]image.Image{solidImage(width, height, color.NRGBA{R: 255, A: 255})}, frames),
	}
	var source []float32
	encode := func(_ context.Context, p sourceCodecPlan, rgb []float32) ([]float32, error) {
		source = rgb
		return make([]float32, testcheck.Must(p.LatentElements())(t)), nil
	}
	var memo wanVisualMemo
	calls := 0
	read := func() WanConditioning {
		return testcheck.Must(memo.conditioning(req, func() (WanConditioning, error) {
			calls++
			return BuildWanConditioning(t.Context(), encode, req)
		}))(t)
	}
	original := read()
	req.GeneratePixels = make([]byte, frame*frames)
	if !slices.Equal(original.ModelInput, read().ModelInput) {
		t.Fatal("empty selection changed full conditioning")
	}
	// Top right in frame zero repeats in all four channels. Frame
	// four closes the first group, five starts the next, eight ends it.
	for _, p := range []int{8, frame + 7, 4*frame + width*4, 5 * frame, 9*frame - 1} {
		req.GeneratePixels[p] = 1
	}
	intact := read()
	want := make([]float32, 48)
	for _, i := range []int{1, 13, 25, 37, 4, 36 + 4 + 2, 8, 36 + 8 + 3} {
		want[i] = 1
	}
	if !slices.Equal(intact.Mask, want) {
		t.Fatalf("mask %v, want %v", intact.Mask, want)
	}
	for i, v := range want {
		if intact.ModelInput[i] != 1-v {
			t.Fatalf("denoiser mask at %d", i)
		}
	}
	before := source
	req.Neutralize = true
	neutral := read()
	read()
	if calls != 4 || !slices.Equal(neutral.Mask, want) {
		t.Fatalf("stale mask or source, %d encodes", calls)
	}
	for i, v := range before {
		if req.GeneratePixels[i%len(req.GeneratePixels)] != 0 {
			v = 0
		}
		if source[i] != v {
			t.Fatalf("signed input at %d = %g, want %g", i, source[i], v)
		}
	}
	req.GeneratePixels = req.GeneratePixels[:len(req.GeneratePixels)-1]
	if _, err := BuildWanConditioning(t.Context(), encode, req); err == nil {
		t.Fatal("accepted truncated mask")
	}
	req.GeneratePixels = nil
	if _, err := BuildWanConditioning(t.Context(), encode, req); err == nil {
		t.Fatal("accepted neutralization without a mask")
	}
}

func TestWanConditioningBuilderModes(t *testing.T) {
	t.Parallel()
	profile := SourceCodecProfile{
		InputChannels:  media.RGBChannels,
		LatentChannels: 2,
		Stride:         [3]int{4, 8, 8},
		LatentStats:    VAELatentStats{Mean: []float32{0, 0}, Std: []float32{1, 1}},
	}
	stubEncode := func(_ context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
		n := testcheck.Must(plan.LatentElements())(t)
		out := make([]float32, n)
		mean := float32(0)
		for _, v := range source {
			mean += v
		}
		mean /= float32(len(source))
		for i := range out {
			out[i] = mean + float32(i%3)*0.1
		}
		return out, nil
	}
	start := solidImage(32, 16, color.NRGBA{R: 255, G: 0, B: 0, A: 255})
	end := solidImage(16, 32, color.NRGBA{R: 0, G: 0, B: 255, A: 255})

	inp := testcheck.Must(BuildWanConditioning(t.Context(), stubEncode, WanConditioningRequest{
		Mode: WanConditioningInP, Profile: profile, Width: 16, Height: 16, Frames: 9,
		StartImages: []image.Image{start}, EndImages: []image.Image{end},
	}))(t)
	if inp.LatentFrames != 3 || len(inp.Mask) != 4*3*2*2 || len(inp.ModelInput) != (4+2)*3*2*2 {
		t.Fatalf("unexpected inp conditioning: F=%d mask=%d modelInput=%d", inp.LatentFrames, len(inp.Mask), len(inp.ModelInput))
	}

	ctrl := testcheck.Must(BuildWanConditioning(t.Context(), stubEncode, WanConditioningRequest{
		Mode: WanConditioningControl, Profile: profile, Width: 16, Height: 16, Frames: 5,
		StartImages: []image.Image{start}, ControlFrames: []image.Image{start, end, start, end, start},
	}))(t)
	if ctrl.Mask != nil || len(ctrl.ModelInput) != 2*2*2*2*2 {
		t.Fatalf("unexpected control conditioning: mask=%v modelInput=%d", ctrl.Mask != nil, len(ctrl.ModelInput))
	}

	cam := testcheck.Must(BuildWanConditioning(t.Context(), stubEncode, WanConditioningRequest{
		Mode: WanConditioningCamera, Profile: profile, Width: 16, Height: 16, Frames: 9,
		StartImages: []image.Image{start},
	}))(t)
	if len(cam.Mask) != 4*3*2*2 || len(cam.ModelInput) != 2*3*2*2 {
		t.Fatalf("unexpected camera conditioning: mask=%d modelInput=%d", len(cam.Mask), len(cam.ModelInput))
	}

	if _, err := BuildWanConditioning(t.Context(), nil, WanConditioningRequest{Mode: WanConditioningInP}); err == nil {
		t.Error("expected refusal for nil encoder")
	}
	if _, err := BuildWanConditioning(t.Context(), stubEncode, WanConditioningRequest{
		Mode: "unknown", Profile: profile, Width: 16, Height: 16, Frames: 5,
	}); err == nil {
		t.Error("expected refusal for unknown mode")
	}

	proj := &WanImageProjector{
		InDim: 4, OutDim: 6,
		norm0W: []float32{1, 1, 1, 1}, norm0B: make([]float32, 4),
		linear1W: make([]float32, 16), bias1: []float32{0.1, 0.2, 0.3, 0.4},
		linear3W: make([]float32, 24), bias3: []float32{1, 2, 3, 4, 5, 6},
		norm4W: []float32{1, 1, 1, 1, 1, 1}, norm4B: make([]float32, 6),
	}
	imgOut := testcheck.Must(proj.Project([]float32{1, 2, 3, 4, 5, 6, 7, 8}))(t)
	if len(imgOut) != 12 {
		t.Fatalf("projected len=%d, want 12", len(imgOut))
	}
}
