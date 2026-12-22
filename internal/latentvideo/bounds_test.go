package latentvideo

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// TestProfileControlBoundsFollowTheStrides pins the presets' source: the
// shipped profile's generation policy gives the defaults, the VAE stride
// times the patch size gives the step per axis, and the sample rate rides
// the frame count.
func TestProfileControlBoundsFollowTheStrides(t *testing.T) {
	profile := testcheck.Must(declaredProfile())(t)
	var config DenoiserConfig
	config.Policy = profile.Policy
	config.PatchSize[tensor.FirstOffset], config.PatchSize[tensor.SingletonExtent], config.PatchSize[tensor.PairedExtent] = 1, 2, 2
	bounds := profileControlBounds(profile, config)
	want := map[string]controlBound{
		"width":  {Default: profile.Generation.Width, Step: profile.Policy.VAEStride[tensor.PairedExtent] * 2},
		"height": {Default: profile.Generation.Height, Step: profile.Policy.VAEStride[tensor.SingletonExtent] * 2},
		"frames": {Default: profile.Generation.Frames, Step: profile.Policy.VAEStride[tensor.FirstOffset], Rate: profile.SampleFPS},
		"steps":  {Default: profile.Generation.Steps},
	}
	for name, expected := range want {
		if bounds[name] != expected {
			t.Fatalf("%s = %+v, want %+v", name, bounds[name], expected)
		}
	}
	if bounds["width"].Step == 0 || bounds["frames"].Rate == 0 || bounds["frames"].Default%bounds["frames"].Step != 1 {
		t.Fatalf("the shipped profile's geometry is not a valid preset source: %+v", bounds)
	}
}

func TestFL2VAClipGrid(t *testing.T) {
	p := FL2VA(true, true, true)
	for _, tc := range []struct {
		width, height, frames, fps int
		valid                      bool
	}{
		{1344, 768, 5, 24, true}, {1344, 768, 56, 24, true}, {768, 1344, 124, 24, true},
		{1344, 768, 4, 24, false}, {1344, 768, 55, 24, false}, {1344, 768, 57, 24, false},
		{1344, 768, 56, 16, false}, {1328, 768, 56, 24, false}, {1344, 752, 56, 24, false},
	} {
		if err := p.CheckClip(tc.width, tc.height, tc.frames, tc.fps); (err == nil) != tc.valid {
			t.Errorf("%+v: %v", tc, err)
		}
	}
}
