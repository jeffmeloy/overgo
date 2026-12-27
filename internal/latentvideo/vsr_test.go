package latentvideo

import (
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestVSRWindowAndVelocityContracts(t *testing.T) {
	t.Parallel()
	for _, shape := range []media.MP4Shape{
		{Width: 256, Height: 256, Frames: 5, FPS: 25},
		{Width: 256, Height: 256, Frames: 4, FPS: 24},
		{Width: 257, Height: 256, Frames: 5, FPS: 24},
		{Width: 128, Height: 128, Frames: 5, FPS: 24},
	} {
		if _, err := planVSR(shape, 2); err == nil {
			t.Fatalf("accepted an unsupported 2x window %+v", shape)
		}
	}
	sampler := newVSRFlow()
	x := make([]float32, vsrChannels)
	if err := sampler.Step(x, x, x); err == nil {
		t.Fatal("accepted a single velocity instead of the grid")
	}
	v := make([]float32, vsrChannels*vsrGrid)
	for range 2 {
		testcheck.NoError(t, sampler.Step(x, x, v))
	}
	if err := sampler.Step(x, x, v); err == nil {
		t.Fatal("accepted a third step")
	}
}
