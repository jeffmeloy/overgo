package latentmusic

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// Propagate the first and last latent that can influence a chunk forward.
// A kernel of two strides reaches half a stride outside each side, and
// each centered seven-tap kernel adds three samples per dilation.
func TestOobleckChunkContext(t *testing.T) {
	c := codecConfig{Ratios: []int{2, 4, 4, 6, 10}}
	reach, hop := 3, 1
	for _, stride := range slices.Backward(c.Ratios) {

		reach = reach*stride + stride/2 + 3*(1+3+9)
		hop *= stride
	}
	reach += 3
	margin := c.halo()
	if margin*hop < reach || (margin-1)*hop >= reach {
		t.Fatalf("context of %d latents for %d samples at hop %d", margin, reach, hop)
	}
}

func TestOobleckInputs(t *testing.T) {
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "config.json", `{
 "_class_name":"AutoencoderOobleck","audio_channels":2,"sampling_rate":48000,
 "decoder_input_channels":64,"decoder_channels":128,"channel_multiples":[1,2,4,8,16],
 "downsampling_ratios":[2,4,4,6,10]}`)
	for _, c := range []struct{ size, chunk int }{{0, 1}, {63, 1}, {64, 0}, {64, -1}} {
		if _, err := decodeStereo(t.Context(), nil, dir, make([]float32, c.size), c.chunk); err == nil || err.Error() != "invalid Oobleck decoder layout" {
			t.Fatal(c, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := decodeStereo(ctx, nil, dir, make([]float32, 64), 1); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
