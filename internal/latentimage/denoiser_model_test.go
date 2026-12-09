//go:build modeltest

package latentimage

import (
	"testing"
)

// The block shapes derived from spec must match the REAL Krea-2-Turbo checkpoint
// exactly, and every transformer tensor must be consumed by the forward
// (capability retention). Headers only -- no 51GB payload read.
func TestDenoiserDerivesFromRealCheckpoint(t *testing.T) {
	dir := kreaDirOrSkip(t)
	w, err := VerifyDenoiserCheckpoint(dir)
	if err != nil {
		if w != nil {
			for _, c := range w.Checks {
				if !c.Equal() {
					t.Errorf("%s", c.String())
				}
			}
		}
		t.Fatalf("VerifyDenoiserCheckpoint: %v", err)
	}
	// derived geometry sanity against the known Krea-2 config.
	spec, err := Derive(dir)
	if err != nil {
		t.Fatalf("Derive: %v", err)
	}
	tr := spec.Transformer
	for _, tc := range []struct {
		name      string
		got, want int
	}{
		{"layers", tr.Layers, 28},
		{"heads", tr.Heads, 48},
		{"kv_heads", tr.KVHeads, 12},
		{"head_dim", tr.HeadDim, 128},
		{"hidden", tr.Hidden, 6144},
		{"kv_dim", tr.KVDim, 1536},
		{"in_channels", tr.InChannels, 64},
		{"intermediate", tr.Intermediate, 16384},
		{"text_hidden", tr.TextHidden, 2560},
		{"text_layers", tr.TextLayers, 12},
	} {
		if tc.got != tc.want {
			t.Errorf("%s=%d want %d", tc.name, tc.got, tc.want)
		}
	}
	t.Logf("denoiser block shapes verified vs real ckpt: %d tensors consumed, 0 unconsumed, mod_fields=%d",
		w.Tensors, w.ModFields)
}
