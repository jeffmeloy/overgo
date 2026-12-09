//go:build modeltest

package latentimage

import (
	"testing"
)

// VerifyEncoderCheckpoint must derive the Qwen3-VL text-encoder geometry from the
// REAL Krea-2-Turbo checkpoint (headers only): every consumed tensor present at
// the exact shape, the 12 SELECTED layers config-read from
// model_index.text_encoder_select_layers, and their capture-after mapping.
func TestEncoderDerivesFromRealCheckpoint(t *testing.T) {
	dir := kreaDirOrSkip(t)
	w, err := VerifyEncoderCheckpoint(dir)
	if err != nil {
		if w != nil {
			for _, c := range w.Checks {
				if !c.Equal() {
					t.Errorf("%s", c.String())
				}
			}
		}
		t.Fatalf("VerifyEncoderCheckpoint: %v", err)
	}
	wantSel := []int{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}
	if len(w.SelectLayers) != len(wantSel) {
		t.Fatalf("select layers=%v want %v", w.SelectLayers, wantSel)
	}
	for i := range wantSel {
		if w.SelectLayers[i] != wantSel[i] {
			t.Errorf("select[%d]=%d want %d", i, w.SelectLayers[i], wantSel[i])
		}
		if w.CaptureAfter[i] != wantSel[i]-1 {
			t.Errorf("captureAfter[%d]=%d want %d", i, w.CaptureAfter[i], wantSel[i]-1)
		}
	}
	if w.Intermediate != 9728 {
		t.Errorf("intermediate=%d want 9728", w.Intermediate)
	}
	spec, _ := Derive(dir)
	e := spec.TextEncoder
	for _, tc := range []struct {
		name      string
		got, want int
	}{
		{"hidden_layers", e.HiddenLayers, 36}, {"hidden", e.Hidden, 2560},
		{"heads", e.Heads, 32}, {"kv_heads", e.KVHeads, 8}, {"head_dim", e.HeadDim, 128},
		{"vocab", e.VocabSize, 151936}, {"text_layers", len(e.SelectLayers), spec.Transformer.TextLayers},
	} {
		if tc.got != tc.want {
			t.Errorf("%s=%d want %d", tc.name, tc.got, tc.want)
		}
	}
	t.Logf("encoder geometry verified vs real ckpt: %d tensors consumed, select=%v, captured after layers=%v, rms_eps=%g theta=%g",
		w.Tensors, w.SelectLayers, w.CaptureAfter, e.RMSNormEps, e.RopeTheta)
}
