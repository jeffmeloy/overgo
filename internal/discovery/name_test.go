package discovery

import "testing"

// TestLocationNameNamesTheModelNotItsParts names a single-file GGUF by
// itself and a directory model by the deepest segment that is neither a
// weights file nor a generic component directory, dotted names included.
func TestLocationNameNamesTheModelNotItsParts(t *testing.T) {
	t.Parallel()
	for location, want := range map[string]string{
		`C:\models\Qwen2.5-0.5B-f16.gguf`:                                "Qwen2.5-0.5B-f16",
		`C:\models\Qwen2.5-0.5B\model.safetensors`:                       "Qwen2.5-0.5B",
		`C:\models\Qwen2.5-0.5B`:                                         "Qwen2.5-0.5B",
		`C:\models\Krea-2-Turbo\text_encoder\model.safetensors`:          "Krea-2-Turbo",
		`C:\models\tabfm-1.0.0-pytorch\classification\model.safetensors`: "tabfm-1.0.0-pytorch",
		`C:\models\LiveEdit\ar-forcing_002000.pt`:                        "LiveEdit",
		`C:\models\Wan\model-00001-of-00008.safetensors`:                 "Wan",
		// Self-Forcing keeps its weights in a checkpoints folder; its row was named "checkpoints" (readme-speed).
		`C:\models\Self-Forcing\checkpoints\self_forcing_dmd.pt`:                              "Self-Forcing",
		`C:\models\Wan2.1-Fun-1.3B-InP\diffusion_models\wan2.1_fun_inp_1.3B_bf16.safetensors`: "Wan2.1-Fun-1.3B-InP",
		`C:\models\Wan2.1-Fun-1.3B-Control\clip_vision\clip_vision_h.safetensors`:             "Wan2.1-Fun-1.3B-Control",
		`C:\models\Wan2.1-Fun-1.3B-Camera\vae\wan_2.1_vae.safetensors`:                        "Wan2.1-Fun-1.3B-Camera",
		`C:\references\bookstudio\text_encoders\qwen3vl_32b.safetensors`:                      "bookstudio",
		`C:\data\checkpoints\qwen25-05b-judged-proof`:                                         "qwen25-05b-judged-proof",
	} {
		if got := LocationName(location); got != want {
			t.Errorf("LocationName(%q) = %q, want %q", location, got, want)
		}
	}
}
