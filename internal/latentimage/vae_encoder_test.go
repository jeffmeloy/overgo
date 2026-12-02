//go:build cudatest

package latentimage

import "testing"

// TestMOSSEncoderCompact holds the native encoder to the pinned diffusers source
// on the compact checkpoint: the moments' mean and the normalized packed latent.
func TestMOSSEncoderCompact(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	encoderGoldenCheck(t, root, "encoder-compact.safetensors", "6ff0deefa4a0b0b0a3f3ccab19e79d008bff070ae26a79801af0535c559def3f", 32, 48, 1)
}
