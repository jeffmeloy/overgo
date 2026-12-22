package latentimage

import (
	"context"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/hostmath"
)

const zImageVAEChannels = 16

func (d *ZImageDenoiser) decode(ctx context.Context, vaePath string, width, height int, latent []float32) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	const stride = 8
	h, w := height/stride, width/stride
	if h <= 0 || w <= 0 || width%stride != 0 || height%stride != 0 || checked.Length(latent, zImageVAEChannels, h, w) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("Z-Image decoder: invalid latent of length %d for %dx%d", len(latent), width, height)
	}
	if d.decoder == nil {
		decoder, err := loadFluxDecoder(vaePath, spatialVAEConfig{Latent: zImageVAEChannels, Channels: []int{128, 256, 512, 512}, Activation: "silu", Attention: true, Layers: 2, Output: 3, Groups: 32})
		if err != nil {
			return nil, err
		}
		d.decoder, err = bindSpatialDecoder(ctx, d.session, decoder, h, w)
		if err != nil {
			return nil, err
		}
		d.session.Seal()
	}
	return d.decoder.decode(ctx, zImageDecoderInput(latent))
}

// zImageDecoderInput reverses FLUX.1 scaling in stable-diffusion.cpp
// 532d2c15c4 auto_encoder_kl.hpp and interleaves channels for the spatial VAE.
func zImageDecoderInput(latent []float32) []float32 {
	input := hostmath.Transpose2D(latent, zImageVAEChannels, len(latent)/zImageVAEChannels)
	for i, x := range input {
		input[i] = x/0.3611 + 0.1159
	}
	return input
}
