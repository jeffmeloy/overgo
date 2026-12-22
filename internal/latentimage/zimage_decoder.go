package latentimage

import (
	"context"
	"fmt"
	"math"

	"overgo/internal/checked"
	"overgo/internal/hostmath"
	"overgo/internal/media"
)

const (
	zImageVAEStride = zImageStride / zImagePatch
	zImageVAEScale  = 0.3611
	zImageVAEShift  = 0.1159
)

func zImageVAE() spatialVAEConfig {
	return spatialVAEConfig{Latent: zImageChannels, Channels: []int{128, 256, 512, 512}, Activation: "silu", Attention: true, Layers: 2, InChannels: media.RGBChannels, Output: media.RGBChannels, Groups: 32}
}

// setMoments caches the planar Gaussian parameters of auto_encoder_kl.hpp
// at 532d2c15c4. Each draw samples the same picture with its own seed.
func (s *turboSession) setMoments(moments []float32) error {
	h, w := s.height/zImageVAEStride, s.width/zImageVAEStride
	if checked.Length(moments, h, w, 2*zImageChannels) != nil || !checked.AllFinite32(moments) {
		return fmt.Errorf("Z-Image encoder: invalid moments for %dx%d", s.width, s.height)
	}
	planar := hostmath.Transpose2D(moments, h*w, 2*zImageChannels)
	s.mean, s.std = planar[:len(planar)/2], planar[len(planar)/2:]
	for i, logvar := range s.std {
		s.std[i] = float32(math.Exp(0.5 * float64(min(max(logvar, -30), 20))))
	}
	return nil
}

func (d *ZImageDenoiser) decode(ctx context.Context, vaePath string, width, height int, latent []float32) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	const stride = zImageVAEStride
	h, w := height/stride, width/stride
	if h <= 0 || w <= 0 || width%stride != 0 || height%stride != 0 || checked.Length(latent, zImageChannels, h, w) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("Z-Image decoder: invalid latent of length %d for %dx%d", len(latent), width, height)
	}
	if d.decoder == nil {
		decoder, err := loadFluxDecoder(vaePath, zImageVAE())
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
	input := hostmath.Transpose2D(latent, zImageChannels, len(latent)/zImageChannels)
	for i, x := range input {
		input[i] = x/zImageVAEScale + zImageVAEShift
	}
	return input
}
