package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/graphruntime"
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

type fluxMoments struct{ mean, std []float32 }

// setMoments caches the planar Gaussian parameters of auto_encoder_kl.hpp
// at 532d2c15c4. Each draw samples the same picture with its own seed.
func (s *fluxMoments) setMoments(moments []float32, width, height int) error {
	h, w := height/zImageVAEStride, width/zImageVAEStride
	if checked.Length(moments, h, w, 2*zImageChannels) != nil || !checked.AllFinite32(moments) {
		return fmt.Errorf("FLUX.1 encoder: invalid moments for %dx%d", width, height)
	}
	planar := hostmath.Transpose2D(moments, h*w, 2*zImageChannels)
	s.mean, s.std = planar[:len(planar)/2], planar[len(planar)/2:]
	for i, logvar := range s.std {
		s.std[i] = float32(math.Exp(0.5 * float64(min(max(logvar, -30), 20))))
	}
	return nil
}

func (d *ZImageDenoiser) decode(ctx context.Context, vaePath string, width, height int, latent []float32) ([]byte, error) {
	if d.keep {
		if err := errors.Join(d.blocks.Park(), d.session.ReleaseStageMemory(ctx)); err != nil {
			return nil, err
		}
		pixels, err := decodeFlux1(ctx, d.session, &d.decoder, vaePath, width, height, latent)
		if !driver.IsOutOfMemory(err) {
			return pixels, err
		}
		// When the decoder needs the fixed refiners' space too, return
		// to the single-draw placement and retry only the decode.
		d.keep = false
		if d.decoder != nil {
			if err := d.session.Release(ctx, d.decoder.program); err != nil {
				return nil, err
			}
			d.decoder = nil
		}
	}
	if d.blocks != nil && d.decoder == nil {
		if err := errors.Join(d.blocks.Close(), d.session.Release(ctx, d.refine, d.layer, d.program), d.session.ReleaseStageMemory(ctx)); err != nil {
			return nil, err
		}
	}
	return decodeFlux1(ctx, d.session, &d.decoder, vaePath, width, height, latent)
}

func decodeFlux1(ctx context.Context, session *graphruntime.ResidentSession, cached **residentSpatialDecoder, vaePath string, width, height int, latent []float32) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	const stride = zImageVAEStride
	h, w := height/stride, width/stride
	if h <= 0 || w <= 0 || width%stride != 0 || height%stride != 0 || checked.Length(latent, zImageChannels, h, w) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("FLUX.1 decoder: invalid latent of length %d for %dx%d", len(latent), width, height)
	}
	if *cached == nil {
		decoder, err := loadFluxDecoder(vaePath, zImageVAE())
		if err != nil {
			return nil, err
		}
		*cached, err = bindSpatialDecoder(ctx, session, decoder, h, w)
		if err != nil {
			return nil, err
		}
	}
	return (*cached).decode(ctx, zImageDecoderInput(latent))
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
