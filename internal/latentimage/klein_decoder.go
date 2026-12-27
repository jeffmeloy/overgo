package latentimage

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// residentSpatialDecoder binds the static VAE inputs once for a fixed latent grid.
type residentSpatialDecoder struct {
	session        *graphruntime.ResidentSession
	program        *graphruntime.ResidentProgram
	latent, pixels *tensor.Tensor
	height, width  int
	signed         bool
}

func bindSpatialDecoder(ctx context.Context, session *graphruntime.ResidentSession, decoder *VAEDecoder, h, w int) (*residentSpatialDecoder, error) {
	p, err := CompileVAEProgram(decoder, h, w, dtype.F32)
	if err != nil {
		return nil, err
	}
	static := make(map[*tensor.Tensor][]float32, len(p.feeds))
	for _, feed := range p.feeds {
		static[feed.node] = feed.data
	}
	pixels := p.pixels
	if pixels == nil {
		pixels = p.Output
	}
	program, err := compileResidentStatic(ctx, session, "spatial decoder", static, nil, pixels)
	if err != nil {
		return nil, err
	}
	return &residentSpatialDecoder{session: session, program: program, latent: p.Latent, pixels: pixels, signed: p.pixels == nil, height: p.OutH, width: p.OutW}, nil
}

func (d *residentSpatialDecoder) decode(ctx context.Context, planar []float32) ([]byte, error) {
	pixels, err := d.decodePixels(ctx, planar)
	if err != nil {
		return nil, err
	}
	defer processmeasure.Stage(ctx, "PNG")()
	return fluxPNG(pixels, d.height, d.width)
}

func (d *residentSpatialDecoder) decodePixels(ctx context.Context, planar []float32) ([]float32, error) {
	end := processmeasure.Stage(ctx, "VAE")
	output, err := d.session.Execute(ctx, d.program, map[*tensor.Tensor]reference.Value{
		d.latent: {Shape: d.latent.Shape, Data: planar},
	})
	end()
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	pixels := output[d.pixels].Data
	if d.signed {
		for i, x := range pixels {
			pixels[i] = (x + 1) * 0.5
		}
	}
	return pixels, nil
}

func (d *KleinDenoiser) decode(ctx context.Context, latent []float32) ([]byte, error) {
	h, w := d.height/kleinStride, d.width/kleinStride
	if checked.Length(latent, h, w, kleinChannels) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("FLUX.2 Klein decoder: invalid packed latent of length %d for %dx%d", len(latent), d.width, d.height)
	}
	if d.decoder == nil {
		defer processmeasure.Stage(ctx, "load decoder")()
		decoder, err := loadFluxDecoder(d.files.VAE, d.profile.Packed.Decoder)
		if err != nil {
			return nil, err
		}
		d.decoder, err = bindSpatialDecoder(ctx, d.session, decoder, h, w)
		if err != nil {
			return nil, err
		}
	}
	return d.decoder.decode(ctx, hostmath.Transpose2D(latent, h*w, kleinChannels))
}

// fluxPNG rounds clamped unit samples as preprocessing_float_to_u8 does
// in stable-diffusion.cpp 532d2c15c4. Truncating after the half step
// gives the final byte without converting it back to a unit float.
func fluxPNG(pixels []float32, height, width int) ([]byte, error) {
	const peak = float32(^uint8(0))
	rows := make([]byte, len(pixels))
	for i, v := range pixels {
		scaled := v*peak + 0.5
		if !checked.Finite32(scaled) {
			return nil, errors.New("media: normalized RGB output is not finite")
		}
		rows[i] = byte(min(max(scaled, 0), peak))
	}
	return media.EncodeOwnedRGB8PNG(rows, height, width)
}

// fluxVAEWeights maps one side of a single-file FLUX VAE to Diffusers names.
func fluxVAEWeights(path, side string, names []string) (map[string][]float32, error) {
	src, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer src.Close()
	catalog, err := src.MaterializeF32(safetensors.F32Selection{Keep: func(name string) bool {
		return strings.HasPrefix(name, side+".") || name == "bn.running_mean" || name == "bn.running_var"
	}})
	if err != nil {
		return nil, err
	}
	names = append(names,
		".mid.block_1.", ".mid_block.resnets.0.",
		".mid.block_2.", ".mid_block.resnets.1.",
		".mid.attn_1.norm.", ".mid_block.attentions.0.group_norm.",
		".mid.attn_1.q.", ".mid_block.attentions.0.to_q.",
		".mid.attn_1.k.", ".mid_block.attentions.0.to_k.",
		".mid.attn_1.v.", ".mid_block.attentions.0.to_v.",
		".mid.attn_1.proj_out.", ".mid_block.attentions.0.to_out.0.",
		"nin_shortcut.", "conv_shortcut.",
		".norm_out.", ".conv_norm_out.",
	)
	rename := strings.NewReplacer(names...)
	weights := make(map[string][]float32, len(catalog.Values))
	for name, data := range catalog.Values {
		key := rename.Replace(name)
		if _, exists := weights[key]; exists {
			return nil, fmt.Errorf("FLUX %s: duplicate binding %s", side, key)
		}
		weights[key] = data
	}
	return weights, nil
}

// loadFluxDecoder reverses the pixel-first levels of stable-diffusion.cpp
// 532d2c15c4 auto_encoder_kl.hpp for the spatial decoder.
func loadFluxDecoder(path string, cfg spatialVAEConfig) (*VAEDecoder, error) {
	names := []string{"decoder.post_quant_conv.", "post_quant_conv."}
	for i := range cfg.Channels {
		from := fmt.Sprintf("decoder.up.%d.", len(cfg.Channels)-1-i)
		to := fmt.Sprintf("decoder.up_blocks.%d.", i)
		names = append(names, from+"block.", to+"resnets.", from+"upsample.", to+"upsamplers.0.")
	}
	weights, err := fluxVAEWeights(path, "decoder", names)
	if err != nil {
		return nil, err
	}
	if len(cfg.Patch) == 0 {
		return buildSpatialDecoderLayers(newSpatialCodecBuilder(weights, cfg.Groups), cfg, &VAEDecoder{})
	}
	return buildSpatialVAEDecoder(cfg, weights)
}
