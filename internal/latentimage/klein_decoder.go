package latentimage

import (
	"context"
	"fmt"
	"math"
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
	defer processmeasure.Stage(ctx, "PNG")()
	pixels := output[d.pixels].Data
	if d.signed {
		for i, x := range pixels {
			pixels[i] = (x + 1) * 0.5
		}
	}
	return fluxPNG(pixels, d.height, d.width)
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
		d.session.Seal()
	}
	return d.decoder.decode(ctx, hostmath.Transpose2D(latent, h*w, kleinChannels))
}

// fluxPNG rounds clamped unit samples as preprocessing_float_to_u8 does
// in stable-diffusion.cpp 532d2c15c4. Resolve half steps upward before
// the shared PNG writer applies its ties-to-even conversion.
func fluxPNG(pixels []float32, height, width int) ([]byte, error) {
	const peak = float32(^uint8(0))
	for i, v := range pixels {
		pixels[i] = float32(math.Floor(float64(v*peak+0.5))) / peak
	}
	pngBytes, _, _, err := media.EncodeUnitRGBPNG(pixels, height, width)
	return pngBytes, err
}

// loadFluxDecoder maps single-file FLUX weights to the spatial codec's
// Diffusers names. stable-diffusion.cpp 532d2c15c4 auto_encoder_kl.hpp
// numbers decoder levels from the pixel end and executes them in reverse.
func loadFluxDecoder(path string, cfg spatialVAEConfig) (*VAEDecoder, error) {
	src, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer src.Close()
	catalog, err := src.MaterializeF32(safetensors.F32Selection{Keep: func(name string) bool {
		return strings.HasPrefix(name, "decoder.") || name == "bn.running_mean" || name == "bn.running_var"
	}})
	if err != nil {
		return nil, err
	}
	cfg.Channels = []int{128, 256, 512, 512}
	cfg.Activation, cfg.Attention = "silu", true
	cfg.Layers, cfg.Output, cfg.Groups = 2, media.RGBChannels, 32
	names := []string{
		"decoder.post_quant_conv.", "post_quant_conv.",
		"decoder.mid.block_1.", "decoder.mid_block.resnets.0.",
		"decoder.mid.block_2.", "decoder.mid_block.resnets.1.",
		"decoder.mid.attn_1.norm.", "decoder.mid_block.attentions.0.group_norm.",
		"decoder.mid.attn_1.q.", "decoder.mid_block.attentions.0.to_q.",
		"decoder.mid.attn_1.k.", "decoder.mid_block.attentions.0.to_k.",
		"decoder.mid.attn_1.v.", "decoder.mid_block.attentions.0.to_v.",
		"decoder.mid.attn_1.proj_out.", "decoder.mid_block.attentions.0.to_out.0.",
		"nin_shortcut.", "conv_shortcut.",
		"decoder.norm_out.", "decoder.conv_norm_out.",
	}
	for i := range cfg.Channels {
		cfg.Blocks = append(cfg.Blocks, "UpDecoderBlock2D")
		from := fmt.Sprintf("decoder.up.%d.", len(cfg.Channels)-1-i)
		to := fmt.Sprintf("decoder.up_blocks.%d.", i)
		names = append(names, from+"block.", to+"resnets.", from+"upsample.", to+"upsamplers.0.")
	}
	rename := strings.NewReplacer(names...)
	weights := make(map[string][]float32, len(catalog.Values))
	for name, data := range catalog.Values {
		key := rename.Replace(name)
		if _, exists := weights[key]; exists {
			return nil, fmt.Errorf("FLUX decoder: duplicate binding %s", key)
		}
		weights[key] = data
	}
	if len(cfg.Patch) == 0 {
		return buildSpatialDecoderLayers(newSpatialCodecBuilder(weights, cfg.Groups), cfg, &VAEDecoder{})
	}
	return buildSpatialVAEDecoder(cfg, weights)
}
