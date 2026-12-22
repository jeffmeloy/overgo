package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// KleinDecode renders a PNG from the transformer's token-major packed latent.
func KleinDecode(ctx context.Context, vaePath string, width, height int, latent []float32) (pngBytes []byte, err error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	const stride, features = 16, 128
	h, w := height/stride, width/stride
	if width%stride != 0 || height%stride != 0 || checked.Length(latent, h, w, features) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("FLUX.2 Klein decoder: invalid packed latent of length %d for %dx%d", len(latent), width, height)
	}
	decoder, err := loadKleinDecoder(vaePath)
	if err != nil {
		return nil, err
	}
	p, err := CompileVAEProgram(decoder, h, w, dtype.F32)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	session, err := graphruntime.NewResidentSession(tensor.FirstOffset)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, session.Close(ctx)) }()
	static := make(map[*tensor.Tensor][]float32, len(p.feeds))
	for _, feed := range p.feeds {
		static[feed.node] = feed.data
	}
	program, err := compileResidentStatic(ctx, session, "Klein decoder", static, nil, p.pixels)
	if err != nil {
		return nil, err
	}
	// The spatial VAE takes one plane per packed channel, then applies
	// the checkpoint batch statistics before unpacking each 2x2 patch.
	planar := hostmath.Transpose2D(latent, h*w, features)
	output, err := session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{
		p.Latent: {Shape: p.Latent.Shape, Data: planar},
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return kleinPNG(output[p.pixels].Data, height, width)
}

// kleinPNG rounds clamped unit samples as preprocessing_float_to_u8 does
// in stable-diffusion.cpp 532d2c15c4. Resolve half steps upward before
// the shared PNG writer applies its ties-to-even conversion.
func kleinPNG(pixels []float32, height, width int) ([]byte, error) {
	const peak = float32(^uint8(0))
	for i, v := range pixels {
		pixels[i] = float32(math.Floor(float64(v*peak+0.5))) / peak
	}
	pngBytes, _, _, err := media.EncodeUnitRGBPNG(pixels, height, width)
	return pngBytes, err
}

// loadKleinDecoder maps the single-file FLUX.2 checkpoint to the spatial
// codec's Diffusers names. stable-diffusion.cpp 532d2c15c4 auto_encoder_kl.hpp
// numbers decoder levels from the pixel end and executes them in reverse.
func loadKleinDecoder(path string) (*VAEDecoder, error) {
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
	cfg := spatialVAEConfig{
		ClassName: "AutoencoderKLFlux2", Activation: "silu", Channels: []int{128, 256, 512, 512},
		Layers: 2, Latent: 32, Output: media.RGBChannels, Groups: 32, Patch: []int{2, 2},
		BatchEpsilon: 1e-4, PostQuant: true, Attention: true,
	}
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
			return nil, fmt.Errorf("FLUX.2 Klein decoder: duplicate binding %s", key)
		}
		weights[key] = data
	}
	return buildSpatialVAEDecoder(cfg, weights)
}
