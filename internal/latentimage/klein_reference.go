package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
)

// kleinGrids follows the flux2 preset in stable-diffusion.cpp 532d2c15c4
// pipeline/image.cpp. Each reference keeps its own aspect ratio.
func kleinGrids(width, height int, pictures []image.Image) ([]image.Point, error) {
	if len(pictures) == 0 {
		return nil, nil
	}
	if len(pictures) > 4 || width <= 0 || height <= 0 || width > 4096 || height > 4096 {
		return nil, errors.New("klein: expected one to four references on a valid canvas")
	}
	area := float64(min(1024*1024, width*height))
	var grids []image.Point
	for i, pic := range pictures {
		if pic == nil || pic.Bounds().Empty() {
			return nil, errors.New("klein: missing reference image")
		}
		size := pic.Bounds().Size()
		if i == 0 && size != image.Pt(width, height) {
			return nil, errors.New("klein: canvas must match first reference")
		}
		w := math.Sqrt(area * float64(size.X) / float64(size.Y))
		h := w * float64(size.Y) / float64(size.X)
		grids = append(grids, image.Pt(int(math.Round(w/kleinStride)), int(math.Round(h/kleinStride))))
	}
	return grids, nil
}

func encodeKleinReferences(ctx context.Context, vaePath string, pictures []image.Image, grids []image.Point) (rows []float32, err error) {
	if len(pictures) == 0 {
		return nil, nil
	}
	defer processmeasure.Stage(ctx, "encode references")()
	encoder, err := loadKleinReferenceEncoder(vaePath)
	if err != nil {
		return nil, err
	}
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, session.Close(ctx)) }()
	bound := make(map[image.Point]*PictureEncoder)
	for i, picture := range pictures {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		size := grids[i].Mul(kleinStride)
		if bound[size] == nil {
			// Binding drops the encoder's host weights. Keep the source
			// for distinct grids and reuse a program for equal extents.
			copyEncoder := *encoder
			bound[size], err = bindPictureEncoder(ctx, session, &copyEncoder, size.Y, size.X)
			if err != nil {
				return nil, err
			}
		}
		pixels, err := kleinReferencePixels(picture, size)
		if err != nil {
			return nil, err
		}
		e := bound[size]
		mean, err := e.mean(ctx, pixels)
		if err != nil {
			return nil, err
		}
		packed, err := kleinReferenceLatent(encoder, mean, e.graph.H, e.graph.W)
		if err != nil {
			return nil, err
		}
		rows = append(rows, packed...)
	}
	return rows, nil
}

// kleinReferencePixels drops alpha and preserves the two float32 stages of
// sd_image_to_tensor and scale_tensor_to_minus1_1 in stable-diffusion.cpp 532d2c15c4.
func kleinReferencePixels(picture image.Image, size image.Point) ([]float32, error) {
	if picture == nil || picture.Bounds().Empty() {
		return nil, errors.New("klein reference: missing image")
	}
	b := picture.Bounds()
	w, h := size.X, size.Y
	plane, ok := checked.MulInt(w, h)
	// The first residual block holds 128 values per pixel, indexed by uint32.
	if !ok || w <= 0 || h <= 0 || w%kleinStride != 0 || h%kleinStride != 0 || plane > math.MaxUint32/128 {
		return nil, fmt.Errorf("klein reference: invalid image size %dx%d", w, h)
	}
	pixels := make([]float32, plane*media.RGBChannels)
	for y := range h {
		for x := range w {
			// ops::interpolate defaults to floor-indexed nearest neighbor.
			p := color.NRGBAModel.Convert(picture.At(b.Min.X+x*b.Dx()/w, b.Min.Y+y*b.Dy()/h)).(color.NRGBA)
			i := (y*w + x) * media.RGBChannels
			pixels[i] = media.U8ToUnitF32(p.R)*2 - 1
			pixels[i+1] = media.U8ToUnitF32(p.G)*2 - 1
			pixels[i+2] = media.U8ToUnitF32(p.B)*2 - 1
		}
	}
	return pixels, nil
}

// loadKleinReferenceEncoder maps the single-file VAE to the spatial encoder graph.
func loadKleinReferenceEncoder(path string) (*VAEEncoder, error) {
	src, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer src.Close()
	catalog, err := src.MaterializeF32(safetensors.F32Selection{Keep: func(name string) bool {
		return strings.HasPrefix(name, "encoder.") || name == "bn.running_mean" || name == "bn.running_var"
	}})
	if err != nil {
		return nil, err
	}
	cfg := spatialVAEConfig{
		ClassName: "AutoencoderKLFlux2", Activation: "silu", EncoderChannels: []int{128, 256, 512, 512},
		Layers: 2, Latent: 32, InChannels: media.RGBChannels, Groups: 32, Patch: []int{2, 2},
		BatchEpsilon: 1e-4, QuantConv: true, Attention: true,
	}
	names := []string{
		"encoder.quant_conv.", "quant_conv.",
		"encoder.mid.block_1.", "encoder.mid_block.resnets.0.",
		"encoder.mid.block_2.", "encoder.mid_block.resnets.1.",
		"encoder.mid.attn_1.norm.", "encoder.mid_block.attentions.0.group_norm.",
		"encoder.mid.attn_1.q.", "encoder.mid_block.attentions.0.to_q.",
		"encoder.mid.attn_1.k.", "encoder.mid_block.attentions.0.to_k.",
		"encoder.mid.attn_1.v.", "encoder.mid_block.attentions.0.to_v.",
		"encoder.mid.attn_1.proj_out.", "encoder.mid_block.attentions.0.to_out.0.",
		"nin_shortcut.", "conv_shortcut.",
		"encoder.norm_out.", "encoder.conv_norm_out.",
	}
	for i := range cfg.EncoderChannels {
		cfg.DownBlocks = append(cfg.DownBlocks, "DownEncoderBlock2D")
		from := fmt.Sprintf("encoder.down.%d.", i)
		to := fmt.Sprintf("encoder.down_blocks.%d.", i)
		names = append(names, from+"block.", to+"resnets.", from+"downsample.", to+"downsamplers.0.")
	}
	rename := strings.NewReplacer(names...)
	weights := make(map[string][]float32, len(catalog.Values))
	for name, data := range catalog.Values {
		key := rename.Replace(name)
		if _, exists := weights[key]; exists {
			return nil, fmt.Errorf("klein reference: duplicate binding %s", key)
		}
		weights[key] = data
	}
	return buildSpatialVAEEncoder(cfg, weights)
}

// kleinReferenceLatent packs only the mean half of quant_conv, without sampling.
// In stable-diffusion.cpp 532d2c15c4 auto_encoder_kl.hpp, get_latents_mean_std
// uses the FLUX.2 checkpoint's means and standard deviations at four decimal
// places. The scale factor is one and division takes place in float32.
func kleinReferenceLatent(e *VAEEncoder, mean []float32, h, w int) ([]float32, error) {
	packed, _, _, err := e.packedMean(mean, h, w)
	if err != nil {
		return nil, err
	}
	round := func(v float64) float32 { return float32(math.RoundToEven(v*1e4) / 1e4) }
	var center, std [kleinChannels]float32
	for i := range center {
		if e.latentVariance[i] < 0 {
			return nil, fmt.Errorf("klein reference: negative variance at channel %d", i)
		}
		center[i] = round(float64(e.latentMean[i]))
		std[i] = round(math.Sqrt(float64(e.latentVariance[i]) + float64(e.batchEpsilon)))
	}
	for i, value := range packed {
		channel := i % kleinChannels
		packed[i] = (value - center[channel]) / std[channel]
	}
	if !checked.AllFinite32(packed) {
		return nil, errors.New("klein reference: nonfinite latent")
	}
	return packed, nil
}
