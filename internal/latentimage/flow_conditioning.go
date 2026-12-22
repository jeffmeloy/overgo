package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// FlowInputs names the resolved image or FL2VA profile and its prepared pictures.
// The adapter comes from the recipe's file slot. Prompt text never selects weights.
type FlowInputs struct {
	Width, Height       int
	Still               *Profile
	RefImages           []image.Image
	InitImage, EndImage image.Image
	Video               interface {
		CheckClip(width, height, frames, fps int) error
		h3KeyframeTiler
	}
	Frames, FPS, Steps int
	Seed               int64
	LoRA               *FlowLoRA
}

// FlowLoRA binds a structured request to the admitted adapter bytes.
type FlowLoRA struct {
	Path       string
	File       artifact.ID
	Multiplier float32
	Verified   *safetensors.FileCheck `json:"-"`
}

// FlowConditioning keeps pictures in encoder order, including both H3 vision
// inputs. Each video index addresses the requested clip before temporal compression.
type FlowConditioning struct {
	Pictures  []image.Image
	Grids     []image.Point
	Keyframes []int
	Strength  float64
	Encode    func(context.Context) ([]float32, error)
	LoRA      func(tensor.WeightInputs) FlowProjections
}

// FlowProjections adds the turbo branches to one refiner or denoiser graph.
// Bind uploads only factors actually read by the compiled program.
type FlowProjections struct {
	Project func(string, *tensor.Tensor) (*tensor.Tensor, error)
	Bind    func(context.Context, *graphruntime.ResidentSession, ...*graphruntime.ResidentProgram) error
}

// BindFlowConditioning checks all slots before loading the encoder. Encode
// returns Klein rows, init moments or packed FL2VA keyframes respectively.
func BindFlowConditioning(files PackedFiles, r FlowInputs) (FlowConditioning, error) {
	var c FlowConditioning
	if r.Width <= 0 || r.Height <= 0 || (r.Still == nil) == (r.Video == nil) {
		return c, errors.New("flow: expected one profile and a positive canvas")
	}
	matches := func(pic image.Image) bool { return pic != nil && pic.Bounds().Size() == image.Pt(r.Width, r.Height) }
	if p := r.Still; p != nil {
		if r.EndImage != nil || r.LoRA != nil || r.Frames != 0 || r.FPS != 0 {
			return c, errors.New("flow: video slots on a still request")
		}
		var cfg spatialVAEConfig
		switch {
		case p.Packed != nil && p.Turbo == nil && r.InitImage == nil:
			grids, err := kleinGrids(r.Width, r.Height, r.RefImages)
			if err != nil {
				return c, err
			}
			c.Pictures, c.Grids, cfg = slices.Clone(r.RefImages), grids, p.Packed.Decoder
		case p.Turbo != nil && p.Packed == nil && len(r.RefImages) == 0:
			if r.InitImage != nil {
				if files.Tokenizer != "" || !matches(r.InitImage) {
					return c, errors.New("Z-Image: expected one init image matching the canvas")
				}
				c.Pictures, c.Strength = []image.Image{r.InitImage}, ZImageInitStrength
			}
			cfg = zImageVAE()
		default:
			return c, errors.New("flow: picture slots differ from still profile")
		}
		c.Encode = func(ctx context.Context) ([]float32, error) {
			return encodeFluxPictures(ctx, files.VAE, cfg, c.Pictures, c.Grids)
		}
		return c, nil
	}
	if err := r.Video.CheckClip(r.Width, r.Height, r.Frames, r.FPS); err != nil {
		return c, err
	}
	if len(r.RefImages) != 0 || r.Seed < 0 || r.Steps != 4 || r.LoRA == nil || r.LoRA.Multiplier != 1 {
		return c, errors.New("FL2VA: expected keyframe slots, a nonnegative seed and the four-step turbo adapter at unit strength")
	}
	for i, pic := range []image.Image{r.InitImage, r.EndImage} {
		if pic == nil {
			continue
		}
		if !matches(pic) {
			return FlowConditioning{}, errors.New("FL2VA: keyframe must match canvas")
		}
		c.Pictures = append(c.Pictures, pic)
		c.Keyframes = append(c.Keyframes, i*(r.Frames-1))
	}
	lora, err := bindH3Turbo(files.Transformer, *r.LoRA)
	if err != nil {
		return FlowConditioning{}, err
	}
	c.LoRA = lora
	c.Encode = func(ctx context.Context) ([]float32, error) {
		encoded, err := (H3VAEOptions{Tiled: true}).moments(ctx, files.VAE, c.Pictures, r.Video)
		if err != nil {
			return nil, err
		}
		var rows []float32
		for _, moments := range encoded {
			frame, err := h3Keyframe(moments, r.Width, r.Height, uint64(r.Seed))
			if err != nil {
				return nil, err
			}
			rows = append(rows, frame...)
		}
		return rows, nil
	}
	return c, nil
}

// h3Keyframe follows MiniMaxH3VideoVAE::encode and pipeline/video.cpp at
// 532d2c15. Only the mean is normalized. Each frame restarts planar Philox
// before DiT::patchify_3d places the four corners inside each channel.
func h3Keyframe(moments []float32, width, height int, seed uint64) ([]float32, error) {
	w, h := width/h3Stride, height/h3Stride
	if checked.Length(moments, 2*h3Channels, w, h) != nil {
		return nil, errors.New("FL2VA: invalid encoder moments")
	}
	z := moments[:len(moments)/2]
	if err := media.NormalizePlanarChannelsInto(z, z, h3VAEMean[:], h3VAEStd[:], h3Channels, h*w); err != nil {
		return nil, err
	}
	noise := moments[len(z):]
	sampling.FillPlanarNormalNoise(noise, seed)
	const t = float32(h3Augment)
	for i, v := range z {
		z[i] = v*t + noise[i]*(1-t)
	}
	if !checked.AllFinite32(z) {
		return nil, errors.New("FL2VA: nonfinite keyframe")
	}
	rows, _, _, err := media.PackPlanar(z, h3Channels, h, w, h3Patch, media.PatchChannelsFirst)
	return rows, err
}

// bindH3Turbo follows diffusion_engine.cpp's AUTO choice at 532d2c15.
// Q4_K stays quantized. Unlike ConvRot, it takes a separate low-rank
// product in every forward pass, including the two token-refiner blocks.
func bindH3Turbo(path string, lora FlowLoRA) (_ func(tensor.WeightInputs) FlowProjections, err error) {
	if lora.File.Kind() != artifact.KindFile {
		return nil, errors.New("FL2VA: missing adapter file identity")
	}
	a, err := openMediaAdapter(lora.Path, lora.File.String(), lora.Verified)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, a.release()) }()
	base, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, base.Close()) }()
	if len(a.source.Tensors) != 3*len(a.lowRank) || len(a.lowRank) != (h3Layers+2)*4 {
		return nil, errors.New("FL2VA: incomplete turbo adapter")
	}
	for site, patch := range a.lowRank {
		weight, ok := base.Tensor(site + ".weight")
		if !ok || weight.Type != dtype.Q4K || weight.Dimensions != 2 || weight.Shape[0] != patch.in || weight.Shape[1] != patch.out ||
			patch.split || patch.alpha == "" || patch.scale != 1 || a.source.Tensors[patch.down].DType != "BF16" || a.source.Tensors[patch.up].DType != "BF16" {
			return nil, fmt.Errorf("FL2VA: incompatible turbo pair at %s", site)
		}
	}
	return func(bind tensor.WeightInputs) FlowProjections {
		// Share immutable patch metadata. Each graph owns its file handle.
		adapter := *a
		bind.MatrixType = dtype.Q4K
		g := rotaryGraph{b: bind.Builder, bind: bind, storage: dtype.F32}
		inputs := make([]tensor.WeightBindings, 1)
		strength := g.use(rotaryOptions{adapters: []*mediaAdapter{&adapter}}, inputs)[0]
		g.adapters[0].inputs.MatrixType = dtype.BF16
		return FlowProjections{
			Project: func(site string, x *tensor.Tensor) (*tensor.Tensor, error) {
				patch, ok := a.lowRank[site]
				if !ok {
					return nil, fmt.Errorf("FL2VA: no turbo pair at %s", site)
				}
				y := g.linear(site, x, patch.in, patch.out, false)
				return y, g.b.Err()
			},
			Bind: func(ctx context.Context, s *graphruntime.ResidentSession, programs ...*graphruntime.ResidentProgram) (err error) {
				defer func() { err = errors.Join(err, adapter.release()) }()
				for _, p := range programs {
					if err := bindAdapterInputs(ctx, s, p, "FL2VA", &adapter, inputs[0]); err != nil {
						return err
					}
					if err := s.BindF32(ctx, p, adapter.content, strength, []float32{lora.Multiplier}); err != nil {
						return err
					}
				}
				return nil
			},
		}
	}, nil
}
