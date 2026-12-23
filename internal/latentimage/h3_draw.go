package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"

	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
)

// DrawH3 follows MiniMaxH3ImageConditioning and BasicGuider for BookStudio stills.
// Keep the two encoders and the denoiser resident only during their own stage.
func DrawH3(ctx context.Context, files PackedFiles, r Request, pictures []image.Image) (out FlowDraw, err error) {
	return DrawH3WithVAE(ctx, files, r, pictures, H3VAEOptions{Tiled: true})
}

// DrawH3WithVAE selects the still codec independently of the denoiser.
func DrawH3WithVAE(ctx context.Context, files PackedFiles, r Request, pictures []image.Image, codec H3VAEOptions) (out FlowDraw, err error) {
	if r.Width <= 0 || r.Height <= 0 || r.Width > 4096 || r.Height > 4096 || r.Width%32 != 0 || r.Height%32 != 0 || r.Steps != h3Steps || r.Seed < 0 || len(pictures) > 6 {
		return out, errors.New("H3 expects 20 steps, nonnegative seed, at most six references and canvas sides in multiples of 32 up to 4096")
	}
	vision := make([]image.Image, len(pictures))
	refs := make([]h3Reference, len(pictures))
	for i, pic := range pictures {
		size := pic.Bounds().Size()
		short := min(size.X, size.Y)
		if short <= 0 {
			return out, errors.New("H3: empty reference")
		}
		resize := func(limit int) (image.Image, error) {
			scale := float64(min(max(short, 1024), limit)) / float64(short)
			side := func(n int) int { return int(math.RoundToEven(float64(n)*scale/32)) * 32 }
			w, h := side(size.X), side(size.Y)
			if max(w, h) > 4096 {
				return nil, errors.New("H3: scaled reference exceeds 4096 pixels per side")
			}
			return media.ResizeLikeComfyUI(pic, w, h)
		}
		vision[i], err = resize(1024)
		if err != nil {
			return out, err
		}
		vae := vision[i]
		if short > 1024 {
			vae, err = resize(2048)
			if err != nil {
				return out, err
			}
		}
		end := processmeasure.Stage(ctx, "encode references")
		z, err := h3Encode(ctx, files.VAE, vae, codec)
		end()
		if err != nil {
			return out, fmt.Errorf("H3 reference %d: %w", i, err)
		}
		refs[i] = h3Reference{z, vae.Bounds().Dx(), vae.Bounds().Dy()}
	}
	end := processmeasure.Stage(ctx, "encode prompt")
	ids, hidden, tags, err := h3Condition(ctx, files.TextEncoder, files.Tokenizer, r.Prompt, vision, h3Presentation{})
	end()
	if err != nil {
		return out, fmt.Errorf("H3 conditioning: %w", err)
	}
	out, err = h3Denoise(ctx, files.Transformer, hidden, tags, refs, r.Width, r.Height, r.Seed)
	if err != nil {
		return out, fmt.Errorf("H3 denoiser: %w", err)
	}
	out.Tokens = ids
	defer processmeasure.Stage(ctx, "decode")()
	pixels, err := codec.decode(ctx, files.VAE, out.Latent, r.Width, r.Height)
	if err != nil {
		return out, err
	}
	out.PNG, _, _, err = media.EncodeUnitRGBPNG(hostmath.Transpose2D(pixels, 3, r.Width*r.Height), r.Height, r.Width)
	return out, err
}
