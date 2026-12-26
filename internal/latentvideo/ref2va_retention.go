package latentvideo

import (
	"context"
	"errors"

	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/quant"
)

func encodeLocationReference(ctx context.Context, root string, raw []byte) (*latentimage.H3AVVideoReference, error) {
	clip, err := decodeLocationReference(ctx, raw)
	if err != nil {
		return nil, err
	}
	if clip.Sound == nil {
		return nil, errors.New("Ref2VA: location reference requires the take's soundtrack")
	}
	ref, err := clip.latents(ctx, root)
	if err != nil {
		return nil, err
	}
	if err := retainLocation(ref.Latent, ref.Height, ref.Width, true); err != nil {
		return nil, err
	}
	if err := retainLocation(ref.Audio, 1, len(ref.Audio)/(audioChannels*audioStreams), false); err != nil {
		return nil, err
	}
	return &ref, context.Cause(ctx)
}

// MiniMaxH3Mod 54f93eb, core.py ref_block and _blur_latent, with v14's
// constant retention. Pool each video plane separately, never across time.
// For audio the plane is one row of one stereo channel. The node stores
// video in half precision and rounds both products before adding them.
func retainLocation(data []float32, h, w int, half bool) error {
	const factor, keep = 8, 0.85
	round := func(x float32) float32 {
		if half {
			return quant.Float16ToFloat32(quant.Float32ToFloat16(x))
		}
		return x
	}
	ph, pw := max(1, h/factor), max(1, w/factor)
	pooled := make([]float32, ph*pw)
	for len(data) > 0 {
		plane := data[:h*w]
		data = data[h*w:]
		for y := range ph {
			top, bottom := y*h/ph, ((y+1)*h+ph-1)/ph
			for x := range pw {
				left, right := x*w/pw, ((x+1)*w+pw-1)/pw
				var sum float32
				for row := top; row < bottom; row++ {
					for _, v := range plane[row*w+left : row*w+right] {
						sum += round(v)
					}
				}
				pooled[y*pw+x] = sum / float32(bottom-top) / float32(right-left)
			}
		}
		blur, err := media.BilinearLikeComfyUI(pooled, ph, pw, 1, h, w)
		if err != nil {
			return err
		}
		for i, v := range plane {
			plane[i] = round(round(keep*round(v)) + round((1-keep)*round(blur[i])))
		}
	}
	return nil
}
