package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"math"

	"overgo/internal/latentimage"
	"overgo/internal/media"
)

// Ref2VAReferenceClip is a 24 fps visual reference and optional paired
// soundtrack. Neither pins the beginning of the target or drives its speech.
type Ref2VAReferenceClip struct {
	Frames []image.Image
	Sound  *media.DecodedAudio
}

// DecodeRef2VAVideo samples at the model clock up to the shorter of the
// target and the condition export's 15 seconds. A zero target is an export.
func DecodeRef2VAVideo(ctx context.Context, raw []byte, frames int) (Ref2VAReferenceClip, error) {
	var clip Ref2VAReferenceClip
	p := Ref2VA()
	limit := 15 * p.FPS
	if frames != 0 {
		if frames < p.FrameOffset || (frames-p.FrameOffset)%p.FrameStep != 0 {
			return clip, errors.New("Ref2VA: expected frames on the model's grid")
		}
		limit = min(limit, frames)
	}
	// DecodeEncodedVideo samples GIFs by index, ignoring the 24 fps clock.
	if bytes.HasPrefix(raw, []byte("GIF8")) {
		return clip, errors.New("Ref2VA: GIF references cannot be sampled at 24 fps")
	}
	tooLarge := fmt.Errorf("Ref2VA: video exceeds %d pixels per side", p.MaxSide)
	if w, h, ok := media.MP4Dimensions(raw); ok && max(w, h) > p.MaxSide {
		return clip, tooLarge
	}
	decoded, err := media.DecodeEncodedVideo(ctx, raw, "", float64(p.FPS), limit)
	if err != nil {
		return clip, fmt.Errorf("Ref2VA: decode video: %w", err)
	}
	if len(decoded) < p.FrameOffset {
		return clip, fmt.Errorf("Ref2VA: expected at least %d reference video frames", p.FrameOffset)
	}
	size := decoded[0].Bounds().Size()
	if max(size.X, size.Y) > p.MaxSide {
		return clip, tooLarge
	}
	clip.Frames = decoded
	return clip, nil
}

// ComfyUI 892d255e7, nodes_minimax_h3.py adapt_canvas and MiniMaxH3Ref2VA.
// Round to the nearest 32, limiting the short side to 768 and area to
// 768x1344. A smaller input is rounded at its own resolution.
func ref2vaVideoCanvas(size image.Point) image.Point {
	const edge, maxPixels, multiple = 768, 768 * 1344, 32
	scale := min(float64(edge)/float64(min(size.X, size.Y)), math.Sqrt(maxPixels/(float64(size.X)*float64(size.Y))))
	round := func(side int) int { return max(multiple, int(math.RoundToEven(float64(side)*scale/multiple))*multiple) }
	canvas := image.Pt(round(size.X), round(size.Y))
	if size.X*size.Y < canvas.X*canvas.Y {
		scale = 1
		canvas = image.Pt(round(size.X), round(size.Y))
	}
	return canvas
}

// A reference ends on the last complete 5+17k boundary within the target.
// Vision and the VAE read the same resized frames, at 2 and 24 fps respectively.
func (v Ref2VAReferenceClip) prepare(ctx context.Context, limit int) ([]image.Image, latentimage.H3QwenVideo, error) {
	q := latentimage.H3QwenVideo{Audio: v.Sound != nil}
	n := min(len(v.Frames), limit)
	if n < fl2vaOverlap || v.Frames[0] == nil {
		return nil, q, errors.New("Ref2VA: expected at least five reference video frames")
	}
	size := v.Frames[0].Bounds().Size()
	if min(size.X, size.Y) <= 0 || max(size.X, size.Y) > Ref2VA().MaxSide {
		return nil, q, errors.New("Ref2VA: invalid video reference canvas")
	}
	canvas := ref2vaVideoCanvas(size)
	n -= (n - fl2vaOverlap) % fl2vaKeep
	frames := make([]image.Image, n)
	for i, frame := range v.Frames[:n] {
		if err := context.Cause(ctx); err != nil {
			return nil, q, err
		}
		if frame == nil || frame.Bounds().Size() != size {
			return nil, q, errors.New("Ref2VA: mismatched video reference frames")
		}
		resized, err := media.ResizeLikeComfyUI(frame, canvas.X, canvas.Y)
		if err != nil {
			return nil, q, err
		}
		frames[i] = resized
		if i%(refFPS/2) == 0 {
			q.Frames = append(q.Frames, resized)
		}
	}
	return frames, q, nil
}

func (v Ref2VAReferenceClip) encode(ctx context.Context, root string, limit int) (latentimage.H3AVVideoReference, latentimage.H3QwenVideo, error) {
	var ref latentimage.H3AVVideoReference
	frames, q, err := v.prepare(ctx, limit)
	if err != nil {
		return ref, q, err
	}
	v.Frames = frames
	ref, err = v.latents(ctx, root)
	return ref, q, err
}

// The ordinary reference and a return to a location have different clocks
// and framing. The same VAEs see their selected frames and waveform.
func (v Ref2VAReferenceClip) latents(ctx context.Context, root string) (ref latentimage.H3AVVideoReference, err error) {
	if v.Sound != nil {
		ref.Audio, _, err = EncodeRef2VAAudio(ctx, FL2VAAudioPath(root), *v.Sound)
		if err != nil {
			return ref, err
		}
	}
	if len(v.Frames) == 1 {
		size := v.Frames[0].Bounds().Size()
		pictures, err := latentimage.H3Ref2VAPictures(ctx, FL2VAVideoPath(root), latentimage.Request{Width: size.X, Height: size.Y}, v.Frames)
		if err != nil {
			return ref, err
		}
		pic := pictures[0]
		ref.Latent, ref.Frames, ref.Height, ref.Width = pic.Latent, 1, pic.Height, pic.Width
		return ref, nil
	}
	source, err := planarSource(v.Frames)
	if err != nil {
		return ref, err
	}
	latent, shape, err := latentimage.H3Ref2VAVideoDevice(ctx, FL2VAVideoPath(root), source.Pixels, source.Frames, source.Height, source.Width)
	if err != nil {
		return ref, err
	}
	ref.Latent, ref.Frames, ref.Height, ref.Width = latent, shape[1], shape[2], shape[3]
	return ref, nil
}
