package latentimage

import (
	"context"
	"errors"
	"image"
	"image/draw"
	"math"

	"overgo/internal/media"
)

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// models/reference_image.py match mode. Pad extreme aspect ratios before
// area matching. Round the canvas to 32 and letterbox without stretching.
func realitaPortrait(pic image.Image, width, height int) (image.Image, error) {
	if pic == nil || pic.Bounds().Empty() || width <= 0 || height <= 0 || width%32 != 0 || height%32 != 0 ||
		max(width, height, pic.Bounds().Dx(), pic.Bounds().Dy()) > 4096 {
		return nil, errors.New("realita: invalid portrait or canvas")
	}
	center := func(pic image.Image, w, h int) image.Image {
		size := pic.Bounds().Size()
		if size == image.Pt(w, h) {
			return pic
		}
		canvas := image.NewNRGBA(image.Rect(0, 0, w, h))
		draw.Draw(canvas, canvas.Bounds(), image.Black, image.Point{}, draw.Src)
		offset := image.Pt((w-size.X)/2, (h-size.Y)/2)
		draw.Draw(canvas, image.Rectangle{Min: offset, Max: offset.Add(size)}, pic, pic.Bounds().Min, draw.Src)
		return canvas
	}
	size := pic.Bounds().Size()
	pic = center(pic, max(size.X, (size.Y+3)/4), max(size.Y, (size.X+3)/4))
	size = pic.Bounds().Size()
	w, h := h3MatchSize(size, width, height)
	w, h = max(w, (h+127)/128*32), max(h, (w+127)/128*32)
	scale := min(float64(w)/float64(size.X), float64(h)/float64(size.Y))
	side := func(n int) int { return max(1, int(math.RoundToEven(float64(n)*scale))) }
	resized, err := media.ResizeLikeComfyUI(pic, side(size.X), side(size.Y))
	if err != nil {
		return nil, err
	}
	return center(resized, w, h), nil
}

// ConditionRealita encodes the same prepared portrait through both the
// vision tower and untiled H3 VAE. Motion is an independent text-only
// Qwen3-VL sequence. Neither prompt contains an audio reference label.
func ConditionRealita(ctx context.Context, files PackedFiles, req Request, portrait image.Image, motion string, budget uint64) (H3AVRequest, []float32, []int32, error) {
	var r H3AVRequest
	if err := context.Cause(ctx); err != nil {
		return r, nil, nil, err
	}
	pic, err := realitaPortrait(portrait, req.Width, req.Height)
	if err != nil {
		return r, nil, nil, err
	}
	pics := []image.Image{pic}
	format := h3Presentation{ref2va: true, realita: true}
	_, r.Hidden, r.Tags, err = h3Condition(ctx, files.TextEncoder, files.Tokenizer, req.Prompt, pics, format)
	if err != nil {
		return r, nil, nil, err
	}
	_, hidden, tags, err := h3Condition(ctx, files.TextEncoder, files.Tokenizer, motion, nil, format)
	if err != nil {
		return r, nil, nil, err
	}
	moments, err := (H3VAEOptions{BudgetBytes: budget}).moments(ctx, files.VAE, pics, nil)
	if err != nil {
		return r, nil, nil, err
	}
	z, err := h3Posterior(moments[0], true)
	if err != nil {
		return r, nil, nil, err
	}
	r.Pictures = []H3AVReference{{Latent: z, Width: pic.Bounds().Dx() / h3VAEStride, Height: pic.Bounds().Dy() / h3VAEStride}}
	r.Width, r.Height, r.Seed = req.Width/h3VAEStride, req.Height/h3VAEStride, req.Seed
	return r, hidden, tags, nil
}
