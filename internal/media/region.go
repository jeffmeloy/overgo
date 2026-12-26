package media

import (
	"errors"
	"image"
	"image/draw"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

// CanvasExtension adds pixels around a still. The entire original stays protected.
type CanvasExtension struct {
	Left   int `json:"left,omitzero"`
	Top    int `json:"top,omitzero"`
	Right  int `json:"right,omitzero"`
	Bottom int `json:"bottom,omitzero"`
}

// Subimages can retain selected pixels outside the visible rows.
func hasSelection(mask *image.Alpha) bool {
	for y := range mask.Rect.Dy() {
		offset := y * mask.Stride
		if slices.ContainsFunc(mask.Pix[offset:offset+mask.Rect.Dx()], func(a byte) bool { return a != 0 }) {
			return true
		}
	}
	return false
}

// MaskedComposite asks for an aligned picture only after validating the selection.
// A reference editor sees the canvas, not a native inpainting mask. Composite
// at source resolution so resampling the reference cannot touch protected pixels.
func MaskedComposite(source image.Image, mask *image.Alpha, extend *CanvasExtension, generate func(image.Image) (image.Image, error)) (image.Image, error) {
	box := source.Bounds()
	canvas := box
	if extend != nil {
		e := *extend
		w, okW := checked.AddInt(box.Dx(), e.Left, e.Right)
		h, okH := checked.AddInt(box.Dy(), e.Top, e.Bottom)
		if mask != nil || e == (CanvasExtension{}) || min(e.Left, e.Top, e.Right, e.Bottom) < 0 || !okW || !okH {
			return nil, errors.New("extend at least one edge by a positive number of pixels and leave the source protected")
		}
		canvas = image.Rect(0, 0, w, h)
		box = box.Sub(box.Min).Add(image.Pt(e.Left, e.Top))
	} else if mask == nil || mask.Rect != box || !hasSelection(mask) {
		return nil, errors.New("select at least one pixel on the source canvas")
	}
	// Match the PNG decoder's precision. Copy straight alpha directly,
	// including RGB values behind completely transparent pixels.
	bytesPerPixel := 4
	switch source.(type) {
	case *image.NRGBA64, *image.RGBA64, *image.Gray16:
		bytesPerPixel = 8
	}
	if canvas.Empty() || canvas.Dx() > artifact.MaxContentBytes/bytesPerPixel/canvas.Dy() {
		return nil, errors.New("choose a canvas that fits in one decoded file")
	}
	var out draw.Image
	if bytesPerPixel == 8 {
		out = image.NewNRGBA64(canvas)
	} else {
		out = image.NewNRGBA(canvas)
	}
	if indexed, ok := source.(*image.Paletted); ok {
		// draw.Draw premultiplies palette entries, losing RGB at zero alpha.
		for y := range box.Dy() {
			for x := range box.Dx() {
				out.Set(box.Min.X+x, box.Min.Y+y, indexed.At(indexed.Rect.Min.X+x, indexed.Rect.Min.Y+y))
			}
		}
	} else {
		draw.Draw(out, box, source, source.Bounds().Min, draw.Src)
	}
	reference := source
	if extend != nil {
		reference = out
		mask = image.NewAlpha(canvas)
		draw.Draw(mask, canvas, image.Opaque, image.Point{}, draw.Src)
		draw.Draw(mask, box, image.Transparent, image.Point{}, draw.Src)
	}
	result, err := generate(reference)
	if err != nil {
		return nil, err
	}
	if result == nil || result.Bounds() != canvas {
		return nil, errors.New("the edited picture must have the requested canvas dimensions")
	}
	draw.DrawMask(out, canvas, result, canvas.Min, mask, canvas.Min, draw.Over)
	return out, nil
}
