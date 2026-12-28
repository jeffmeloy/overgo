package media

import (
	"errors"
	"fmt"
	"image"
	"image/draw"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

// CanvasExtension crops negative margins before extending positive ones.
type CanvasExtension struct {
	Left   int `json:"left,omitzero"`
	Top    int `json:"top,omitzero"`
	Right  int `json:"right,omitzero"`
	Bottom int `json:"bottom,omitzero"`
}

// Frame returns the retained source rectangle and the zero-based output canvas.
// Check negative margins before negation, including the smallest signed integer.
func (e CanvasExtension) Frame(source image.Rectangle) (image.Rectangle, image.Rectangle, error) {
	retained := source
	if source.Empty() || e == (CanvasExtension{}) || e.Left <= -source.Dx() || e.Right <= -source.Dx() || e.Top <= -source.Dy() || e.Bottom <= -source.Dy() {
		return image.Rectangle{}, image.Rectangle{}, errors.New("change an edge and keep at least one source pixel")
	}
	retained.Min = retained.Min.Sub(image.Pt(min(0, e.Left), min(0, e.Top)))
	retained.Max = retained.Max.Add(image.Pt(min(0, e.Right), min(0, e.Bottom)))
	w, okW := checked.AddInt(retained.Dx(), max(0, e.Left), max(0, e.Right))
	h, okH := checked.AddInt(retained.Dy(), max(0, e.Top), max(0, e.Bottom))
	if retained.Empty() || !okW || !okH || w > artifact.MaxContentBytes/4/h {
		return image.Rectangle{}, image.Rectangle{}, errors.New("keep a nonempty source area on a canvas that fits in one decoded file")
	}
	return retained, image.Rect(0, 0, w, h), nil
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

// SelectionBounds includes even faint pixels along feathered edges.
func SelectionBounds(mask *image.Alpha) image.Rectangle {
	var box image.Rectangle
	for y := mask.Rect.Min.Y; y < mask.Rect.Max.Y; y++ {
		start := mask.PixOffset(mask.Rect.Min.X, y)
		row := mask.Pix[start : start+mask.Rect.Dx()]
		left := slices.IndexFunc(row, func(a byte) bool { return a != 0 })
		if left < 0 {
			continue
		}
		right := len(row)
		for row[right-1] == 0 {
			right--
		}
		box = box.Union(image.Rect(mask.Rect.Min.X+left, y, mask.Rect.Min.X+right, y+1))
	}
	return box
}

// MaskedComposite asks for an aligned picture only after validating the selection.
// A reference editor sees the canvas, not a native inpainting mask. Composite
// at source resolution so resampling the reference cannot touch protected pixels.
func MaskedComposite(source image.Image, mask *image.Alpha, extend *CanvasExtension, generate func(image.Image) (image.Image, error)) (image.Image, error) {
	return MaskedCompositeAtDetail(source, mask, extend, 1, 1, generate)
}

// MaskedCompositeAtDetail gives the editor a source window at a whole
// magnification with sides rounded down to a multiple. Only the returned window is placed back on the source.
func MaskedCompositeAtDetail(source image.Image, mask *image.Alpha, extend *CanvasExtension, detail, multiple int, generate func(image.Image) (image.Image, error)) (image.Image, error) {
	if detail < 1 || multiple < 1 || extend != nil && (detail != 1 || multiple != 1) {
		return nil, errors.New("choose positive detail for a selection only")
	}
	box := source.Bounds()
	canvas := box
	origin := box.Min
	if extend != nil {
		if mask != nil {
			return nil, errors.New("frame the picture without a mask")
		}
		retained, framed, err := extend.Frame(box)
		if err != nil {
			return nil, err
		}
		origin = retained.Min
		canvas = framed
		box = retained.Sub(source.Bounds().Min).Add(image.Pt(extend.Left, extend.Top))
	} else if mask == nil || mask.Rect != box || !hasSelection(mask) {
		return nil, errors.New("select at least one pixel on the source canvas")
	}
	window := canvas
	if detail > 1 || multiple > 1 {
		subject := SelectionBounds(mask)
		limit := min(box.Dx()/subject.Dx(), box.Dy()/subject.Dy())
		if detail > limit {
			return nil, fmt.Errorf("choose Detail from 1 to %d to include the entire selection", limit)
		}
		size := box.Size().Div(detail).Div(multiple).Mul(multiple)
		if size.X < subject.Dx() || size.Y < subject.Dy() {
			return nil, fmt.Errorf("the selection does not fit a %d × %d window aligned to %d pixels", size.X, size.Y, multiple)
		}
		center := subject.Sub(box.Min)
		origin := center.Min.Add(center.Max).Sub(size).Div(2).Add(box.Min)
		origin.X = min(box.Max.X-size.X, max(box.Min.X, origin.X))
		origin.Y = min(box.Max.Y-size.Y, max(box.Min.Y, origin.Y))
		window = image.Rectangle{Min: origin, Max: origin.Add(size)}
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
	var out interface {
		draw.Image
		SubImage(image.Rectangle) image.Image
	}
	if bytesPerPixel == 8 {
		out = image.NewNRGBA64(canvas)
	} else {
		out = image.NewNRGBA(canvas)
	}
	if indexed, ok := source.(*image.Paletted); ok {
		// draw.Draw premultiplies palette entries, losing RGB at zero alpha.
		for y := range box.Dy() {
			for x := range box.Dx() {
				out.Set(box.Min.X+x, box.Min.Y+y, indexed.At(origin.X+x, origin.Y+y))
			}
		}
	} else {
		draw.Draw(out, box, source, origin, draw.Src)
	}
	reference := source
	if detail > 1 || multiple > 1 {
		reference = out.SubImage(window)
	}
	if extend != nil {
		if box == canvas {
			return out, nil
		}
		reference = out
		mask = image.NewAlpha(canvas)
		draw.Draw(mask, canvas, image.Opaque, image.Point{}, draw.Src)
		draw.Draw(mask, box, image.Transparent, image.Point{}, draw.Src)
	}
	result, err := generate(reference)
	if err != nil {
		return nil, err
	}
	if result == nil || result.Bounds().Size() != window.Size() || detail == 1 && multiple == 1 && result.Bounds() != canvas {
		return nil, errors.New("the edited picture must have the requested canvas dimensions")
	}
	draw.DrawMask(out, window, result, result.Bounds().Min, mask, window.Min, draw.Over)
	return out, nil
}
