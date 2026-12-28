package media

import (
	"image"
	"image/color"
	"image/draw"
	"math"
	"testing"

	"overgo/internal/testcheck"
)

func TestMaskedCompositePlacesTheDetailWindow(t *testing.T) {
	t.Parallel()
	src := image.NewNRGBA64(image.Rect(0, 0, 17, 13))
	for i := range src.Pix {
		src.Pix[i] = byte(i)
	}
	for _, c := range []struct {
		selection image.Rectangle
		detail    int
		want      image.Rectangle
	}{
		{image.Rect(7, 6, 9, 8), 1, src.Rect},
		{image.Rect(7, 6, 9, 8), 2, image.Rect(4, 4, 12, 10)},
		{image.Rect(0, 0, 3, 2), 3, image.Rect(0, 0, 5, 4)},
		{image.Rect(14, 10, 17, 13), 4, image.Rect(13, 10, 17, 13)},
	} {
		mask := image.NewAlpha(src.Rect)
		draw.Draw(mask, c.selection, image.Opaque, image.Point{}, draw.Src)
		// The edge of a feather contributes to the crop even at alpha 1.
		mask.SetAlpha(c.selection.Min.X, c.selection.Min.Y, color.Alpha{A: 1})
		got := testcheck.Must(MaskedCompositeAtDetail(src, mask, nil, c.detail, 1, func(reference image.Image) (image.Image, error) {
			if reference.Bounds() != c.want || reference.At(c.want.Min.X, c.want.Min.Y) != src.At(c.want.Min.X, c.want.Min.Y) {
				t.Fatalf("detail %d at %v saw %v, want %v", c.detail, c.selection, reference.Bounds(), c.want)
			}
			patch := image.NewRGBA(c.want.Sub(c.want.Min))
			draw.Draw(patch, patch.Rect, image.White, image.Point{}, draw.Src)
			patch.SetRGBA(c.selection.Max.X-1-c.want.Min.X, c.selection.Max.Y-1-c.want.Min.Y, color.RGBA{G: 255, A: 255})
			return patch, nil
		}))(t)
		for y := range src.Rect.Dy() {
			for x := range src.Rect.Dx() {
				if mask.AlphaAt(x, y).A == 0 && got.At(x, y) != src.At(x, y) {
					t.Fatalf("detail %d touched protected pixel %d,%d", c.detail, x, y)
				}
			}
		}
		if got.At(c.selection.Max.X-1, c.selection.Max.Y-1) != (color.NRGBA64{G: 65535, A: 65535}) {
			t.Fatal("window was not placed back over the selection")
		}
	}
	mask := image.NewAlpha(src.Rect)
	mask.SetAlpha(1, 2, color.Alpha{A: 255})
	mask.SetAlpha(9, 2, color.Alpha{A: 1})
	for _, detail := range []int{-1, 0, 2} {
		if _, err := MaskedCompositeAtDetail(src, mask, nil, detail, 1, func(image.Image) (image.Image, error) {
			t.Fatal("invalid window reached the editor")
			return nil, nil
		}); err == nil {
			t.Fatalf("accepted detail %d", detail)
		}
	}
}

func TestRegionChangeInsideAndOutsideTheMask(t *testing.T) {
	t.Parallel()
	frame := image.Rect(4, 5, 9, 7)
	src := image.NewNRGBA64(frame)
	dst := image.NewNRGBA64(frame)
	mask := image.NewAlpha(image.Rect(0, 0, 10, 8)).SubImage(frame).(*image.Alpha)
	draw.Draw(mask, frame, image.Opaque, image.Point{}, draw.Src)
	mask.SetAlpha(5, 5, color.Alpha{A: 1})
	dst.SetNRGBA64(5, 5, color.NRGBA64{R: 1})
	dst.SetNRGBA64(7, 6, color.NRGBA64{A: 1})
	mask.SetAlpha(4, 5, color.Alpha{})
	mask.SetAlpha(8, 5, color.Alpha{})
	src.SetNRGBA64(4, 5, color.NRGBA64{B: 514, A: 65535})
	dst.SetNRGBA64(8, 5, color.NRGBA64{R: 1028, A: 65535})
	got := testcheck.Must(RegionChange(src, dst, mask))(t)
	if got.Changed != 2 || got.Box != image.Rect(5, 5, 8, 7) || got.Protected != 2 ||
		got.Mean != [4]float64{2, 0, -1, 0} || got.Deviation != [4]float64{2, 0, 1, 255} {
		t.Fatalf("unexpected changes %+v", got)
	}
	draw.Draw(mask, frame, image.Opaque, image.Point{}, draw.Src)
	narrow := image.NewNRGBA(frame)
	narrow.SetNRGBA(4, 5, color.NRGBA{B: 2, A: 255})
	if got := testcheck.Must(RegionChange(src, narrow, mask))(t); got != (RegionStats{}) {
		t.Fatalf("same samples at different depths: %+v", got)
	}
	if _, err := RegionChange(src, dst, image.NewAlpha(frame.Sub(frame.Min))); err == nil {
		t.Fatal("accepted a displaced mask")
	}
}

func TestDifferenceMaskAboveResizeControl(t *testing.T) {
	t.Parallel()
	source := image.NewNRGBA(image.Rect(0, 0, 8, 4))
	picture := image.NewNRGBA(source.Rect)
	for y := range 4 {
		for x := range 8 {
			v := uint8(100 + 10*(x%2))
			source.SetNRGBA(x, y, color.NRGBA{v, 60, 90, 255})
			picture.SetNRGBA(x, y, color.NRGBA{v + 18, 42, 94, 255})
		}
	}
	picture.SetNRGBA(7, 3, color.NRGBA{128, 42, 154, 255})
	guide := image.Pt(4, 2)
	mask, limit, err := DifferenceMask(source, picture, guide, nil)
	testcheck.NoError(t, err)
	if limit <= 0 || limit >= 18 || mask.GrayAt(7, 3).Y != 255 {
		t.Fatalf("resize floor %g lost the local change", limit)
	}
	for _, a := range mask.Pix[:31] {
		if a != 0 {
			t.Fatal("selected a global color shift")
		}
	}
	control := ResizeBicubic(ResizeBicubic(source, 4, 2), 8, 4)
	mask, _, err = DifferenceMask(source, control, guide, nil)
	testcheck.NoError(t, err)
	for _, a := range mask.Pix {
		if a != 0 {
			t.Fatal("selected a resize artifact")
		}
	}
	limit = 60
	mask, _, err = DifferenceMask(source, picture, guide, &limit)
	testcheck.NoError(t, err)
	if mask.GrayAt(7, 3).Y != 0 {
		t.Fatal("threshold must be strictly exceeded")
	}
}

func TestCanvasFrameCropsAndExtendsWithoutResampling(t *testing.T) {
	t.Parallel()
	source := image.NewNRGBA64(image.Rect(3, 2, 11, 8))
	for i := range source.Pix {
		source.Pix[i] = byte(i * 29)
	}
	source.SetNRGBA64(5, 3, color.NRGBA64{R: 49151, B: 157})
	crop := CanvasExtension{Left: -2, Top: -1, Right: -1, Bottom: -2}
	pic := testcheck.Must(MaskedComposite(source, nil, &crop, nil))(t)
	if pic.Bounds() != image.Rect(0, 0, 5, 3) {
		t.Fatal(pic.Bounds())
	}
	for y := range 3 {
		for x := range 5 {
			if pic.At(x, y) != source.At(x+5, y+3) {
				t.Fatalf("crop lost precision at %d,%d", x, y)
			}
		}
	}
	mixed := CanvasExtension{Left: -2, Top: 3, Right: 1, Bottom: -1}
	calls := 0
	result := testcheck.Must(MaskedComposite(source, nil, &mixed, func(ref image.Image) (image.Image, error) {
		calls++
		if ref.Bounds() != image.Rect(0, 0, 7, 8) || ref.At(0, 4) != source.At(5, 3) {
			t.Fatalf("wrong protected area %v", ref.Bounds())
		}
		paint := image.NewNRGBA64(ref.Bounds())
		draw.Draw(paint, paint.Rect, image.White, image.Point{}, draw.Src)
		return paint, nil
	}))(t)
	if calls != 1 || result.At(0, 4) != source.At(5, 3) || result.At(6, 7) != (color.NRGBA64{65535, 65535, 65535, 65535}) {
		t.Fatal("wrong mixed frame")
	}
	for _, bad := range []CanvasExtension{{Left: math.MinInt}, {Right: math.MaxInt}, {Left: -5, Right: -3}, {Left: -8, Right: 9}} {
		if _, err := MaskedComposite(source, nil, &bad, nil); err == nil {
			t.Fatalf("accepted %+v", bad)
		}
	}
}
