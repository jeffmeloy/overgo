package latentimage

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"math"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestStudioMaskedComposite(t *testing.T) {
	t.Parallel()
	src := image.NewNRGBA(image.Rect(0, 0, 5, 3))
	for i := range src.Pix {
		src.Pix[i] = byte(i * 29)
	}
	src.SetNRGBA(2, 1, color.NRGBA{R: 185, G: 78, B: 101}) // transparent hole with hidden RGB
	src.SetNRGBA(0, 0, color.NRGBA{B: 255, A: 255})
	original := bytes.Clone(src.Pix)
	red := color.NRGBA{R: 255, A: 255}
	calls := 0
	generate := func(ref image.Image) (image.Image, error) {
		calls++
		result := image.NewNRGBA(ref.Bounds())
		draw.Draw(result, result.Rect, image.NewUniform(red), image.Point{}, draw.Src)
		return result, nil
	}
	mask := image.NewAlpha(src.Rect)
	for _, i := range []int{1, 2, 3, 6, 8, 11, 12, 13} {
		mask.Pix[i] = 255
	}
	mask.Pix[0] = 128
	got := testcheck.Must(media.MaskedComposite(src, mask, nil, generate))(t)
	for i, a := range mask.Pix {
		x, y := i%5, i/5
		want := src.NRGBAAt(x, y)
		switch a {
		case 255:
			want = red
		case 128:
			want = color.NRGBA{R: 128, B: 127, A: 255}
		}
		if got.At(x, y) != want {
			t.Fatalf("mask %d at %d,%d: got %v want %v", a, x, y, got.At(x, y), want)
		}
	}
	edge := media.CanvasExtension{Left: 2, Bottom: 3}
	extended := testcheck.Must(media.MaskedComposite(src, nil, &edge, generate))(t)
	if extended.Bounds() != image.Rect(0, 0, 7, 6) {
		t.Fatal(extended.Bounds())
	}
	for y := range 6 {
		for x := range 7 {
			want := red
			if x >= 2 && y < 3 {
				want = src.NRGBAAt(x-2, y)
			}
			if extended.At(x, y) != want {
				t.Fatalf("extension at %d,%d: got %v want %v", x, y, extended.At(x, y), want)
			}
		}
	}
	if _, err := media.MaskedComposite(src, mask, nil, func(image.Image) (image.Image, error) { return extended, nil }); err == nil {
		t.Fatal("accepted an editor result on the wrong canvas")
	}
	// Even a brush mark just beyond a cropped selection must not schedule work.
	parent := image.NewAlpha(image.Rect(0, 0, 6, 3))
	parent.Pix[5] = 255
	mask = parent.SubImage(src.Rect).(*image.Alpha)
	if _, err := media.MaskedComposite(src, mask, nil, generate); err == nil {
		t.Fatal("accepted an empty mask")
	}
	for _, e := range []media.CanvasExtension{{}, {Left: -src.Rect.Dx()}, {Top: math.MaxInt}, {Right: 1 << 25}} {
		if _, err := media.MaskedComposite(src, nil, &e, generate); err == nil {
			t.Fatal("accepted extension", e)
		}
	}
	if calls != 2 || !bytes.Equal(src.Pix, original) {
		t.Fatalf("unexpected generation or overwritten source: %d calls", calls)
	}
	// A selection can consist entirely of feathered pixels.
	mask.Pix[0] = 1
	deep := image.NewNRGBA64(src.Rect)
	deep.SetNRGBA64(2, 1, color.NRGBA64{R: 523, G: 73, B: 32814, A: 1})
	precise := testcheck.Must(media.MaskedComposite(deep, mask, nil, generate))(t)
	if precise.At(2, 1) != deep.At(2, 1) || calls != 3 {
		t.Fatal("lost source precision or ignored a soft selection")
	}
	indexed := image.NewPaletted(src.Rect, color.Palette{src.NRGBAAt(2, 1)})
	expanded := testcheck.Must(media.MaskedComposite(indexed, mask, nil, generate))(t)
	if expanded.At(2, 1) != indexed.At(2, 1) {
		t.Fatal("discarded RGB behind transparent palette entry")
	}
}
