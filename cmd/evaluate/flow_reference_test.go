package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"testing"

	"overgo/internal/latentimage"
	"overgo/internal/testcheck"
)

// TestFantasiReferencePreparation checks Fantasi's aligned path and the
// independent 64-pixel geometry from Generator::fitMegapixel at d68ae03.
func TestFantasiReferencePreparation(t *testing.T) {
	t.Parallel()
	request := latentimage.Request{Width: 1024, Height: 1024, Prompt: "a blue cup", Reference1: "first", Reference2: "second"}
	testcheck.NoError(t, latentimage.ValidateRequest(request))
	request.Image = "init"
	if latentimage.ValidateRequest(request) == nil {
		t.Fatal("accepted both an init image and edit references")
	}
	request.Image, request.Reference1 = "", ""
	if latentimage.ValidateRequest(request) == nil {
		t.Fatal("accepted a second reference without the first")
	}
	for _, c := range []struct{ w, h, tw, th int }{
		{1344, 768, 1344, 768}, {640, 640, 1024, 1024}, {1280, 1280, 1280, 1280}, {1344, 1344, 1024, 1024},
		{960, 540, 1344, 768}, {540, 960, 768, 1344}, {1000, 1000, 1024, 1024},
	} {
		pic := image.NewRGBA(image.Rect(0, 0, c.w, c.h))
		for y := range c.h {
			for x := range c.w {
				pic.SetRGBA(x, y, color.RGBA{R: byte(x * 255 / c.w), G: byte(y * 255 / c.h), A: 255})
			}
		}
		var buf bytes.Buffer
		testcheck.NoError(t, png.Encode(&buf, pic))
		raw := testcheck.Must(latentimage.PrepareReference(buf.Bytes()))(t)
		if c.w == c.tw && c.h == c.th && !bytes.Equal(raw, buf.Bytes()) {
			t.Fatal("aligned source changed")
		}
		got := testcheck.Must(png.Decode(bytes.NewReader(raw)))(t)
		if got.Bounds().Size() != image.Pt(c.tw, c.th) {
			t.Fatalf("%dx%d gave %v", c.w, c.h, got.Bounds())
		}
		r, g, _, _ := got.At(c.tw/2, c.th/2).RGBA()
		for _, v := range []uint32{r >> 8, g >> 8} {
			if v < 126 || v > 128 {
				t.Fatalf("crop shifted center at %dx%d: %d", c.w, c.h, v)
			}
		}
	}
	if _, err := latentimage.PrepareReference(nil); err == nil {
		t.Fatal("empty reference accepted")
	}
}
