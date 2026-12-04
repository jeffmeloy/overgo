package mediatest

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"testing"

	"overgo/internal/testcheck"
)

// TestCanonicalPixelsIgnoresPNGCompressionLevel verifies that CanonicalPixels
// and PixelDigest depend solely on decoded RGBA pixels and dimensions, never on
// PNG compression level or deflate bitstream layout.
func TestCanonicalPixelsIgnoresPNGCompressionLevel(t *testing.T) {
	t.Parallel()
	img := image.NewRGBA(image.Rect(0, 0, 4, 3))
	for y := range 3 {
		for x := range 4 {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x * 60), G: uint8(y * 80), B: uint8((x + y) * 30), A: 255})
		}
	}
	encode := func(src image.Image, level png.CompressionLevel) []byte {
		var buf bytes.Buffer
		enc := png.Encoder{CompressionLevel: level}
		testcheck.NoError(t, enc.Encode(&buf, src))
		return buf.Bytes()
	}
	base := encode(img, png.DefaultCompression)
	wantPixels := CanonicalPixels(t, base)
	wantDigest := PixelDigest(t, base)
	for _, level := range []png.CompressionLevel{png.NoCompression, png.BestSpeed, png.BestCompression} {
		other := encode(img, level)
		if !bytes.Equal(CanonicalPixels(t, other), wantPixels) || PixelDigest(t, other) != wantDigest {
			t.Fatalf("compression level %d changed CanonicalPixels/PixelDigest", level)
		}
	}

	mutated := image.NewRGBA(img.Bounds())
	copy(mutated.Pix, img.Pix)
	mutated.Pix[0] ^= 1
	if bytes.Equal(CanonicalPixels(t, encode(mutated, png.DefaultCompression)), wantPixels) ||
		PixelDigest(t, encode(mutated, png.DefaultCompression)) == wantDigest {
		t.Fatal("1-LSB pixel flip was not detected by CanonicalPixels/PixelDigest")
	}

	reshaped := image.NewRGBA(image.Rect(0, 0, 3, 4))
	copy(reshaped.Pix, img.Pix)
	if bytes.Equal(CanonicalPixels(t, encode(reshaped, png.DefaultCompression)), wantPixels) {
		t.Fatal("dimension change with identical pixel bytes was not detected by CanonicalPixels")
	}
}
