package bookstudio

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func TestStitchCharacterDiptych(t *testing.T) {
	dir := t.TempDir()
	portraitPath := filepath.Join(dir, "portrait.png")
	bodyPath := filepath.Join(dir, "fullbody.png")
	outPath := filepath.Join(dir, "card.png")

	writeSolid := func(path string, w, h int, c color.RGBA) {
		t.Helper()
		img := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				img.SetRGBA(x, y, c)
			}
		}
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err := png.Encode(f, img); err != nil {
			t.Fatal(err)
		}
	}

	writeSolid(portraitPath, 128, 128, color.RGBA{200, 40, 40, 255})
	writeSolid(bodyPath, 96, 128, color.RGBA{40, 40, 200, 255})

	if err := StitchCharacterDiptych(portraitPath, bodyPath, outPath); err != nil {
		t.Fatalf("StitchCharacterDiptych: %v", err)
	}
	f, err := os.Open(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	got, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	if got.Bounds().Dx() != 128+16+96 || got.Bounds().Dy() != 128 {
		t.Fatalf("unexpected diptych dimensions: %v", got.Bounds())
	}
	rL, _, bL, _ := got.At(10, 64).RGBA()
	if rL < 50000 || bL > 20000 {
		t.Fatalf("expected red portrait on left panel, got r=%d b=%d", rL, bL)
	}
	rR, _, bR, _ := got.At(128+16+10, 64).RGBA()
	if bR < 50000 || rR > 20000 {
		t.Fatalf("expected blue full-body on right panel, got r=%d b=%d", rR, bR)
	}
}
