package bookstudio

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// shotReferencesProp returns true only when a prop AssetCard is actually referenced by
// this shot (preventing hero props like @paw from leaking into earlier scenes before
// they enter the story).
func shotReferencesProp(shot Shot, prop AssetCard) bool {
	if !strings.EqualFold(prop.Kind, "prop") {
		return false
	}
	handle := strings.ToLower(strings.TrimSpace(prop.Handle))
	id := strings.ToLower(strings.TrimSpace(prop.ID))
	// Explicit per-shot PropIDs take strict precedence so props (e.g. the monkey's paw)
	// never appear in earlier shots before they enter the story.
	if len(shot.PropIDs) > 0 {
		for _, pid := range shot.PropIDs {
			p := strings.ToLower(strings.TrimSpace(pid))
			if (id != "" && p == id) || (handle != "" && p == handle) {
				return true
			}
		}
		return false
	}
	for _, ref := range shot.AssetRefs {
		r := strings.ToLower(strings.TrimSpace(ref))
		if (handle != "" && r == handle) || (id != "" && r == id) {
			return true
		}
	}
	if len(shot.AssetRefs) > 0 {
		return false
	}
	low := strings.ToLower(shot.VisualPrompt + " " + shot.DialogText)
	if handle != "" && strings.Contains(low, strings.TrimPrefix(handle, "@")) {
		return true
	}
	return strings.TrimSpace(prop.Name) != "" && strings.Contains(low, strings.ToLower(prop.Name))
}

// RefImageBackend is an optional Backend extension implemented by GPU image workers
// (e.g. FLUX.1-Krea-dev + FLUX.1-Kontext-dev on ComfyUI) that support custom-aspect
// hero portraits and reference-image-locked full-body generation for two-panel cards.
type RefImageBackend interface {
	GenerateSizedImage(ctx context.Context, p *Project, prompt, outRel string, width, height int) (string, error)
	GenerateRefGuidedImage(ctx context.Context, p *Project, prompt, refRel, outRel string, width, height int) (string, error)
}

// StitchCharacterDiptych composes a high-resolution two-panel character reference card
// from a dedicated hero close-up portrait (left) and an identity-locked full-body standing
// photograph (right), separated by a clean studio mid-grey border so neither face is shrunk
// to micro-resolution or distorted by multi-figure diffusion seams.
func StitchCharacterDiptych(portraitPath, fullBodyPath, outPath string) error {
	leftImg, err := loadAnyImage(portraitPath)
	if err != nil {
		return fmt.Errorf("load portrait %s: %w", portraitPath, err)
	}
	rightImg, err := loadAnyImage(fullBodyPath)
	if err != nil {
		return fmt.Errorf("load full-body %s: %w", fullBodyPath, err)
	}

	targetH := leftImg.Bounds().Dy()
	if rh := rightImg.Bounds().Dy(); rh > targetH {
		targetH = rh
	}
	if targetH <= 0 {
		return fmt.Errorf("invalid image heights")
	}

	leftScaled := scaleToHeightBilinear(leftImg, targetH)
	rightScaled := scaleToHeightBilinear(rightImg, targetH)

	gap := 16
	lw := leftScaled.Bounds().Dx()
	rw := rightScaled.Bounds().Dx()
	dst := image.NewRGBA(image.Rect(0, 0, lw+gap+rw, targetH))
	bg := color.RGBA{R: 120, G: 120, B: 120, A: 255}
	draw.Draw(dst, dst.Bounds(), &image.Uniform{C: bg}, image.Point{}, draw.Src)
	draw.Draw(dst, image.Rect(0, 0, lw, targetH), leftScaled, leftScaled.Bounds().Min, draw.Src)
	draw.Draw(dst, image.Rect(lw+gap, 0, lw+gap+rw, targetH), rightScaled, rightScaled.Bounds().Min, draw.Src)

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, dst)
}

func loadAnyImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

func scaleToHeightBilinear(src image.Image, targetH int) *image.RGBA {
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	if sh == targetH {
		out := image.NewRGBA(image.Rect(0, 0, sw, sh))
		draw.Draw(out, out.Bounds(), src, sb.Min, draw.Src)
		return out
	}
	targetW := int(math.Round(float64(sw) * float64(targetH) / float64(sh)))
	if targetW < 1 {
		targetW = 1
	}
	rgbaSrc := image.NewRGBA(image.Rect(0, 0, sw, sh))
	draw.Draw(rgbaSrc, rgbaSrc.Bounds(), src, sb.Min, draw.Src)

	dst := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
	scaleX := float64(sw) / float64(targetW)
	scaleY := float64(sh) / float64(targetH)
	for y := 0; y < targetH; y++ {
		sy := (float64(y)+0.5)*scaleY - 0.5
		y0 := int(math.Floor(sy))
		y1 := y0 + 1
		wy := sy - float64(y0)
		if y0 < 0 {
			y0, wy = 0, 0
		}
		if y1 >= sh {
			y1 = sh - 1
		}
		for x := 0; x < targetW; x++ {
			sx := (float64(x)+0.5)*scaleX - 0.5
			x0 := int(math.Floor(sx))
			x1 := x0 + 1
			wx := sx - float64(x0)
			if x0 < 0 {
				x0, wx = 0, 0
			}
			if x1 >= sw {
				x1 = sw - 1
			}
			c00 := rgbaSrc.RGBAAt(x0, y0)
			c10 := rgbaSrc.RGBAAt(x1, y0)
			c01 := rgbaSrc.RGBAAt(x0, y1)
			c11 := rgbaSrc.RGBAAt(x1, y1)
			lerp := func(v00, v10, v01, v11 uint8) uint8 {
				top := float64(v00)*(1-wx) + float64(v10)*wx
				bot := float64(v01)*(1-wx) + float64(v11)*wx
				v := math.Round(top*(1-wy) + bot*wy)
				if v < 0 {
					return 0
				}
				if v > 255 {
					return 255
				}
				return uint8(v)
			}
			dst.SetRGBA(x, y, color.RGBA{
				R: lerp(c00.R, c10.R, c01.R, c11.R),
				G: lerp(c00.G, c10.G, c01.G, c11.G),
				B: lerp(c00.B, c10.B, c01.B, c11.B),
				A: lerp(c00.A, c10.A, c01.A, c11.A),
			})
		}
	}
	return dst
}
