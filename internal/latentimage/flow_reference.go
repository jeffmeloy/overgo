package latentimage

import (
	"bytes"
	"encoding/base64"
	"errors"
	"image"
	"image/png"
	"math"

	"overgo/internal/media"
)

func referenceSize(raw []byte) (image.Config, error) {
	size, err := png.DecodeConfig(bytes.NewReader(raw))
	if err == nil && (size.Width > 4096 || size.Height > 4096) {
		err = errors.New("flow: expected a PNG up to 4096 per side")
	}
	return size, err
}

// PrepareReference applies Fantasi d68ae03's prepareBase geometry to a PNG.
// The upstream client handles orientation before submitting a picture.
// Keep a suitable source byte for byte, including its metadata.
func PrepareReference(raw []byte) ([]byte, error) {
	size, err := referenceSize(raw)
	if err != nil {
		return nil, err
	}
	w, h := size.Width, size.Height
	const grid, area = 64, 1024 * 1024
	if w%grid == 0 && h%grid == 0 && 5*w*h >= 2*area && 5*w*h <= 8*area {
		return raw, nil
	}
	tw := max(1, int(math.Round(math.Sqrt(area*float64(w)/float64(h))/grid))) * grid
	th := max(1, int(math.Round(float64(area)/float64(tw)/grid))) * grid
	if tw > 4096 || th > 4096 {
		return nil, errors.New("flow: reference aspect exceeds supported canvas")
	}
	picture, err := png.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	// QSize::scaled with KeepAspectRatioByExpanding uses integer division.
	sw, sh := max(tw, th*w/h), max(th, tw*h/w)
	scaled := media.ResizeBicubic(picture, sw, sh)
	offset := image.Pt((sw-tw)/2, (sh-th)/2)
	var result bytes.Buffer
	if err := png.Encode(&result, scaled.SubImage(image.Rect(0, 0, tw, th).Add(offset))); err != nil {
		return nil, err
	}
	return result.Bytes(), nil
}

func (r Request) references() [4]string {
	return [4]string{r.Reference1, r.Reference2, r.Reference3, r.Reference4}
}

func (r Request) packedPictures(p Profile) ([]image.Image, error) {
	refs := r.references()
	if r.Image != "" {
		refs[0] = r.Image
	}
	var pictures []image.Image
	for _, ref := range refs {
		if ref == "" {
			break
		}
		data, err := base64.StdEncoding.DecodeString(ref)
		if err != nil {
			return nil, err
		}
		if p.FluxDev == nil {
			data, err = PrepareReference(data)
		} else {
			// Kontext chooses its own reference grid from the original aspect ratio.
			_, err = referenceSize(data)
		}
		if err != nil {
			return nil, err
		}
		picture, err := png.Decode(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		pictures = append(pictures, picture)
	}
	return pictures, nil
}
