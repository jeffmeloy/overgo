package testutil

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/png"
	"math"

	"overgo/internal/corepool"
)

// DefaultFloorSquare is the default square side in pixels for picture and video-frame floor scoring.
const DefaultFloorSquare = 8

// MediaFloor holds the minimum agreement in dB required for a case's latent and picture/clip frames.
type MediaFloor struct {
	Latent  float64
	Picture float64
}

// MediaReading holds a case's measured agreement in dB against its reference recording, plus its changed-input control.
type MediaReading struct {
	Latent         float64
	Picture        float64
	ControlLatent  float64
	ControlPicture float64
	HasControlPic  bool
}

// FloorFromSpread derives a floor in dB from a recording's own spread: samePassDB is how far two passes of the same
// seed agree (possibly +Inf when bit-exact), and otherSeedDB is how far a second seed agrees with the first.
// A recording whose second seed does not stand below its same-seed passes is refused.
func FloorFromSpread(samePassDB, otherSeedDB float64) (float64, error) {
	if math.IsNaN(samePassDB) || math.IsNaN(otherSeedDB) || math.IsInf(otherSeedDB, 0) {
		return 0, fmt.Errorf("testutil: recording spread (%v, %v) is not finite", samePassDB, otherSeedDB)
	}
	if otherSeedDB >= samePassDB {
		return 0, fmt.Errorf("testutil: second seed (%.2f dB) does not stand below same-seed pass (%.2f dB)", otherSeedDB, samePassDB)
	}
	if math.IsInf(samePassDB, 1) {
		// Exact deterministic passes: place the floor cleanly above the second seed.
		return otherSeedDB + 6.0, nil
	}
	return otherSeedDB + (samePassDB-otherSeedDB)/2, nil
}

// CheckFloors verifies every named case declares a floor before any draw begins.
func CheckFloors(names []string, floors map[string]MediaFloor) error {
	var missing []string
	for _, name := range names {
		if _, declared := floors[name]; !declared {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("testutil: cases %v declare no floor", missing)
	}
	return nil
}

// HoldFloor judges one case's reading against its declared floor: latent and picture/frames must meet or exceed the
// floor, and the changed-input control must fall strictly below the floor.
func HoldFloor(name string, reading MediaReading, floor MediaFloor) error {
	if !(reading.Latent >= floor.Latent) || !(reading.Picture >= floor.Picture) {
		return fmt.Errorf("%s keeps %.2f dB in its latent and %.2f dB in its picture; want at least its floors, %.2f and %.2f dB",
			name, reading.Latent, reading.Picture, floor.Latent, floor.Picture)
	}
	if reading.ControlLatent >= floor.Latent {
		return fmt.Errorf("%s with its input changed keeps %.2f dB in its latent, its floor %.2f dB or more, so the floor does not hold the input's part",
			name, reading.ControlLatent, floor.Latent)
	}
	if reading.HasControlPic && reading.ControlPicture >= floor.Picture {
		return fmt.Errorf("%s with its input changed keeps %.2f dB in its picture, its floor %.2f dB or more, so the floor does not hold pixels apart",
			name, reading.ControlPicture, floor.Picture)
	}
	return nil
}

// LatentDecibels computes agreement in dB between two float32 latents: 10*log10(sum(want^2)/sum((got-want)^2)).
// Refuses empty, mismatched, non-finite, or all-zero reference latents; exact match on a non-zero reference is +Inf.
func LatentDecibels(got, want []float32) (float64, error) {
	if len(got) != len(want) || len(want) == 0 {
		return 0, fmt.Errorf("the latents hold %d and %d values; want one length", len(got), len(want))
	}
	var signal, noise float64
	for index, value := range got {
		w := float64(want[index])
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) || math.IsNaN(w) || math.IsInf(w, 0) {
			return 0, fmt.Errorf("the latents hold %g and %g at %d; want finite values", value, w, index)
		}
		signal += w * w
		noise += (float64(value) - w) * (float64(value) - w)
	}
	if signal == 0 {
		return 0, errors.New("the reference holds no signal, so no agreement with it can be read")
	}
	return 10 * math.Log10(signal/noise), nil
}

// PictureDecibels computes agreement in dB between two same-sized PNG pictures over square x square pixel colour means.
// Refuses mismatched sizes, pictures smaller than square, or a flat reference picture with zero colour variance.
func PictureDecibels(got, want []byte, square int) (float64, error) {
	gotCfg, err := png.DecodeConfig(bytes.NewReader(got))
	if err != nil {
		return 0, fmt.Errorf("decode picture config: %w", err)
	}
	wantCfg, err := png.DecodeConfig(bytes.NewReader(want))
	if err != nil {
		return 0, fmt.Errorf("decode reference picture config: %w", err)
	}
	if gotCfg.Width != wantCfg.Width || gotCfg.Height != wantCfg.Height {
		return 0, fmt.Errorf("the pictures are %dx%d and %dx%d; want one size", gotCfg.Width, gotCfg.Height, wantCfg.Width, wantCfg.Height)
	}
	gotImg, err := png.Decode(bytes.NewReader(got))
	if err != nil {
		return 0, fmt.Errorf("decode picture: %w", err)
	}
	wantImg, err := png.Decode(bytes.NewReader(want))
	if err != nil {
		return 0, fmt.Errorf("decode reference picture: %w", err)
	}
	return ImageDecibels(gotImg, wantImg, square)
}

// ImageDecibels computes agreement in dB between two same-sized images over square x square colour means, refusing flat
// (zero-signal) reference images.
func ImageDecibels(got, want image.Image, square int) (float64, error) {
	if square <= 0 {
		return 0, fmt.Errorf("testutil: square size %d must be positive", square)
	}
	return squareImageMeans(got, square).decibels(squareImageMeans(want, square))
}

type frameMeans struct {
	size  image.Point
	means []float64
	flat  bool
}

func (g frameMeans) decibels(w frameMeans) (float64, error) {
	if g.size != w.size {
		return 0, fmt.Errorf("the pictures are %dx%d and %dx%d; want one size", g.size.X, g.size.Y, w.size.X, w.size.Y)
	}
	gotMeans, wantMeans := g.means, w.means
	if len(gotMeans) != len(wantMeans) || len(wantMeans) == 0 {
		return 0, fmt.Errorf("the pictures hold %d and %d square means; want at least one", len(gotMeans), len(wantMeans))
	}
	if w.flat {
		return 0, errors.New("the reference picture is flat and holds no signal, so no agreement with it can be read")
	}
	var squared float64
	for index, mean := range gotMeans {
		apart := mean - wantMeans[index]
		squared += apart * apart
	}
	return 20 * math.Log10(math.MaxUint8/math.Sqrt(squared/float64(len(wantMeans)))), nil
}

// ClipMeans keeps just the tile means between comparisons. Each recording
// can serve as both a reference and a control without decoding it again.
type ClipMeans []frameMeans

func (c *ClipMeans) Add(img image.Image) {
	*c = append(*c, squareImageMeans(img, DefaultFloorSquare))
}

func PNGClip(frames [][]byte) (ClipMeans, error) {
	clip := make(ClipMeans, len(frames))
	errs := make([]error, len(frames))
	corepool.Cores.Split(len(frames), min(len(frames), corepool.Cores.Size()), func(start, end int) {
		for i := start; i < end; i++ {
			img, err := png.Decode(bytes.NewReader(frames[i]))
			if err != nil {
				errs[i] = err
				return
			}
			clip[i] = squareImageMeans(img, DefaultFloorSquare)
		}
	})
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("frame %d: %w", i, err)
		}
	}
	return clip, nil
}

// Decibels returns the weakest frame and every individual score in time order.
func (gotFrames ClipMeans) Decibels(wantFrames ClipMeans) (minDB float64, perFrame []float64, err error) {
	if len(gotFrames) != len(wantFrames) || len(wantFrames) == 0 {
		return 0, nil, fmt.Errorf("the clips hold %d and %d frames; want one non-zero length", len(gotFrames), len(wantFrames))
	}
	minDB = math.Inf(1)
	perFrame = make([]float64, len(wantFrames))
	for index := range wantFrames {
		db, frameErr := gotFrames[index].decibels(wantFrames[index])
		if frameErr != nil {
			return 0, nil, fmt.Errorf("frame %d: %w", index, frameErr)
		}
		perFrame[index] = db
		if db < minDB {
			minDB = db
		}
	}
	return minDB, perFrame, nil
}

// squareImageMeans computes RGB mean levels per square x square tile and reports whether every channel is constant
// across all tiles (a flat picture with no spatial signal).
func squareImageMeans(decoded image.Image, square int) frameMeans {
	bounds := decoded.Bounds()
	area := float64(square * square)
	flat := true
	means := make([]float64, 0, 3*(bounds.Dx()/square)*(bounds.Dy()/square))
	fast, _ := decoded.(image.RGBA64Image)
	var first [3]float64
	hasFirst := false
	for top := bounds.Min.Y; top+square <= bounds.Max.Y; top += square {
		for left := bounds.Min.X; left+square <= bounds.Max.X; left += square {
			var sums [3]float64
			for y := top; y < top+square; y++ {
				for x := left; x < left+square; x++ {
					if fast != nil {
						p := fast.RGBA64At(x, y)
						sums[0] += float64(p.R >> 8)
						sums[1] += float64(p.G >> 8)
						sums[2] += float64(p.B >> 8)
						continue
					}
					r, g, b, _ := decoded.At(x, y).RGBA()
					sums[0] += float64(r >> 8)
					sums[1] += float64(g >> 8)
					sums[2] += float64(b >> 8)
				}
			}
			var tile [3]float64
			for c := range 3 {
				tile[c] = sums[c] / area
				means = append(means, tile[c])
			}
			if !hasFirst {
				first, hasFirst = tile, true
			} else if tile != first {
				flat = false
			}
		}
	}
	return frameMeans{bounds.Size(), means, flat}
}
