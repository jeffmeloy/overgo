package media

import (
	"errors"
	"image"
	"image/color"
	"math"

	"overgo/internal/artifact"
)

// RegionStats counts exact changes inside the mask. Outside it, Mean and
// Deviation describe picture minus source in straight RGBA, in 8-bit units.
// Box uses source coordinates with an exclusive maximum.
type RegionStats struct {
	Changed   int             `json:"changed"`
	Box       image.Rectangle `json:"box"`
	Protected int             `json:"protected"`
	Mean      [4]float64      `json:"mean"`
	Deviation [4]float64      `json:"deviation"`
}

// RegionChange compares saved samples before any display scaling. A feather
// of even one alpha unit belongs to the editable region.
func RegionChange(source, picture image.Image, mask *image.Alpha) (RegionStats, error) {
	var r RegionStats
	if source == nil || picture == nil || mask == nil || mask.Rect.Empty() || source.Bounds() != mask.Rect || picture.Bounds() != mask.Rect {
		return r, errors.New("region comparison needs a source, picture and mask on one canvas")
	}
	before, after := regionSamples(source), regionSamples(picture)
	for y := mask.Rect.Min.Y; y < mask.Rect.Max.Y; y++ {
		for x := mask.Rect.Min.X; x < mask.Rect.Max.X; x++ {
			a, b := before(x, y), after(x, y)
			if mask.AlphaAt(x, y).A != 0 {
				if a != b {
					r.Changed++
					r.Box = r.Box.Union(image.Rect(x, y, x+1, y+1))
				}
				continue
			}
			r.Protected++
			for i, v := range b {
				diff := (float64(v) - float64(a[i])) / sampleScale
				delta := diff - r.Mean[i]
				r.Mean[i] += delta / float64(r.Protected)
				r.Deviation[i] += delta * (diff - r.Mean[i])
			}
		}
	}
	if r.Protected > 0 {
		for i, m2 := range r.Deviation {
			r.Deviation[i] = math.Sqrt(max(0, m2) / float64(r.Protected))
		}
	}
	return r, nil
}

const sampleScale = 0xffff / 0xff

// Preserve hidden colors at zero alpha and all sixteen bits of a PNG.
// Read the usual source and composite layouts without boxing each pixel.
func regionSamples(pic image.Image) func(int, int) [4]uint16 {
	expand := func(c color.NRGBA) [4]uint16 {
		return [4]uint16{uint16(c.R) * sampleScale, uint16(c.G) * sampleScale, uint16(c.B) * sampleScale, uint16(c.A) * sampleScale}
	}
	switch p := pic.(type) {
	case *image.NRGBA:
		return func(x, y int) [4]uint16 { return expand(p.NRGBAAt(x, y)) }
	case *image.NRGBA64:
		return func(x, y int) [4]uint16 { c := p.NRGBA64At(x, y); return [4]uint16{c.R, c.G, c.B, c.A} }
	case *image.RGBA:
		return func(x, y int) [4]uint16 {
			c := p.RGBAAt(x, y)
			if c.A == 255 {
				return expand(color.NRGBA(c))
			}
			v := color.NRGBA64Model.Convert(c).(color.NRGBA64)
			return [4]uint16{v.R, v.G, v.B, v.A}
		}
	}
	return func(x, y int) [4]uint16 {
		s := pic.At(x, y)
		if c, ok := s.(color.NRGBA); ok {
			return expand(c)
		}
		c := color.NRGBA64Model.Convert(s).(color.NRGBA64)
		return [4]uint16{c.R, c.G, c.B, c.A}
	}
}

// DifferenceMask selects pixels whose largest channel change exceeds the
// threshold in 8-bit units after removing the median shift in each channel.
// With no threshold, the same comparison on a resize-only pass sets the floor.
func DifferenceMask(source, picture image.Image, canvas image.Point, threshold *float64) (*image.Gray, float64, error) {
	if source == nil || picture == nil || source.Bounds().Empty() || source.Bounds() != picture.Bounds() {
		return nil, 0, errors.New("compare pictures on the same canvas")
	}
	box := source.Bounds()
	before := regionSamples(source)
	// Count signed deltas at the original precision. Twice the median
	// represents even-sized pictures exactly without sorting a pixel buffer.
	const span = 65535
	hist := make([][4]int, 2*span+1)
	compare := func(other image.Image, mask *image.Gray, limit float64) float64 {
		clear(hist)
		after := regionSamples(other)
		for y := box.Min.Y; y < box.Max.Y; y++ {
			for x := box.Min.X; x < box.Max.X; x++ {
				a, b := before(x, y), after(x, y)
				for c, v := range b {
					hist[span+int(v)-int(a[c])][c]++
				}
			}
		}
		n := box.Dx() * box.Dy()
		var middle [4]int
		for c := range middle {
			seen := 0
			for i, bins := range hist {
				next := seen + bins[c]
				for _, rank := range [2]int{(n - 1) / 2, n / 2} {
					if seen <= rank && rank < next {
						middle[c] += i - span
					}
				}
				seen = next
				if seen > n/2 {
					break
				}
			}
		}
		var peak float64
		for y := box.Min.Y; y < box.Max.Y; y++ {
			for x := box.Min.X; x < box.Max.X; x++ {
				a, b := before(x, y), after(x, y)
				var change float64
				for c, v := range b {
					delta := 2*(int(v)-int(a[c])) - middle[c]
					change = max(change, math.Abs(float64(delta))/(2*sampleScale))
				}
				peak = max(peak, change)
				if mask != nil && change > limit {
					mask.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
		return peak
	}
	var limit float64
	if threshold != nil {
		limit = *threshold
		if !(limit >= 0 && limit <= 2*255) {
			return nil, 0, errors.New("choose a difference threshold from 0 through 510")
		}
	} else if canvas != box.Size() {
		size := box.Size()
		if box.Min != (image.Point{}) || min(canvas.X, canvas.Y) <= 0 || max(canvas.X, size.X) > artifact.MaxContentBytes/4/max(canvas.Y, size.Y) {
			return nil, 0, errors.New("choose a resize control that fits in one decoded file")
		}
		guide := ResizeBicubic(source, canvas.X, canvas.Y)
		limit = compare(ResizeBicubic(guide, size.X, size.Y), nil, 0)
	}
	mask := image.NewGray(box)
	compare(picture, mask, limit)
	return mask, limit, nil
}
