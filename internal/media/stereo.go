package media

import (
	"errors"
	"math"
)

// StereoDisparity is the 32-pixel span used by StereoGraft.
const StereoDisparity = 32

// StereoWidth checks the conversion before loading the depth model.
// Both eyes must have integral widths, including after half-width packing.
func (e ClipEnhancement) StereoWidth(width int) (int, error) {
	if width > 0 && e.Disparity > width {
		return 0, errors.New("choose a disparity no larger than the source width")
	}
	if e.Disparity < 0 || !(e.Convergence >= 0 && e.Convergence <= 1) {
		return 0, errors.New("choose a positive disparity and convergence between 0 and 1")
	}
	switch e.Stereo {
	case "sbs":
		return 2 * width, nil
	case "half-sbs":
		if width%2 != 0 {
			return 0, errors.New("half-width stereo needs an even source width")
		}
		return width, nil
	case "red-cyan":
		return width, nil
	}
	return 0, errors.New("choose sbs, half-sbs or red-cyan for stereo")
}

// StereoShift converts a clip-normalized inverse depth to a whole-cell
// displacement. A flat clip leaves both eyes identical.
func (e ClipEnhancement) StereoShift(z, low, high float32, cellWidth int) int {
	if high <= low {
		return 0
	}
	d := e.Disparity
	if d == 0 {
		d = StereoDisparity
	}
	normalized := (float64(z) - float64(low)) / (float64(high) - float64(low))
	return int(math.RoundToEven(float64(d) * (normalized - e.Convergence) / float64(cellWidth)))
}

// stereoDonors shifts one scanline of inverse depths in the clip's range.
// One entry represents a pixel or a latent cell. Keep the disocclusion
// mask separate from its fill so a later synthesis can revisit those sites.
func (e ClipEnhancement) stereoDonors(depth []float32, low, high float32, cellWidth, pad int, source []int, holes []bool) {
	for x := range depth {
		source[x] = -1
	}
	for x, z := range depth {
		shift := e.StereoShift(z, low, high, cellWidth)
		dest := x - shift
		if dest >= 0 && dest < len(depth) && (source[dest] < 0 || z >= depth[source[dest]]) {
			source[dest] = x
		}
	}
	last := -1
	for _, donor := range source {
		if donor >= 0 {
			last = donor
		}
	}
	// With no surviving sample (a larger shift than the entire row),
	// extend the source boundary nearest the exposed side.
	if last < 0 {
		last = len(depth) - 1
		if float64(depth[0])-float64(low) < e.Convergence*(float64(high)-float64(low)) {
			last = 0
		}
	}
	for x := len(depth) - 1; x >= 0; x-- {
		holes[x] = source[x] < 0
		if holes[x] {
			source[x] = last
		} else {
			last = source[x]
		}
	}
	if pad == 0 {
		return
	}
	for x, remaining := 0, 0; x < len(holes); x++ {
		if holes[x] {
			remaining = pad
		} else if remaining > 0 {
			holes[x] = true
			remaining--
		}
	}
}

// StereoFrame packs interleaved RGB8 rows. Resize each eye independently
// so the bicubic filter never samples across the center seam.
func (e ClipEnhancement) StereoFrame(left []byte, depth []float32, low, high float32, width, height int) ([]byte, error) {
	output, err := e.StereoWidth(width)
	if err != nil {
		return nil, err
	}
	if width <= 0 || height <= 0 || len(depth)/width != height || len(depth)%width != 0 || len(left) != len(depth)*RGBChannels || !(low <= high) {
		return nil, errors.New("stereo needs matching RGB and inverse-depth planes")
	}
	right := make([]byte, len(left))
	source, holes := make([]int, width), make([]bool, width)
	for start := 0; start < len(depth); start += width {
		row := depth[start : start+width]
		for _, z := range row {
			if !(z >= low && z <= high) || math.IsInf(float64(z), 0) {
				return nil, errors.New("invalid depth outside the clip range")
			}
		}
		e.stereoDonors(row, low, high, 1, 0, source, holes)
		for x, src := range source {
			i, j := (start+x)*RGBChannels, (start+src)*RGBChannels
			copy(right[i:i+RGBChannels], left[j:j+RGBChannels])
			if e.Stereo == "red-cyan" {
				right[i] = left[i]
			}
		}
	}
	if e.Stereo == "red-cyan" {
		return right, nil
	}
	if e.Stereo == "half-sbs" {
		left, err = CubicResizeLevels(left, height, width, RGBChannels, height, width/2)
		if err != nil {
			return nil, err
		}
		right, err = CubicResizeLevels(right, height, width, RGBChannels, height, width/2)
		if err != nil {
			return nil, err
		}
	}
	stride := output / 2 * RGBChannels
	packed := make([]byte, 0, 2*len(left))
	for i := 0; i < len(left); i += stride {
		packed = append(packed, left[i:i+stride]...)
		packed = append(packed, right[i:i+stride]...)
	}
	return packed, nil
}
