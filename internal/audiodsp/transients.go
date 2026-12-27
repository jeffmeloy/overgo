package audiodsp

import (
	"context"
	"errors"
	"math"
)

// Transient is a rise in the mix. At counts sample frames, Peak is the
// largest absolute channel amplitude in the attack window.
type Transient struct {
	At   int
	Peak float64
}

// Transients measures power across channels separately so signals with
// opposite phases cannot cancel. Use the output picture clock for windows,
// computing boundaries from the origin even at fractional samples per frame.
func Transients(ctx context.Context, samples []float32, channels, rate, fps int) ([]Transient, error) {
	if channels < 1 || fps < 1 || rate < fps || len(samples)%channels != 0 {
		return nil, errors.New("invalid sound layout or frame rate")
	}
	var hits []Transient
	var previous, openingPeak float64
	for frame, from := 1, 0; from < len(samples)/channels; frame++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(frame*rate/fps, len(samples)/channels)
		window := samples[from*channels : end*channels]
		var power, peak float64
		for _, v := range window {
			x := float64(v)
			power += x * x
			peak = max(peak, math.Abs(x))
		}
		power /= float64(len(window))
		// A doubling in RMS requires four times the power. At the
		// start, measure the attack against its decay in the second
		// frame. A sustained room tone has no onset on this clock.
		if frame == 1 {
			openingPeak = peak
		} else if frame == 2 && previous > 4*power {
			hits = append(hits, Transient{At: 0, Peak: openingPeak})
		} else if power > 4*previous {
			hits = append(hits, Transient{At: from, Peak: peak})
		}
		previous, from = power, end
	}
	return hits, nil
}
