package media

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"overgo/internal/checked"
)

// ResamplePoly resamples x by up/down using explicit odd-length FIR taps
// centered on the middle tap. The output length is ceil(len(x)*up/down), with
// float64 accumulation stored as float32. It reuses destination capacity and
// rejects overlapping input/output storage, non-finite values and overflow.
// Errors return no output; cancellation may overwrite destination scratch.
func ResamplePoly(ctx context.Context, destination, x []float32, up, down int, taps []float64) ([]float32, error) {
	if ctx == nil || up <= 0 || down <= 0 || len(taps) == 0 || len(taps)%2 != 1 {
		return nil, errors.New("audio resample: invalid context, ratio or FIR taps")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !checked.AllFinite32(x) {
		return nil, errors.New("audio resample: non-finite input")
	}
	for _, tap := range taps {
		if !checked.Finite64(tap) {
			return nil, errors.New("audio resample: non-finite tap")
		}
	}
	product, ok := checked.MulInt(len(x), up)
	if !ok || product > math.MaxInt-(down-1) {
		return nil, errors.New("audio resample: output extent overflows")
	}
	count := (product + down - 1) / down
	half := (len(taps) - 1) / 2
	if count > math.MaxInt/binary.Size(float32(0)) {
		return nil, errors.New("audio resample: output bytes overflow")
	}
	if count != 0 {
		last, ok := checked.MulInt(count-1, down)
		if !ok || last > math.MaxInt-half {
			return nil, errors.New("audio resample: FIR index overflows")
		}
	}
	if cap(destination) < count {
		destination = make([]float32, count)
	} else {
		destination = destination[:count]
	}
	if checked.SlicesOverlap(destination, x) {
		return nil, errors.New("audio resample: destination overlaps input")
	}
	for index := range destination {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		center := index*down + half
		var sum float64
		// Only taps congruent to the centre modulo up ever see a sample.
		// Walk this phase in the original summation order.
		for tapIndex, input := center%up, center/up; tapIndex < len(taps) && input >= 0; input-- {
			if input < len(x) {
				sum += float64(x[input]) * taps[tapIndex]
			}
			if up >= len(taps)-tapIndex {
				break
			}
			tapIndex += up
		}
		destination[index] = float32(sum)
		if !checked.Finite32(destination[index]) {
			return nil, errors.New("audio resample: non-finite output")
		}
	}
	return destination, nil
}

// resampleHalfWidth is how many zero crossings of the low-pass each side of a
// tap's centre the resampler's filter keeps: more is a sharper cut-off.
const resampleHalfWidth = 16

// nyquistFraction is the highest frequency a sample rate can hold, as a fraction of the rate.
const nyquistFraction = 0.5

// fullTurn is the radians in one cycle.
const fullTurn = math.Pi + math.Pi

// ResampleTo converts samples from one rate to another through a polyphase
// windowed-sinc filter that cuts off at the lower of the two rates' Nyquist
// frequencies, so a model hears a recording at the rate it declares.
func ResampleTo(ctx context.Context, samples []float32, from, to int) ([]float32, error) {
	if from <= 0 || to <= 0 {
		return nil, fmt.Errorf("audio resample: from %d Hz to %d Hz", from, to)
	}
	if from == to {
		return samples, nil
	}
	divisor, remainder := from, to
	for remainder != 0 {
		divisor, remainder = remainder, divisor%remainder
	}
	up, down := to/divisor, from/divisor
	half := resampleHalfWidth * max(up, down)
	taps := make([]float64, half+half+1)
	cutoff := nyquistFraction / float64(max(up, down))
	// The window reaches its zero one tap past each end of the filter, twice the half-width plus two taps across.
	span := float64(half + half + 1 + 1)
	for index := range taps {
		offset := float64(index - half)
		sinc := cutoff + cutoff
		if offset != 0 {
			sinc = math.Sin(fullTurn*cutoff*offset) / (math.Pi * offset)
		}
		// The Hann window over the filter's support, written as the square of a cosine.
		cosine := math.Cos(math.Pi * offset / span)
		taps[index] = float64(up) * sinc * cosine * cosine
	}
	return ResamplePoly(ctx, nil, samples, up, down, taps)
}
