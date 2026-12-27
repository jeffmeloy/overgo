package controlvector

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/checked"
)

// Contrast pairs two prompts at their final token. The direction points
// from Negative to Positive. Prompts may differ in token count.
type Contrast struct {
	Positive string `json:"positive"`
	Negative string `json:"negative"`
}

// Extract uses one capture per prompt for the entire inclusive range.
// Capture reads the input to the next block, so block zero (embeddings)
// and the last output (which has no following block) are excluded.
func Extract(ctx context.Context, model string, layers, width, first, last int, examples, preserve []Contrast,
	capture func(context.Context, string, []int32) ([]float32, error)) (Map, error) {
	count, ok := checked.ProductInt(width, last-first+1)
	if first < 1 || first > last || last >= layers || width <= 0 || !ok || len(examples) == 0 || len(preserve) >= width || capture == nil {
		return Map{}, errors.New("invalid control vector dimensions, range or contrasts")
	}
	taps := make([]int32, last-first+1)
	for i := range taps {
		taps[i] = int32(first + i)
	}
	// Accumulate the mean contrast in FP64. Keep each preservation contrast
	// separate so opposite signs cannot cancel its span.
	accumulate := func(dst []float64, pair Contrast) error {
		if pair.Positive == "" || pair.Negative == "" || pair.Positive == pair.Negative {
			return errors.New("expected distinct, nonempty contrast prompts")
		}
		for i, text := range []string{pair.Positive, pair.Negative} {
			if err := ctx.Err(); err != nil {
				return err
			}
			values, err := capture(ctx, text, taps)
			if err != nil {
				return err
			}
			if len(values) != count {
				return errors.New("incomplete control vector capture")
			}
			for j, v := range values {
				dst[j] += float64(1-2*i) * float64(v)
			}
		}
		return ctx.Err()
	}
	sum := make([]float64, count)
	for _, pair := range examples {
		if err := accumulate(sum, pair); err != nil {
			return Map{}, err
		}
	}
	keep := make([][]float32, len(taps))
	for _, pair := range preserve {
		delta := make([]float64, count)
		if err := accumulate(delta, pair); err != nil {
			return Map{}, err
		}
		for i, v := range delta {
			keep[i/width] = append(keep[i/width], float32(v))
		}
	}
	m := Map{Model: model, Mode: "add", Width: width, Layers: layers, Directions: make(map[int][]float32, len(taps))}
	for i := range taps {
		if err := ctx.Err(); err != nil {
			return Map{}, err
		}
		row := make([]float32, width)
		for j := range row {
			row[j] = float32(sum[i*width+j] / float64(len(examples)))
		}
		unit, err := Basis(width, row, keep[i])
		if err != nil {
			return Map{}, fmt.Errorf("layer %d: %w", first+i, err)
		}
		m.Directions[first+i] = unit
	}
	return m, m.validate()
}
