package latentvideo

import (
	"errors"
	"image"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestFL2VAKeyframeTiles(t *testing.T) {
	p := FL2VA(true, true, true)
	// runtime/tiling.cpp at 532d2c15 chooses two rows at y=0,14.
	// The still-image plan would use three rows and linear blends.
	var starts []image.Point
	const w, h, tile = 28, 30, 16
	moments := testcheck.Must(p.KeyframeTiles(w, h, tile, func(x, y int) ([]float32, error) {
		starts = append(starts, image.Pt(x, y))
		data := make([]float32, 48*tile*tile)
		if x == 12 && y == 14 {
			for i := range tile * tile {
				data[23*tile*tile+i] = 1
			}
		}
		return data, nil
	}))(t)
	if !slices.Equal(starts, []image.Point{{0, 0}, {12, 0}, {0, 14}, {12, 14}}) {
		t.Fatalf("tile origins %v", starts)
	}
	if len(moments) != 48*w*h {
		t.Fatalf("got %d moments", len(moments))
	}
	// Only the last tile contributes to channel 23. Its crossing
	// weight is smootherstep(1/4) * smootherstep(1/2).
	ch := moments[23*w*h : 24*w*h]
	if ch[0] != 0 || ch[15*w+13] != 0.0517578125 || ch[len(ch)-1] != 1 || moments[15*w+13] != 0 {
		t.Fatalf("corner, crossing, end %g %g %g", ch[0], ch[15*w+13], ch[len(ch)-1])
	}
	stop := errors.New("tile failed")
	bad, err := p.KeyframeTiles(w, h, tile, func(x, y int) ([]float32, error) {
		if x != 0 {
			return nil, stop
		}
		return make([]float32, 48*tile*tile), nil
	})
	if !errors.Is(err, stop) || bad != nil {
		t.Fatalf("partial keyframe of length %d, error %v", len(bad), err)
	}
}
