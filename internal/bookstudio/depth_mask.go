package bookstudio

import (
	"context"
	"errors"
	"image"
	"math"
	"sync"

	"overgo/internal/artifact"
)

type askDepthMask struct {
	Source artifact.ID `json:"source"`
	Start  MaskPoint   `json:"start" says:"Start of the drag in fractions of the stored picture."`
	End    MaskPoint   `json:"end" says:"End of the drag in the same coordinates."`
	Low    *float32    `json:"low,omitzero" says:"Far edge in raw inverse depth. Omit both edges to sample the drag."`
	High   *float32    `json:"high,omitzero" says:"Near edge in raw inverse depth."`
}

type depthMaskResult struct {
	Raster artifact.ID `json:"raster"`
	Min    float32     `json:"min"`
	Max    float32     `json:"max"`
	Low    float32     `json:"low"`
	High   float32     `json:"high"`
}

// Hold only the last source plane. Moving either slider repeats the fill
// without loading the model again. Serialize reads across studio sessions.
type depthPlane struct {
	mu     sync.Mutex
	source artifact.ID
	size   image.Point
	values []float32
}

func (st *Studio) depthMask(ctx context.Context, ask askDepthMask) (depthMaskResult, error) {
	var result depthMaskResult
	for _, p := range []MaskPoint{ask.Start, ask.End} {
		if !(p.X >= 0 && p.X <= 1 && p.Y >= 0 && p.Y <= 1) {
			return result, errors.New("drag inside the source picture")
		}
	}
	if (ask.Low == nil) != (ask.High == nil) || ask.Low != nil && *ask.Low > *ask.High {
		return result, errors.New("choose both depth limits in order")
	}
	if !ask.Source.Valid() || st.StillDepth == nil {
		return result, errors.New("choose a picture on a server with Depth Anything V2")
	}
	d := &st.depth
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if d.source != ask.Source {
		pic, err := st.readPicture(ctx, ask.Source)
		if err != nil {
			return result, err
		}
		values, err := st.StillDepth(pic)
		if err != nil {
			return result, err
		}
		size := pic.Bounds().Size()
		if len(values) != size.X*size.Y {
			return result, errors.New("depth plane does not fit the source picture")
		}
		d.source, d.size, d.values = ask.Source, size, values
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	mask, result, err := d.band(ask)
	if err != nil {
		return result, err
	}
	result.Raster, err = st.keepPicture(ctx, mask)
	return result, err
}

func (d *depthPlane) band(ask askDepthMask) (*image.Gray, depthMaskResult, error) {
	w, h := d.size.X, d.size.Y
	at := func(p MaskPoint) image.Point {
		return image.Pt(min(w-1, int(p.X*float64(w))), min(h-1, int(p.Y*float64(h))))
	}
	a, b := at(ask.Start), at(ask.End)
	origin := a.Y*w + a.X
	first := d.values[origin]
	r := depthMaskResult{Low: first, High: first, Min: first, Max: first}
	for _, v := range d.values {
		r.Min = min(r.Min, v)
		r.Max = max(r.Max, v)
	}
	// A diagonal crosses two pixel boundaries. Visit one axis at a time
	// so a thin drag stays four-connected even when it hits a corner.
	// Choose the same corner pixel when the drag runs in reverse.
	dx, dy := b.X-a.X, b.Y-a.Y
	sx, sy := 1, 1
	if dx < 0 {
		dx, sx = -dx, -1
	}
	if dy < 0 {
		dy, sy = -dy, -1
	}
	seed := -1
	for i, j := 0, 0; ; {
		index := a.Y*w + a.X
		v := d.values[index]
		if ask.Low == nil {
			r.Low = min(r.Low, v)
			r.High = max(r.High, v)
			seed = origin
		} else if seed < 0 && v >= *ask.Low && v <= *ask.High {
			seed = index
		}
		if a == b {
			break
		}
		x, y := (2*i+1)*dy, (2*j+1)*dx
		if x < y || x == y && sx > 0 {
			a.X += sx
			i++
		} else {
			a.Y += sy
			j++
		}
	}
	if ask.Low != nil {
		r.Low, r.High = *ask.Low, *ask.High
	}
	if seed < 0 {
		return nil, r, errors.New("include part of the drag in the depth range")
	}
	mask := image.NewGray(image.Rectangle{Max: d.size})
	// Mark on insertion to keep each pixel in just one frontier.
	frontier := []int{seed}
	var next []int
	mask.Pix[seed] = math.MaxUint8
	visit := func(i int) {
		if mask.Pix[i] == 0 && d.values[i] >= r.Low && d.values[i] <= r.High {
			mask.Pix[i] = math.MaxUint8
			next = append(next, i)
		}
	}
	for len(frontier) > 0 {
		for _, i := range frontier {
			if i%w > 0 {
				visit(i - 1)
			}
			if i%w < w-1 {
				visit(i + 1)
			}
			if i >= w {
				visit(i - w)
			}
			if i < len(mask.Pix)-w {
				visit(i + w)
			}
		}
		frontier, next = next, frontier[:0]
	}
	return mask, r, nil
}
