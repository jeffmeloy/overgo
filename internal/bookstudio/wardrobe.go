package bookstudio

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

type wardrobeEdit struct {
	Garment artifact.ID   `json:"garment" says:"Front view of the garment cropped to fit, as a PNG cutout or JPEG. Use transparent areas for the neckline and gaps."`
	Fit     [][]MaskPoint `json:"fit,omitzero" says:"Optional four corners per visible mask key, clockwise from top left, in fractions of the frame. Omit to use the tracked boxes."`
}

type garmentPose [4]MaskPoint

func (st *Studio) wardrobeFrames(ctx context.Context, dir string, e wardrobeEdit, stream *maskStream) (func(), error) {
	data, kind, err := st.file(ctx, e.Garment)
	if err != nil || kind != media.PNGMediaType && kind != "image/jpeg" {
		return nil, errors.Join(err, errors.New("choose a PNG or JPEG garment image"))
	}
	pic, err := editImage(data)
	if err != nil {
		return nil, err
	}
	s := stream.selection
	poses := make([]garmentPose, len(s.Keys))
	fit := e.Fit
	for i, key := range s.Keys {
		if key.Occluded {
			continue
		}
		if len(e.Fit) == 0 {
			stroke := key.Strokes[0]
			if stroke.Tool != "box" {
				return nil, errors.New("start each visible mask with a box or supply the garment corners")
			}
			a, b := stroke.Points[0], stroke.Points[1]
			poses[i] = garmentPose{a, {b.X, a.Y}, b, {a.X, b.Y}}
		} else {
			if len(fit) == 0 || len(fit[0]) != 4 {
				return nil, errors.New("choose four garment corners for each visible mask")
			}
			poses[i] = garmentPose(fit[0])
			fit = fit[1:]
		}
		if _, err := poses[i].projection(); err != nil {
			return nil, err
		}
	}
	if len(fit) != 0 {
		return nil, errors.New("omit garment corners for hidden frames")
	}
	cloth := image.NewRGBA(pic.Bounds())
	draw.Draw(cloth, cloth.Rect, pic, pic.Bounds().Min, draw.Src)
	// Hold one exposure across the shot. A passing hand must not re-light
	// the rest of the garment. Use only covered pixels to meter the light.
	light := -1
	return stream.performance(ctx, dir, func(out *image.NRGBA, now *image.Gray, mask *image.Alpha, _ image.Rectangle) error {
		i, f := s.interval(float64(stream.index) / float64(stream.shape.Frames))
		pose := poses[i]
		if f > 0 {
			for j, p := range pose {
				q := poses[i+1][j]
				pose[j] = MaskPoint{p.X + f*(q.X-p.X), p.Y + f*(q.Y-p.Y)}
			}
		}
		edges, err := pose.projection()
		if err != nil {
			return err
		}
		var total, weight int64
		for j, a := range mask.Pix {
			if a == 0 {
				continue
			}
			x, y := j%mask.Stride, j/mask.Stride
			p := MaskPoint{(float64(x) + media.RasterSampleCenter) / float64(mask.Rect.Dx()), (float64(y) + media.RasterSampleCenter) / float64(mask.Rect.Dy())}
			top, right, bottom, left := edges[0].at(p), edges[1].at(p), edges[2].at(p), edges[3].at(p)
			if min(top, right, bottom, left) < 0 {
				continue
			}
			c := sampleCutout(cloth, left/(left+right), top/(top+bottom))
			out.SetNRGBA(x, y, c)
			if light < 0 {
				weight += int64(c.A)
				total += int64(c.A) * int64(now.Pix[j])
			}
		}
		if light < 0 {
			if weight == 0 {
				return errors.New("the garment does not cover the first visible mask")
			}
			light = int((total + weight/2) / weight)
		}
		for j, y := range now.Pix {
			if out.Pix[4*j+3] == 0 {
				continue
			}
			delta := int(y) - light
			for k := 4 * j; k < 4*j+3; k++ {
				out.Pix[k] = uint8(min(255, max(0, int(out.Pix[k])+delta)))
			}
		}
		return nil
	}), nil
}

// Each side vanishes on one texture boundary. Scale all four line
// equations to one at the diagonal intersection, the image of the
// garment centre. Ratios of opposite sides then give perspective-correct
// coordinates even when one shoulder is farther from the camera.
type garmentEdge struct{ x, y, c float64 }

func (e garmentEdge) at(p MaskPoint) float64 { return e.x*p.X + e.y*p.Y + e.c }

func (q garmentPose) projection() ([4]garmentEdge, error) {
	var sides [4]garmentEdge
	line := func(a, b MaskPoint) garmentEdge { return garmentEdge{a.Y - b.Y, b.X - a.X, a.X*b.Y - a.Y*b.X} }
	for i, p := range q {
		edge := line(p, q[(i+1)%4])
		if min(p.X, p.Y) < 0 || max(p.X, p.Y) > 1 || edge.at(q[(i+2)%4]) <= 0 || edge.at(q[(i+3)%4]) <= 0 {
			return sides, errors.New("choose a convex garment outline clockwise inside the frame")
		}
		sides[i] = edge
	}
	d := line(q[1], q[3])
	t := d.at(q[0]) / (d.at(q[0]) - d.at(q[2]))
	centre := MaskPoint{q[0].X + t*(q[2].X-q[0].X), q[0].Y + t*(q[2].Y-q[0].Y)}
	for i, e := range sides {
		scale := e.at(centre)
		if !(scale > 0) {
			return sides, errors.New("garment outline collapses at the centre")
		}
		sides[i] = garmentEdge{e.x / scale, e.y / scale, e.c / scale}
	}
	return sides, nil
}

// Interpolate premultiplied colours to keep transparent cutout edges
// from bleeding into the picture. The compositor needs straight alpha.
func sampleCutout(pic *image.RGBA, u, v float64) color.NRGBA {
	axis := func(t float64, n int) (int, int, float64) {
		p := max(0, t*float64(n)-media.RasterSampleCenter)
		return int(p), min(int(p)+1, n-1), p - float64(int(p))
	}
	x, r, dx := axis(u, pic.Rect.Dx())
	y, b, dy := axis(v, pic.Rect.Dy())
	a0, a1, b0, b1 := pic.RGBAAt(x, y), pic.RGBAAt(r, y), pic.RGBAAt(x, b), pic.RGBAAt(r, b)
	mix := func(p, q, r, s uint8) float64 {
		return (1-dy)*((1-dx)*float64(p)+dx*float64(q)) + dy*((1-dx)*float64(r)+dx*float64(s))
	}
	alpha := mix(a0.A, a1.A, b0.A, b1.A)
	opacity := uint8(math.Round(alpha))
	if opacity == 0 {
		return color.NRGBA{}
	}
	straight := func(p, q, r, s uint8) uint8 { return uint8(math.Round(math.MaxUint8 * mix(p, q, r, s) / alpha)) }
	return color.NRGBA{R: straight(a0.R, a1.R, b0.R, b1.R), G: straight(a0.G, a1.G, b0.G, b1.G), B: straight(a0.B, a1.B, b0.B, b1.B), A: opacity}
}
