package bookstudio

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/draw"
	"io"
	"math"
	"strconv"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

type characterEdit struct {
	Presenter string    `json:"presenter" says:"Saved presenter ID with a ready portrait or cast card."`
	Consent   bool      `json:"likeness_consent" says:"Confirm permission to replace this performer and use the selected likeness."`
	Neutral   int       `json:"neutral" says:"Zero-based visible frame with open eyes and a relaxed, closed mouth."`
	Source    faceMarks `json:"source" says:"Feature centres in the neutral frame, as fractions of the full frame."`
	Portrait  faceMarks `json:"portrait" says:"Corresponding centres as fractions of the saved portrait."`
}

type faceMarks struct {
	Left  MaskPoint `json:"left" says:"Screen-left eye."`
	Right MaskPoint `json:"right" says:"Screen-right eye."`
	Mouth MaskPoint `json:"mouth"`
}

func (f *Film) characterPortrait(e characterEdit) (artifact.ID, error) {
	p := f.Production.presenter(e.Presenter)
	if p == nil || !e.Consent || p.Portrait.Valid() && !p.LikenessConsent {
		return artifact.ID{}, errors.New("choose a saved presenter and confirm permission for both likenesses")
	}
	if p.Character != "" {
		if f.Script.character(p.Character) == nil {
			return artifact.ID{}, errors.New("choose an existing cast card")
		}
		made, err := f.picture(Picture{Of: p.Character, Outfit: p.Outfit})
		if err != nil {
			return artifact.ID{}, err
		}
		if !made.File.Valid() {
			return artifact.ID{}, errors.New("make the cast picture first")
		}
		return made.File, nil
	}
	id, _, _, err := f.presenterPicture(p)
	if err != nil || !id.Valid() {
		return artifact.ID{}, errors.Join(err, errors.New("make the selected portrait first"))
	}
	return id, nil
}

// The three points span the face. Coordinates in that basis let the eyes
// and lips correspond even when the two portraits have different proportions.
type facePose struct {
	left, right, mouth image.Point
}

func (m faceMarks) pixels(size image.Point) (facePose, error) {
	point := func(p MaskPoint) image.Point {
		return image.Pt(int(math.Floor(p.X*float64(size.X))), int(math.Floor(p.Y*float64(size.Y))))
	}
	f := facePose{point(m.Left), point(m.Right), point(m.Mouth)}
	// Feature centres must be inside the canvas. A missing point
	// decodes to the upper left corner.
	r := image.Rectangle{Min: image.Pt(1, 1), Max: size}
	if !f.left.In(r) || !f.right.In(r) || !f.mouth.In(r) ||
		f.left.X >= f.mouth.X || f.right.X <= f.mouth.X || f.mouth.Y <= max(f.left.Y, f.right.Y) {
		return facePose{}, errors.New("mark the eyes from left to right and the mouth below them on a frontal face")
	}
	return f, nil
}

func (st *Studio) characterFrames(ctx context.Context, f *Film, dir string, e characterEdit, stream *maskStream) (func(), error) {
	id, err := f.characterPortrait(e)
	if err != nil {
		return nil, err
	}
	data, kind, err := st.file(ctx, id)
	if err != nil || kind != media.PNGMediaType && kind != "image/jpeg" {
		return nil, errors.Join(err, errors.New("choose a PNG or JPEG portrait"))
	}
	pic, err := editImage(data)
	if err != nil {
		return nil, err
	}
	dst, err := e.Portrait.pixels(pic.Bounds().Size())
	if err != nil {
		return nil, err
	}
	grid := stream.shape
	if grid.Width > artifact.MaxContentBytes/4/grid.Height || e.Neutral < 0 || e.Neutral >= grid.Frames {
		return nil, errors.New("choose a neutral frame within the clip and an RGBA canvas that fits one file")
	}
	size := image.Pt(grid.Width, grid.Height)
	src, err := e.Source.pixels(size)
	if err != nil {
		return nil, err
	}
	mask, base := stream.selection.raster(float64(e.Neutral)/float64(grid.Frames), size.X, size.Y)
	for _, p := range []image.Point{src.left, src.right, src.mouth} {
		if mask.AlphaAt(p.X, p.Y).A == 0 {
			return nil, errors.New("select both eyes and the mouth on the neutral frame")
		}
	}
	path, err := media.FFmpeg()
	if err != nil {
		return nil, err
	}
	decode := func(ctx context.Context, sink io.Writer, filter string, count int) error {
		var log processcontrol.TailWriter
		r, err := processcontrol.Run(ctx, processcontrol.Command{Path: path, Dir: dir, Stdout: sink, Stderr: &log,
			Args: []string{"-v", "error", "-i", "source.mp4", "-vf", filter, "-frames:v", strconv.Itoa(count), "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"}})
		if err != nil || r.ExitCode != 0 || r.StdoutBytes != int64(count)*int64(size.X*size.Y) {
			return errors.Join(err, fmt.Errorf("failed to read %d performance frames: %s", count, log.Tail()))
		}
		return nil
	}
	var rest bytes.Buffer
	if err := decode(ctx, &rest, fmt.Sprintf("select=eq(n\\,%d)", e.Neutral), 1); err != nil {
		return nil, err
	}
	portrait := image.NewNRGBA(pic.Bounds())
	draw.Draw(portrait, portrait.Rect, pic, pic.Bounds().Min, draw.Src)
	out := image.NewNRGBA(mask.Rect)
	current := image.NewGray(mask.Rect)
	neutral := &image.Gray{Pix: rest.Bytes(), Stride: size.X, Rect: mask.Rect}

	// Stream one plane per frame and avoid buffering an uncompressed movie.
	read, write := io.Pipe()
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = write.CloseWithError(decode(ctx, write, "null", grid.Frames))
	}()
	stream.render = func(mask *image.Alpha, box image.Rectangle) ([]byte, error) {
		if _, err := io.ReadFull(read, current.Pix); err != nil {
			return nil, errors.Join(err, errors.New("incomplete performance frame"))
		}
		// An exit failure after the last complete plane is still a failure.
		if stream.index+1 == grid.Frames {
			if _, err := io.Copy(io.Discard, read); err != nil {
				return nil, err
			}
		}
		clear(out.Pix)
		if bytes.IndexByte(mask.Pix, 255) >= 0 {
			pose := src.track(neutral, current, mask, base, box)
			pose.transfer(out, mask, current, neutral, portrait, src, dst)
		}
		return out.Pix, nil
	}
	return func() { cancel(); _ = read.Close(); <-done }, nil
}

// Reacquire against the neutral frame, never against a previous edit. The
// tracked box supplies large displacements. Search at most half the eye
// separation either way so one eye cannot lock onto its neighbour. Ignore
// erased foreground, and use the box prediction when the eye is hidden.
func (f facePose) track(rest, now *image.Gray, mask *image.Alpha, base, box image.Rectangle) facePose {
	predict := func(p image.Point) image.Point {
		if base.Empty() || box.Empty() {
			return p
		}
		return box.Min.Add(image.Pt((p.X-base.Min.X)*box.Dx()/base.Dx(), (p.Y-base.Min.Y)*box.Dy()/base.Dy()))
	}
	span := f.right.X - f.left.X
	findEye := func(p image.Point) image.Point {
		centre := predict(p)
		best := centre
		window := image.Rect(centre.X-span/2, centre.Y-span/2, centre.X+span/2+1, centre.Y+span/2+1)
		dist := func(p image.Point) int { d := p.Sub(centre); return d.X*d.X + d.Y*d.Y }
		if mask.AlphaAt(centre.X, centre.Y).A == 0 {
			return best
		}
		// Match a half-eye-spacing square. Coarse-to-fine refinement
		// doubles sampling density until the final single-pixel step.
		radius := max(1, min(span/4, rest.Rect.Dy()/2))
		limit := span / 2
		for step := max(1, span/16); ; step = max(1, step/2) {
			limit = limit / step * step
			anchor := best
			cost := math.Inf(1)
			for dy := -limit; dy <= limit; dy += step {
				for dx := -limit; dx <= limit; dx += step {
					q := anchor.Add(image.Pt(dx, dy))
					if !q.In(window) {
						continue
					}
					var total, n int
					for y := -radius; y <= radius; y += step {
						for x := -radius; x <= radius; x += step {
							a, b := p.Add(image.Pt(x, y)), q.Add(image.Pt(x, y))
							if !a.In(rest.Rect) || mask.AlphaAt(b.X, b.Y).A == 0 {
								continue
							}
							d := int(rest.GrayAt(a.X, a.Y).Y) - int(now.GrayAt(b.X, b.Y).Y)
							total += max(d, -d)
							n++
						}
					}
					side := 2*radius/step + 1
					if 2*n < side*side {
						continue
					}
					if score := float64(total) / float64(n); score < cost || score == cost && dist(q) < dist(best) {
						best, cost = q, score
					}
				}
			}
			if step == 1 {
				break
			}
			limit = step
		}
		return best
	}
	left, right := findEye(f.left), findEye(f.right)
	// A blink can shift the best match of one eye by a few pixels.
	// Keep scale tied to the tracked box. Preserve the observed centre
	// and roll, so this disagreement cannot pump the whole face.
	prediction := predict(f.right).Sub(predict(f.left))
	if right.X <= left.X {
		left, right = predict(f.left), predict(f.right)
	} else {
		d := right.Sub(left)
		scale := math.Hypot(float64(prediction.X), float64(prediction.Y)) / math.Hypot(float64(d.X), float64(d.Y))
		span := image.Pt(int(math.Round(float64(d.X)*scale)), int(math.Round(float64(d.Y)*scale)))
		left = left.Add(right).Sub(span).Div(2)
		right = left.Add(span)
	}
	// Carry the neutral mouth by the similarity transform of the eyes.
	a, b := f.right.Sub(f.left), right.Sub(left)
	z := complex(float64(b.X), float64(b.Y)) / complex(float64(a.X), float64(a.Y))
	d := f.mouth.Sub(f.left)
	v := complex(float64(d.X), float64(d.Y)) * z
	return facePose{left, right, left.Add(image.Pt(int(math.Round(real(v))), int(math.Round(imag(v)))))}
}

func (f facePose) transfer(out *image.NRGBA, mask *image.Alpha, now, rest *image.Gray, portrait *image.NRGBA, source, target facePose) {
	eyes, lip := f.right.Sub(f.left), f.mouth.Sub(f.left)
	det := float64(eyes.X*lip.Y - eyes.Y*lip.X)
	if det <= 0 {
		return
	}
	at := func(face facePose, u, v float64) image.Point {
		a, b := face.right.Sub(face.left), face.mouth.Sub(face.left)
		return face.left.Add(image.Pt(int(math.Round(u*float64(a.X)+v*float64(b.X))), int(math.Round(u*float64(a.Y)+v*float64(b.Y)))))
	}
	// Match the light on both cheeks. Use their interpolated level as
	// the local white point for the mouth, so an open mouth replaces
	// the portrait's closed lip line instead of drawing a second one.
	cheek := func(side int) (float64, [3]float64) {
		point := func(g facePose) image.Point {
			return g.mouth.Add(image.Pt(side*(g.right.X-g.left.X)/2, -(g.mouth.Y-g.left.Y)/4))
		}
		p, q := point(source), point(target)
		c := portrait.NRGBAAt(q.X, q.Y)
		return max(1, float64(rest.GrayAt(p.X, p.Y).Y)), [3]float64{float64(c.R), float64(c.G), float64(c.B)}
	}
	left, lc := cheek(-1)
	right, rc := cheek(1)
	colour := portrait.NRGBAAt(target.mouth.X, target.mouth.Y)
	lips := [3]float64{float64(colour.R), float64(colour.G), float64(colour.B)}
	for i, alpha := range mask.Pix {
		if alpha == 0 {
			continue
		}
		x, y := i%mask.Stride-f.left.X, i/mask.Stride-f.left.Y
		u, v := float64(x*lip.Y-y*lip.X)/det, float64(eyes.X*y-eyes.Y*x)/det
		q := at(target, u, v)
		c := portrait.NRGBAAt(q.X, q.Y)
		// Fade eyelid changes to zero at a quarter of the eye spacing.
		square := func(x float64) float64 { return x * x }
		eye := min(square(u), square(u-1)) + square(v)
		mx, my := float64(x-lip.X)/float64(eyes.X), float64(y-lip.Y)/float64(eyes.X)
		mouth := square(mx*2) + square(my*3)
		if mouth < 1 {
			t := mx + 0.5
			luma := float64(now.Pix[i]) / ((1-t)*left + t*right)
			weight := min(1, 2*(1-mouth))
			for ch, ptr := range []*uint8{&c.R, &c.G, &c.B} {
				skin := (1-t)*lc[ch] + t*rc[ch]
				// Anchor midtones in the portrait's lip colour. Keep
				// highlights at cheek level and the open cavity dark.
				value := lips[ch]*min(1, 2*luma) + (skin-lips[ch])*min(1, max(0, 2*luma-1))
				*ptr = uint8(math.Round((1-weight)*float64(*ptr) + weight*min(255, value)))
			}
		} else if weight := 1 - eye*16; weight > 0 {
			p := at(source, u, v)
			if p.In(rest.Rect) {
				delta := int(math.Round(weight * float64(int(now.Pix[i])-int(rest.GrayAt(p.X, p.Y).Y))))
				add := func(x uint8) uint8 { return uint8(min(255, max(0, int(x)+delta))) }
				c.R, c.G, c.B = add(c.R), add(c.G), add(c.B)
			}
		}
		out.SetNRGBA(i%mask.Stride, i/mask.Stride, c)
	}
}
