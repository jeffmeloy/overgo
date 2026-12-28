package bookstudio

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/draw"
	"image/png"
	"math"
	"reflect"
	"slices"
	"sort"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// TrackedSelection stays with the immutable source through cuts, retakes and
// mode changes. Times are fractions of the source duration, independent of
// the project's sample rate and of the (possibly variable) video frame rate.
type TrackedSelection struct {
	Grow      int            `json:"grow,omitzero" says:"Expand positive or shrink negative source pixels over a square before feathering a still mask."`
	Raster    artifact.ID    `json:"raster,omitzero" says:"Source-sized grayscale PNG. White selects pixels, black protects them. Strokes apply on top."`
	Source    artifact.ID    `json:"source"`
	Label     string         `json:"label"`
	Still     bool           `json:"still,omitzero"`
	From      float64        `json:"from" says:"Inclusive fraction of the source duration. Zero for a still."`
	To        float64        `json:"to" says:"Exclusive fraction of the source duration. One for a still."`
	Keys      []MaskKeyframe `json:"keys"`
	Inverted  bool           `json:"inverted,omitzero" says:"Edit the complement of the still mask."`
	Feather   int            `json:"feather,omitzero" says:"Still mask feather radius in source pixels."`
	Reference artifact.ID    `json:"reference,omitzero" says:"Replacement picture for the still edit."`
}

// An occlusion clears the mask until the next visible keyframe. Never
// interpolate a mask across it onto the foreground.
type MaskKeyframe struct {
	At       float64      `json:"at" says:"Fraction of the source duration."`
	Occluded bool         `json:"occluded,omitzero"`
	Strokes  []MaskStroke `json:"strokes,omitzero"`
}

type MaskStroke struct {
	Subtract bool        `json:"subtract,omitzero" says:"Cut a polygon or ellipse out of a still selection."`
	Tool     string      `json:"tool" says:"Box or paint to start, then paint or erase. Stills also take polygons and ellipses. Video keyframes can end with protect strokes for independently moving foreground."`
	Width    float64     `json:"width,omitzero" says:"Brush diameter as a fraction of the shorter side."`
	Points   []MaskPoint `json:"points" says:"Fractions of source width and height from the top left."`
}

type MaskPoint struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// A frame moves the final coverage, including feathering, in integer pixels.
// Keep the editable strokes on the original. Recompute at approval so a
// preview cannot substitute its own mask or a different canvas size.
func (st *Studio) frameSelection(ctx context.Context, s *TrackedSelection, edges media.CanvasExtension, source, picture artifact.ID, production *Production) (string, error) {
	w, h, err := st.selectionShape(ctx, source, true)
	if err != nil {
		return "", err
	}
	keep, canvas, err := edges.Frame(image.Rect(0, 0, w, h))
	if err != nil {
		return "", err
	}
	if production != nil {
		width, height, err := st.selectionShape(ctx, picture, true)
		if err != nil {
			return "", err
		}
		if canvas.Size() != image.Pt(width, height) {
			return "", errors.New("the framed picture does not match its margins")
		}
		if slices.ContainsFunc(production.Selections, func(a TrackedSelection) bool { return a.Source == picture }) {
			return "", nil
		}
	}
	if s == nil {
		return "", nil
	}
	mask, err := st.selectionMask(ctx, *s, 0, w, h)
	if err != nil {
		return "", err
	}
	if !media.SelectionBounds(mask).In(keep) || s.Reference == picture && picture.Valid() {
		return "The selection stays with the original image.", nil
	}
	if production != nil {
		layer := image.NewGray(canvas)
		from := &image.Gray{Pix: mask.Pix, Stride: mask.Stride, Rect: mask.Rect}
		draw.Draw(layer, canvas, from, image.Pt(-edges.Left, -edges.Top), draw.Src)
		id, err := st.keepPicture(ctx, layer)
		if err != nil {
			return "", err
		}
		production.Selections = append(production.Selections, TrackedSelection{Source: picture, Label: s.Label, Still: true, To: 1, Reference: s.Reference, Raster: id, Keys: []MaskKeyframe{{}}})
	}
	return "The saved selection fits and will also be available on this version.", nil
}

func (st *Studio) checkSelections(ctx context.Context, selections, before []TrackedSelection) error {
	known := make(map[artifact.ID]TrackedSelection, len(before))
	for _, old := range before {
		known[old.Source] = old
	}
	seen := make(map[artifact.ID]bool, len(selections))
	for _, s := range selections {
		if seen[s.Source] || !s.Source.Valid() {
			return errors.New("choose one selection per source")
		}
		seen[s.Source] = true
		if reflect.DeepEqual(known[s.Source], s) {
			continue
		}
		if err := s.check(); err != nil {
			return err
		}
		width, height, err := st.selectionShape(ctx, s.Source, s.Still)
		if err != nil {
			return err
		}
		if s.Grow < -max(width, height) || s.Grow > max(width, height) {
			return errors.New("keep the mask growth radius within the longer side of the picture")
		}
		if s.Feather > min(width, height) {
			return errors.New("keep the feather radius within the shorter side of the image")
		}
		if s.Reference.Valid() {
			if _, _, err := st.selectionShape(ctx, s.Reference, true); err != nil {
				return errors.Join(errors.New("choose a replacement picture"), err)
			}
		}
		for _, key := range s.Keys {
			if key.Occluded {
				continue
			}
			mask, err := st.selectionMask(ctx, s, key.At, width, height)
			if err != nil {
				return err
			}
			if !slices.ContainsFunc(mask.Pix, func(a byte) bool { return a != 0 }) {
				return errors.New("an empty mask must be marked hidden or corrected")
			}
		}
	}
	return nil
}

func (st *Studio) selectionShape(ctx context.Context, source artifact.ID, still bool) (int, int, error) {
	data, kind, err := st.file(ctx, source)
	if err != nil {
		return 0, 0, err
	}
	var width, height int
	switch {
	case still && (kind == media.PNGMediaType || kind == "image/jpeg"):
		cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
		if err != nil {
			return 0, 0, err
		}
		width, height = cfg.Width, cfg.Height
	case !still && kind == media.MP4MediaType:
		shape, err := media.DecodeMP4Shape(data)
		if err != nil {
			return 0, 0, err
		}
		width, height = shape.Width, shape.Height
	default:
		return 0, 0, errors.New("select a PNG, JPEG or MP4 source")
	}
	// A mask occupies one byte per source pixel. Bound the allocation
	// before trusting dimensions from the file header.
	if width <= 0 || height <= 0 || height > artifact.MaxContentBytes/width {
		return 0, 0, errors.New("the mask exceeds the size of one stored file")
	}

	return width, height, nil
}

func (s TrackedSelection) check() error {
	if s.Feather < 0 || !s.Still && (s.Feather != 0 || s.Grow != 0 || s.Inverted || s.Reference.Valid() || s.Raster.Valid()) {
		return errors.New("use raster masks, growth, feather, invert and a separate replacement picture only on stills")
	}
	if s.Reference.Valid() && s.Reference == s.Source {
		return errors.New("choose a different replacement picture")
	}
	if s.From < 0 || s.To > 1 || s.From >= s.To || len(s.Keys) == 0 ||
		s.Still && (s.From != 0 || s.To != 1 || len(s.Keys) != 1 || s.Keys[0].At != 0) {
		return errors.New("select a range within the source and draw a mask")
	}
	last, visible := -1.0, s.Raster.Valid()
	for _, k := range s.Keys {
		if k.At < s.From || k.At >= s.To || k.At <= last {
			return errors.New("place distinct keyframes in order inside the selection")
		}
		last = k.At
		if k.Occluded != (len(k.Strokes) == 0 && !s.Raster.Valid()) {
			return errors.New("draw a mask on visible keyframes only")
		}
		for i, stroke := range k.Strokes {
			visible = true
			p := stroke.Points
			for _, point := range p {
				if point.X < 0 || point.X > 1 || point.Y < 0 || point.Y > 1 {
					return errors.New("keep the mask inside the picture")
				}
			}
			if stroke.Tool == "ellipse" || stroke.Tool == "polygon" {
				if !s.Still || stroke.Width != 0 || stroke.Subtract && i == 0 && !s.Raster.Valid() {
					return errors.New("draw a still selection before cutting a shape from it")
				}
				if stroke.Tool == "ellipse" && (len(p) != 2 || p[0].X >= p[1].X || p[0].Y >= p[1].Y) {
					return errors.New("draw an ellipse between two opposite corners")
				}
				if stroke.Tool == "polygon" && len(p) < 3 {
					return errors.New("draw a polygon with at least three vertices")
				}
				continue
			}
			if stroke.Subtract {
				return errors.New("only polygons and ellipses support shape subtraction")
			}
			if stroke.Tool == "box" && i == 0 && stroke.Width == 0 && len(p) == 2 && p[0].X < p[1].X && p[0].Y < p[1].Y {
				continue
			}
			if stroke.Tool == "protect" {
				if s.Still || i == 0 {
					return errors.New("draw a video subject before protecting the foreground")
				}
			} else if i > 0 && k.Strokes[i-1].Tool == "protect" {
				return errors.New("place foreground protection after all subject corrections")
			} else if stroke.Tool != "paint" && !((i > 0 || s.Raster.Valid()) && stroke.Tool == "erase") {
				return errors.New("start with a box or paint, then paint or erase with a brush")
			}
			if len(p) == 0 || stroke.Width <= 0 || stroke.Width > 1 {
				return errors.New("use a brush path with a diameter within the shorter side")
			}
		}
	}
	if !visible {
		return errors.New("draw a mask on at least one visible keyframe")
	}
	return nil
}

// selectionMask resolves any saved layer before applying the editable strokes.
func (st *Studio) selectionMask(ctx context.Context, s TrackedSelection, at float64, width, height int) (*image.Alpha, error) {
	if !s.Raster.Valid() {
		return s.MaskAt(at, width, height), nil
	}
	data, kind, err := st.file(ctx, s.Raster)
	if err != nil {
		return nil, err
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil || kind != media.PNGMediaType || cfg.Width != width || cfg.Height != height {
		return nil, errors.Join(err, errors.New("choose a grayscale PNG matching the source dimensions"))
	}
	pic, err := editImage(data)
	if err != nil {
		return nil, err
	}
	layer := image.NewAlpha(pic.Bounds())
	for y := range height {
		for x := range width {
			r, g, b, a := pic.At(x, y).RGBA()
			if r != g || g != b || a != 0xffff {
				return nil, errors.New("choose an opaque grayscale PNG for the mask")
			}
			layer.Pix[y*layer.Stride+x] = byte((r + 128) / 257)
		}
	}
	s.drawOn(at, layer)
	s.finishMask(layer)
	return layer, nil
}

// MaskAt rasterizes a checked selection at a source time fraction (zero for
// a still). Opaque pixels take the edit. The range, hidden intervals and
// stroke order match the viewer. Sample at pixel centres before feathering.
func (s TrackedSelection) MaskAt(at float64, width, height int) *image.Alpha {
	mask, _ := s.raster(at, width, height)
	if s.Still {
		s.finishMask(mask)
	}
	return mask
}

// Clip each axis at the image edge. A monotone queue keeps the extreme
// alpha in the moving window. Feather only after both square passes.
func (s TrackedSelection) finishMask(mask *image.Alpha) {
	if s.Grow == 0 && s.Feather == 0 {
		return
	}
	w, h := mask.Rect.Dx(), mask.Rect.Dy()
	line := make([]byte, max(w, h))
	var queue []int
	if s.Grow != 0 {
		queue = make([]int, len(line))
	}
	pass := func(count, length, step, stride, radius int, average bool) {
		for i := range count {
			p := mask.Pix[i*stride:]
			sum, left, right := 0, 0, 0
			head, tail := 0, 0
			for x := range length {
				for right < length && right <= x+radius {
					v := p[right*step]
					if average {
						sum += int(v)
					} else {
						for tail > head {
							last := p[queue[tail-1]*step]
							if s.Grow > 0 && last > v || s.Grow < 0 && last < v {
								break
							}
							tail--
						}
						queue[tail] = right
						tail++
					}
					right++
				}
				if !average {
					if queue[head] < x-radius {
						head++
					}
					line[x] = p[queue[head]*step]
					continue
				}
				if left < x-radius {
					sum -= int(p[left*step])
					left++
				}
				n := right - left
				line[x] = byte((sum + n/2) / n)
			}
			for x := range length {
				p[x*step] = line[x]
			}
		}
	}
	if s.Grow != 0 {
		r := max(s.Grow, -s.Grow)
		pass(h, w, 1, mask.Stride, r, false)
		pass(w, h, mask.Stride, 1, r, false)
	}
	if s.Feather > 0 {
		pass(h, w, 1, mask.Stride, s.Feather, true)
		pass(w, h, mask.Stride, 1, s.Feather, true)
	}
}

// interval holds the last visible pose until a new visible key or a cut.
func (s TrackedSelection) interval(at float64) (int, float64) {
	if at < s.From || at >= s.To {
		return -1, 0
	}
	i := sort.Search(len(s.Keys), func(i int) bool { return s.Keys[i].At > at })
	if i == 0 || s.Keys[i-1].Occluded {
		return -1, 0
	}
	if i == len(s.Keys) || s.Keys[i].Occluded {
		return i - 1, 0
	}
	return i - 1, (at - s.Keys[i-1].At) / (s.Keys[i].At - s.Keys[i-1].At)
}

func rasterBox(p, q MaskPoint) image.Rectangle {
	pixel := func(x float64) int { return int(math.Ceil(x - media.RasterSampleCenter)) }
	return image.Rect(pixel(p.X), pixel(p.Y), pixel(q.X), pixel(q.Y))
}

// The tracked box stays whole when a brush cuts out a foreground occluder.
func (s TrackedSelection) raster(at float64, width, height int) (*image.Alpha, image.Rectangle) {
	mask := image.NewAlpha(image.Rect(0, 0, width, height))
	return mask, s.drawOn(at, mask)
}

func (s TrackedSelection) drawOn(at float64, mask *image.Alpha) image.Rectangle {
	var box image.Rectangle
	width, height := mask.Rect.Dx(), mask.Rect.Dy()
	i, f := s.interval(at)
	if i < 0 {
		return box
	}
	a := s.Keys[i]
	// Invert the subject before applying foreground protection. Hidden
	// frames returned above stay empty, even in a background edit.
	paint, erase := uint8(255), uint8(0)
	fill := image.Opaque
	if s.Inverted {
		for i, v := range mask.Pix {
			mask.Pix[i] = 255 - v
		}
		fill = image.Transparent
		paint, erase = erase, paint
	}
	var target []MaskStroke
	if f > 0 {
		target = s.Keys[i+1].Strokes
	}
	var dx, dy float64
	w, h := float64(width), float64(height)
	moved := func(p MaskPoint) MaskPoint {
		return MaskPoint{min(1, max(0, p.X+dx)) * w, min(1, max(0, p.Y+dy)) * h}
	}
	// The subject and foreground each move with their first stroke.
	// Without a matching anchor in the next pose, hold position.
	for j, stroke := range a.Strokes {
		if j == 0 || stroke.Tool == "protect" && a.Strokes[j-1].Tool != "protect" {
			dx, dy = 0, 0
			if j > 0 {
				for len(target) > 0 && target[0].Tool != "protect" {
					target = target[1:]
				}
			}
			if len(target) > 0 {
				p, q := stroke.Points[0], target[0].Points[0]
				dx, dy = (q.X-p.X)*f, (q.Y-p.Y)*f
			}
		}
		p := moved(stroke.Points[0])
		if stroke.Tool == "box" {
			r := stroke.Points[1]
			q := moved(r)
			if len(target) > 0 && target[0].Tool == "box" {
				to := target[0].Points[1]
				q = MaskPoint{(r.X + (to.X-r.X)*f) * w, (r.Y + (to.Y-r.Y)*f) * h}
			}
			box = rasterBox(p, q)
			draw.Draw(mask, box, fill, image.Point{}, draw.Src)
			continue
		}
		alpha := paint
		if stroke.Tool == "erase" || stroke.Subtract {
			alpha = erase
		} else if stroke.Tool == "protect" {
			alpha = 0
		}
		if stroke.Tool == "ellipse" || stroke.Tool == "polygon" {
			fillShape(mask, stroke, alpha)
			continue
		}
		radius := stroke.Width * min(w, h) / 2
		for _, v := range stroke.Points {
			q := moved(v)
			paintSegment(mask, p, q, radius, alpha)
			p = q
		}
	}
	if s.Inverted {
		box = mask.Rect
	}
	return box
}

// Fill between successive scanline crossings. Count a vertex only on
// the lower-inclusive edge so a folded lasso follows the even-odd rule.
func fillShape(mask *image.Alpha, stroke MaskStroke, alpha byte) {
	w, h := float64(mask.Rect.Dx()), float64(mask.Rect.Dy())
	points := make([]MaskPoint, len(stroke.Points))
	top, bottom := h, 0.0
	for i, p := range stroke.Points {
		points[i] = MaskPoint{p.X * w, p.Y * h}
		top, bottom = min(top, points[i].Y), max(bottom, points[i].Y)
	}
	crossings := make([]float64, 0, len(points))
	for y := int(math.Ceil(top - media.RasterSampleCenter)); float64(y)+media.RasterSampleCenter < bottom; y++ {
		at := float64(y) + media.RasterSampleCenter
		crossings = crossings[:0]
		if stroke.Tool == "ellipse" {
			middle := (points[0].X + points[1].X) / 2
			v := 2*(at-top)/(bottom-top) - 1
			dx := (points[1].X - points[0].X) / 2 * math.Sqrt(max(0, 1-v*v))
			crossings = append(crossings, middle-dx, middle+dx)
		} else {
			prev := points[len(points)-1]
			for _, p := range points {
				if (prev.Y > at) != (p.Y > at) {
					crossings = append(crossings, prev.X+(at-prev.Y)*(p.X-prev.X)/(p.Y-prev.Y))
				}
				prev = p
			}
			slices.Sort(crossings)
		}
		for i := 1; i < len(crossings); i += 2 {
			left := int(math.Ceil(crossings[i-1] - media.RasterSampleCenter))
			for x := left; float64(x)+media.RasterSampleCenter < crossings[i]; x++ {
				mask.Pix[y*mask.Stride+x] = alpha
			}
		}
	}
}

// The nearest point on the segment includes its round caps. A click has
// coincident ends and paints one disc.
func paintSegment(mask *image.Alpha, p, q MaskPoint, radius float64, alpha uint8) {
	box := image.Rect(int(min(p.X, q.X)-radius), int(min(p.Y, q.Y)-radius),
		int(math.Ceil(max(p.X, q.X)+radius)), int(math.Ceil(max(p.Y, q.Y)+radius))).Intersect(mask.Rect)
	dx, dy := q.X-p.X, q.Y-p.Y
	squared := dx*dx + dy*dy
	for y := box.Min.Y; y < box.Max.Y; y++ {
		for x := box.Min.X; x < box.Max.X; x++ {
			u, v := float64(x)+media.RasterSampleCenter-p.X, float64(y)+media.RasterSampleCenter-p.Y
			if squared > 0 {
				t := min(1, max(0, (u*dx+v*dy)/squared))
				u, v = u-t*dx, v-t*dy
			}
			if u*u+v*v <= radius*radius {
				mask.Pix[mask.PixOffset(x, y)] = alpha
			}
		}
	}
}
