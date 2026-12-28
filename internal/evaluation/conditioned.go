package evaluation

import (
	"errors"
	"image"
	"math"
	"strings"
)

// SpokenWords applies the plain round-trip convention to a recorded take.
func SpokenWords(text, transcript string) (edits, words int) {
	return spokenWords(text, transcript, roundTripNormalization)
}

func spokenWords(text, transcript string, normal []TranscriptionNormalization) (int, int) {
	reference := strings.Fields(normalizeTranscription(text, normal))
	heard := strings.Fields(normalizeTranscription(transcript, normal))
	return sequenceEditDistance(reference, heard), len(reference)
}

// FrameTrace is a geometric diagnostic for flat-background object scenes.
// Contrast from the border gives a continuous weight for an object's centre
// and extent. It does not recognize people, infer depth or judge realism.
type FrameTrace struct {
	X, Radius, ColorRadius float64
	size                   image.Point
	rgb                    []uint16
}

func TraceObject(src image.Image) (FrameTrace, error) {
	if src == nil {
		return FrameTrace{}, errors.New("evaluation: no frame")
	}
	b := src.Bounds()
	if b.Empty() {
		return FrameTrace{}, errors.New("evaluation: empty frame")
	}
	var border [3]float64
	var count float64
	f := FrameTrace{size: b.Size(), rgb: make([]uint16, 0, b.Dx()*b.Dy()*len(border))}
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			r, g, blue, _ := src.At(x+b.Min.X, y+b.Min.Y).RGBA()
			pixel := [3]uint32{r, g, blue}
			for i, v := range pixel {
				f.rgb = append(f.rgb, uint16(v))
				if x == 0 || y == 0 || x == b.Dx()-1 || y == b.Dy()-1 {
					border[i] += float64(v)
				}
			}
			if x == 0 || y == 0 || x == b.Dx()-1 || y == b.Dy()-1 {
				count++
			}
		}
	}
	// Keep the original full RGB diagnostic. For zoom, also discard the
	// common brightness component so a neutral shadow cannot enlarge the toy.
	type moments struct{ mass, x, y, squares float64 }
	var rgb, color moments
	for p := range b.Dx() * b.Dy() {
		var delta [3]float64
		var brightness float64
		for i, v := range border {
			delta[i] = float64(f.rgb[p*len(border)+i]) - v/count
			brightness += delta[i]
		}
		x := float64(p%b.Dx()) / float64(b.Dx())
		y := float64(p/b.Dx()) / float64(b.Dy())
		for j, m := range []*moments{&rgb, &color} {
			var weight float64
			for _, v := range delta {
				if j == 1 {
					v -= brightness / float64(len(border))
				}
				weight += v * v
			}
			m.mass += weight
			m.x += weight * x
			m.y += weight * y
			m.squares += weight * (x*x + y*y)
		}
	}
	radius := func(m moments) float64 {
		x, y := m.x/m.mass, m.y/m.mass
		return math.Sqrt(max(0, m.squares/m.mass-x*x-y*y))
	}
	if rgb.mass == 0 || color.mass == 0 {
		return FrameTrace{}, errors.New("evaluation: no colored object contrast")
	}
	f.X = rgb.x / rgb.mass
	f.Radius = radius(rgb)
	f.ColorRadius = radius(color)
	return f, nil
}

// FrameDistance is mean absolute RGB error on a unit scale.
func (f FrameTrace) FrameDistance(other FrameTrace) (float64, error) {
	if len(f.rgb) == 0 || f.size != other.size {
		return 0, errors.New("evaluation: unmatched pictures")
	}
	var sum float64
	for i, x := range f.rgb {
		sum += math.Abs(float64(x) - float64(other.rgb[i]))
	}
	return sum / float64(len(f.rgb)) / math.MaxUint16, nil
}

// ObjectMotion compares the rendered track with its assigned reference, a
// different assignment, and a hold of the original first frame. RGB errors
// measure appearance at the supplied frames, not semantic identity.
type ObjectMotion struct {
	Frames                                                 int
	MeanChange, LargestChange, DisplacementX, RadiusChange float64
	Assigned, Swapped, Held                                ObjectMatch
}

type ObjectMatch struct {
	StartError              float64
	EndError                *float64 `json:",omitempty"`
	PathError               *float64 `json:",omitempty"`
	DirectedZoom, ColorZoom *float64 `json:",omitempty"`
}

// ObjectTarget holds one zoom still, two endpoints or a full control clip.
// Zoom is +1 for in and -1 for out. Path error averages absolute horizontal
// displacement errors at corresponding frames relative to each track's start.
type ObjectTarget struct {
	Frames []FrameTrace
	Zoom   int
}

func MeasureObjectMotion(track []FrameTrace, assigned, swapped ObjectTarget) (ObjectMotion, error) {
	var reading ObjectMotion
	n := len(track)
	m := len(assigned.Frames)
	if n < 3 || m != len(swapped.Frames) || (m != 1 && m != 2 && m != n) ||
		(m == 1 && ((assigned.Zoom != 1 && assigned.Zoom != -1) || swapped.Zoom != -assigned.Zoom)) ||
		(m != 1 && (assigned.Zoom != 0 || swapped.Zoom != 0)) {
		return reading, errors.New("evaluation: unmatched motion controls")
	}
	reading.Frames = n
	reading.DisplacementX = track[n-1].X - track[0].X
	reading.RadiusChange = track[n-1].Radius - track[0].Radius
	for i := 1; i < n; i++ {
		change, err := track[i].FrameDistance(track[i-1])
		if err != nil {
			return ObjectMotion{}, err
		}
		reading.MeanChange += change
		reading.LargestChange = max(reading.LargestChange, change)
	}
	reading.MeanChange /= float64(n - 1)
	for _, arm := range []struct {
		match  *ObjectMatch
		target ObjectTarget
		hold   bool
	}{
		{&reading.Assigned, assigned, false}, {&reading.Swapped, swapped, false}, {&reading.Held, assigned, true},
	} {
		want := arm.target.Frames
		first, last := track[0], track[n-1]
		if arm.hold {
			first, last = want[0], want[0]
		}
		start, err := first.FrameDistance(want[0])
		if err != nil {
			return ObjectMotion{}, err
		}
		arm.match.StartError = start
		switch m {
		case 1:
			directed := (last.Radius - first.Radius) * float64(arm.target.Zoom)
			arm.match.DirectedZoom = &directed
			color := (last.ColorRadius - first.ColorRadius) * float64(arm.target.Zoom)
			arm.match.ColorZoom = &color
		case 2:
			end, err := last.FrameDistance(want[1])
			if err != nil {
				return ObjectMotion{}, err
			}
			arm.match.EndError = &end
		default:
			var path float64
			for i, f := range want {
				if f.size != first.size {
					return ObjectMotion{}, errors.New("evaluation: control geometry changed")
				}
				x := track[i].X
				if arm.hold {
					x = first.X
				}
				path += math.Abs((x - first.X) - (f.X - want[0].X))
			}
			path /= float64(n)
			arm.match.PathError = &path
		}
	}
	return reading, nil
}
