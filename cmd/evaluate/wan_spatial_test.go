package main

import (
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

type wanMaskReading struct {
	StudioReplay                                       bookstudio.Saved
	SourceRGBA, Selection, Mask, Model, Recipe, Prompt string
	Seed                                               uint64
	Power                                              evaluation.AuditPower
	Inside, Outside                                    int
	Runs                                               [3]wanMaskRun
}

type wanMaskRun struct {
	Arm, Video                string
	WallNS                    int64
	PeakBytes                 uint64
	InsideError, OutsideError int64
}

func wanBall(t *testing.T, selection bookstudio.TrackedSelection) (wanMaskReading, []image.Image, []byte) {
	t.Helper()
	frames := make([]image.Image, propFrames)
	alpha := make([]byte, 0, propFrames*propH*propW)
	h := testcheck.Must(artifact.NewHasher(artifact.KindFile))(t)
	inside := 0
	for n := range frames {
		img := ballFrame(n)
		h.Write(img.Pix)
		frames[n] = img
		layer := selection.MaskAt(float64(n)/propFrames, propW, propH)
		for i, v := range layer.Pix {
			if (v != 0) != visibleBall(n, i%propW, i/propW) {
				t.Fatalf("frame %d pixel %d disagrees with ball geometry", n, i)
			}
			if v != 0 {
				inside++
			}
		}
		alpha = append(alpha, layer.Pix...)
	}
	// Normalize the source to the raw frame identity. Studio's MP4
	// encoding can change without a change to the model input.
	selection.Source, _ = h.ID()
	return wanMaskReading{
		SourceRGBA: selection.Source.DigestHex(),
		Selection:  artifact.SHA256Hex(testcheck.Must(json.Marshal(selection))(t)),
		Mask:       artifact.SHA256Hex(alpha),
		Prompt:     "A bright blue ball rolls across the table behind the hand. Fixed camera.", Seed: 2,
		Power: evaluation.SignPower(1), Inside: inside, Outside: len(alpha) - inside,
	}, frames, alpha
}

func wanTrialRecord(t *testing.T) wanMaskReading {
	t.Helper()
	var got wanMaskReading
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("testdata/wan_spatial.json"))(t), &got))
	return got
}

func TestWanInPSpatialMaskRecord(t *testing.T) {
	t.Parallel()
	want, _, _ := wanBall(t, ballSelection())
	want.StudioReplay = bookstudio.Saved{Film: "crossing", Revision: 1}
	got := wanTrialRecord(t)
	model := testcheck.Must(artifact.ParseID(got.Model))(t)
	recipe := testcheck.Must(artifact.ParseID(got.Recipe))(t)
	want.Model, want.Recipe, want.Runs = model.String(), recipe.String(), got.Runs
	if got != want || model.Kind() != artifact.KindModel || recipe.Kind() != artifact.KindRecipe {
		t.Fatalf("different inputs or incomplete comparison: %+v", got)
	}
	checkWanMaskRuns(t, got)
}

func checkWanMaskRuns(t *testing.T, got wanMaskReading) {
	t.Helper()
	seen := map[string]bool{}
	for i, name := range []string{"whole", "intact", "neutral"} {
		r := got.Runs[i]
		if r.Arm != name || !artifact.ValidHexDigest(r.Video) || seen[r.Video] || r.PeakBytes == 0 || r.WallNS <= 0 ||
			r.InsideError < 0 || r.OutsideError < 0 || r.InsideError > int64(3*255*got.Inside) || r.OutsideError > int64(3*255*got.Outside) {
			t.Fatalf("invalid %s: %+v", name, r)
		}
		seen[r.Video] = true
		t.Logf("%s mean absolute change per RGB byte inside %.4f outside %.4f", name, float64(r.InsideError)/float64(3*got.Inside), float64(r.OutsideError)/float64(3*got.Outside))
	}
	// One clip establishes only these observations. A larger change
	// inside says nothing about whether the requested colour appeared.
	whole, intact, neutral := got.Runs[0], got.Runs[1], got.Runs[2]
	if max(intact.OutsideError, neutral.OutsideError) >= whole.OutsideError || neutral.InsideError <= intact.InsideError {
		t.Fatal("record no longer shows better preservation with both masks and more local change after neutralization")
	}
}

// One requested colour with an independent geometric oracle. At 24 Hz
// the ball crosses the palm, is invisible on frames 11..13, then returns.
// The camera rolls before and after the selected 21 frames.
const (
	propW      = 800
	propH      = 480
	propFrames = 25
	propRadius = 64
	propY      = 268
	palmLeft   = 304
	palmRight  = 496
)

func propX(n int) int { return propW/2 + (n-12)*24 }

func visibleBall(n, x, y int) bool {
	dx, dy := 2*(x-propX(n))+1, 2*(y-propY)+1
	return n >= 2 && n < 23 && (x < palmLeft || x >= palmRight) && dx*dx+dy*dy < 4*propRadius*propRadius
}

func ballFrame(n int) *image.RGBA {
	pic := image.NewRGBA(image.Rect(0, 0, propW, propH))
	fill := func(r image.Rectangle, c color.RGBA) { draw.Draw(pic, r, image.NewUniform(c), image.Point{}, draw.Src) }
	fill(pic.Rect, color.RGBA{193, 202, 199, 255})
	fill(image.Rect(0, propY, propW, propH), color.RGBA{184, 148, 107, 255})
	for y := -propRadius; y < propRadius; y++ {
		for x := -propRadius; x < propRadius; x++ {
			u, v := (float64(x)+.5)/propRadius, (float64(y)+.5)/propRadius
			if d := 1 - u*u - v*v; d > 0 {
				light := max(0, .8*math.Sqrt(d)-.36*u-.48*v)
				glint := uint8(110 * math.Pow(light, 60))
				pic.SetRGBA(propX(n)+x, propY+y, color.RGBA{uint8(105 + 150*light), 18 + glint, 14 + glint, 255})
			}
		}
	}
	drawPropHand(pic)
	fill(image.Rect(141, propH-54, 177, propH-18), color.RGBA{20, 45, 168, 255})
	return pic
}

func drawPropHand(pic *image.RGBA) {
	fill := func(r image.Rectangle, c color.RGBA) { draw.Draw(pic, r, image.NewUniform(c), image.Point{}, draw.Src) }
	skin := color.RGBA{212, 151, 104, 255}
	fill(image.Rect(336, 300, 464, propH), skin)
	fill(image.Rect(palmLeft, 184, palmRight, 366), skin)
	// The thumb angles away from the palm above the ball's path.
	for y := 134; y < 204; y++ {
		x := palmLeft - 70 + (y - 134)
		fill(image.Rect(x, y, x+54, y+1), skin)
	}
	for i, top := range []int{101, 65, 48, 79} {
		left := palmLeft + 48*i
		fill(image.Rect(left, top, left+44, 192), skin)
		for y := -22; y < 0; y++ {
			for x := -22; x < 22; x++ {
				if x*x+y*y < 22*22 {
					pic.SetRGBA(left+22+x, top+y, skin)
				}
			}
		}
	}
}

func ballSelection() bookstudio.TrackedSelection {
	s := bookstudio.TrackedSelection{Label: "ball", From: 2.0 / propFrames, To: 23.0 / propFrames}
	for n := 2; n < 23; n++ {
		key := bookstudio.MaskKeyframe{At: float64(n) / propFrames}
		if n >= 11 && n <= 13 {
			key.Occluded = true
		} else {
			key.Strokes = []bookstudio.MaskStroke{
				{Tool: "paint", Width: 2.0 * propRadius / propH, Points: []bookstudio.MaskPoint{{X: float64(propX(n)) / propW, Y: float64(propY) / propH}}},
				{Tool: "erase", Width: float64(palmRight-palmLeft) / propH, Points: []bookstudio.MaskPoint{{X: .5, Y: 0}, {X: .5, Y: 1}}},
			}
		}
		s.Keys = append(s.Keys, key)
	}
	return s
}
