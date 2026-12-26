//go:build modeltest

package main

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/modeltest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// The held-out late line supplies a moving face, background and speech.
// Stage a turning vest and a passing hand over the chest. The pinhole
// camera gives independent positions for seams, folds and the neckline.
const (
	vestW      = 480
	vestH      = 576
	vestFrames = 56
	vestPrompt = "Keep the turning V-neck vest red on the left and blue on the right with a green placket and green hem. Preserve the folds and hand in front."
)

type vestTurn struct{ sin, cos float64 }

func turnAt(n int) vestTurn {
	angle := (float64(n)/(vestFrames-1) - .5) * math.Pi * 2 / 3
	return vestTurn{math.Sin(angle), math.Cos(angle)}
}

func (t vestTurn) project(u, v float64) (float64, float64) {
	scale := 480 / (480 + t.sin*u)
	return 240 + scale*t.cos*u, 496 + scale*v
}

func (t vestTurn) fabric(x, y int) (float64, float64) {
	dx := float64(x) + .5 - 240
	u := 480 * dx / (480*t.cos - dx*t.sin)
	return u, (float64(y) + .5 - 496) * (480 + t.sin*u) / 480
}

func vestPanel(u, v float64) int {
	switch {
	case math.Abs(u) >= 160 || math.Abs(v) >= 48 || v < -math.Abs(u):
		return -1
	case math.Abs(u) < 16 || v >= 32:
		return 1
	case u < 0:
		return 0
	default:
		return 2
	}
}

func vestHand(n int) int { return n*10 - 100 }

func vestShot(t *testing.T) ([]byte, bookstudio.TrackedSelection, [][]bookstudio.MaskPoint) {
	t.Helper()
	live := testcheck.Must(dataroot.Resolve())(t)
	clip := filepath.Join(live.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines", "late", "clip.mp4")
	pinShotFixtures(t, map[string]string{clip: "f6e4c89914d113bac30d20a62e66ed4316a4cf4a70bd89fb039324879d892302"})
	// Reuse the prop shot's hand at half scale. Its enclosing erase stroke
	// stays independent of the vest's disappearing far shoulder.
	hand := image.NewRGBA(image.Rect(0, 0, propW, propH))
	drawPropHand(hand)
	layer := image.NewRGBA(image.Rect(0, 0, vestW, vestH))
	var frames bytes.Buffer
	track := bookstudio.TrackedSelection{Label: "vest", To: 1}
	var fit [][]bookstudio.MaskPoint
	for n := range vestFrames {
		turn := turnAt(n)
		clear(layer.Pix)
		for y := 420; y < vestH; y++ {
			for x := range vestW {
				u, v := turn.fabric(x, y)
				if vestPanel(u, v) >= 0 {
					// Alternate lit and shaded folds every 32 cloth pixels.
					shade := uint8(108 + 44*(int(u+160)/32%2))
					layer.SetRGBA(x, y, color.RGBA{shade, shade, shade, 255})
				}
			}
		}
		left := vestHand(n)
		for y := range 240 {
			for x := range 132 {
				if c := hand.RGBAAt(palmLeft-72+x*2, y*2); c.A != 0 {
					layer.SetRGBA(left+x, 336+y, c)
				}
			}
		}
		key := bookstudio.MaskKeyframe{At: float64(n) / vestFrames}
		if n >= 26 && n < 30 {
			draw.Draw(layer, image.Rect(0, 400, vestW, vestH), image.NewUniform(color.RGBA{244, 142, 36, 255}), image.Point{}, draw.Src)
			key.Occluded = true
		} else {
			point := func(u, v float64) bookstudio.MaskPoint {
				x, y := turn.project(u, v)
				return bookstudio.MaskPoint{X: x / vestW, Y: y / vestH}
			}
			corners := []bookstudio.MaskPoint{point(-160, -48), point(160, -48), point(160, 48), point(-160, 48)}
			fit = append(fit, corners)
			key.Strokes = []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{
				{X: corners[0].X, Y: min(corners[0].Y, corners[1].Y)},
				{X: corners[1].X, Y: max(corners[2].Y, corners[3].Y)},
			}}}
			if a, b := max(0, left), min(vestW, left+132); a < b {
				x := float64(a+b) / (2 * vestW)
				key.Strokes = append(key.Strokes, bookstudio.MaskStroke{Tool: "erase", Width: float64(b-a) / vestW, Points: []bookstudio.MaskPoint{{X: x}, {X: x, Y: 1}}})
			}
		}
		track.Keys = append(track.Keys, key)
		frames.Write(layer.Pix)
	}
	dir := t.TempDir()
	testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Dir: dir, Stdin: &frames, Args: []string{
		"-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgba", "-video_size", "480x576", "-framerate", "24", "-i", "pipe:0",
		"-filter_complex", "[0:v][1:v]overlay=shortest=1[v]", "-map", "[v]", "-map", "0:a", "-c:a", "copy", "-c:v", "libx264", "-crf", "0", "shot.mp4",
	}}))(t)
	return testcheck.Must(os.ReadFile(filepath.Join(dir, "shot.mp4")))(t), track, fit
}

func TestAvatarWardrobeContinuity(t *testing.T) {
	source, track, fit := vestShot(t)
	grid := media.MP4Shape{Width: vestW, Height: vestH, Frames: vestFrames, FPS: 24}
	before, audio := readEdit(t, source, grid)
	vest := image.NewNRGBA(image.Rect(0, 0, 320, 96))
	palette := []color.NRGBA{{205, 56, 60, 255}, {50, 206, 56, 255}, {55, 60, 208, 255}}
	for y := range 96 {
		for x := range 320 {
			if i := vestPanel(float64(x)-159.5, float64(y)-47.5); i >= 0 {
				vest.SetNRGBA(x, y, palette[i])
			}
		}
	}
	garment := pngBytes(t, vest)
	scores := map[string]int{}
	if !t.Run("WearAct", func(t *testing.T) {
		dir := filepath.Join(testcheck.Must(dataroot.Resolve())(t).RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines", "wardrobe")
		pinShotFixtures(t, map[string]string{filepath.Join(dir, "run.json"): "f8dba2234598386126a5e4e9f60e64708a82983fee3a720b3d5cd4238dd79ea7"})
		after := readWearAct(t, dir, source, garment)
		scores["WearAct"] = scoreVest(t, before, after, "WearAct")
	}) {
		return
	}
	// A failed native edit already rules out this change. Discover it
	// before loading the control weights, including in the undo run.
	for _, arm := range []string{"wardrobe", "LiveEdit"} {
		if !t.Run(arm, func(t *testing.T) {
			roots, db := activated.Root(t)
			post, keep := editStudio(t, roots, db)
			track.Source = keep(source, media.MP4MediaType)
			reference := keep(garment, media.PNGMediaType)
			var f bookstudio.Saved
			post("create", map[string]any{"title": "Turning vest", "production": bookstudio.Production{Footage: track.Source, Selections: []bookstudio.TrackedSelection{track}}}, &f)
			ask := map[string]any{"film": f.Film, "revision": f.Revision, "source": track.Source}
			if arm == "LiveEdit" {
				editor := activated.Capability(t, db, modeltest.Directory(t, "LiveEdit"), recipe.TaskVideoGen)
				defer func() {
					_, err := capabilityruntime.ReleaseIdleSessions(context.Background())
					testcheck.NoError(t, err)
				}()
				ask["object"] = map[string]any{"recipe": editor.ID, "replacement": reference, "instruction": vestPrompt, "seed": 42}
			} else {
				ask["wardrobe"] = map[string]any{"garment": reference, "fit": fit}
			}
			start := time.Now()
			var id artifact.ID
			post("alternate", ask, &id)
			t.Logf("source %s, garment %s, %s alternate %s, saved tracks through packaging %s", track.Source, reference, arm, id, time.Since(start))
			result, found, err := artifact.ReadContent(t.Context(), db, id)
			if err != nil || !found {
				t.Fatalf("missing wardrobe alternate: %v", err)
			}
			after, sound := readEdit(t, result.Data, grid)
			if !bytes.Equal(sound, audio) {
				t.Fatal("changed AAC packets")
			}
			scores[arm] = scoreVest(t, before, after, arm)
		}) {
			return
		}
	}
	if native, ok := scores["wardrobe"]; ok {
		for _, arm := range []string{"LiveEdit", "WearAct"} {
			if reference, ok := scores[arm]; ok {
				t.Logf("native fit minus %s on identical visible garment probes only: %+d", arm, native-reference)
			}
		}
	}
}

// The unmodified upstream CLI renders the entire picture without the mask,
// four-corner fit or soundtrack. Compare its original lossy frames in place.
// Never composite in the source or retime a result to make it register.
func readWearAct(t *testing.T, dir string, source, garment []byte) []byte {
	t.Helper()
	var run struct {
		Code, Checkpoint, Base  string
		Source, Garment, Output artifact.ID
		Prompt                  string
		Seed                    int
		ElapsedNS               time.Duration
	}
	if err := jsonfile.DecodeStrict(filepath.Join(dir, "run.json"), &run); err != nil {
		t.Fatalf("invalid archived WearAct comparison: %v", err)
	}
	path := filepath.Join(dir, "wearact.mp4")
	if run.Code != "a66095ecdbc322cd8526295cbc9ad4a220c0ad63" ||
		run.Checkpoint != "d2548274eb0c05e4fd96fc7572f617a56b3de994" ||
		run.Base != "921dbaf3f1674a56f47e83fb80a34bac8a8f203e" ||
		run.Source != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, source))(t) ||
		run.Garment != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, garment))(t) ||
		run.Output != testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t) ||
		run.Prompt != vestPrompt || run.Seed != 42 || run.ElapsedNS <= 0 {
		t.Fatalf("unmatched WearAct run: %+v", run)
	}
	format, count, err := spliceInput(t.Context(), path, false)
	if err != nil || count != vestFrames || format.Width != vestW || format.Height != vestH {
		t.Fatalf("unregistered WearAct output: %+v, %d frames: %v", format, count, err)
	}
	frames := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: []string{
		"-v", "error", "-i", path, "-map", "0:v", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
	}}))(t)
	if len(frames) != vestFrames*vestW*vestH*3/2 {
		t.Fatalf("unexpected WearAct picture size: %d bytes", len(frames))
	}
	t.Logf("WearAct %s, CLI including load and encode %s. Unmatched: full-frame CRF 18, RGB garment without alpha, no tracks, fit or source audio", run.Output, run.ElapsedNS)
	return frames
}

func scoreVest(t *testing.T, before, after []byte, arm string) int {
	t.Helper()
	native := arm == "wardrobe"
	const plane = vestW * vestH
	correct, total, scored := 0, 0, 0
	var protected, changed, hiddenChanged int
	var upper, upperChanged, hand, handChanged int
	var lit, shade int64
	var nl, ns int64
	for n := range vestFrames {
		turn := turnAt(n)
		start := n * plane * 3 / 2
		indices := func(x, y int) (int, int, int) {
			cb := start + plane + y/2*(vestW/2) + x/2
			return start + y*vestW + x, cb, cb + plane/4
		}
		hidden := n >= 26 && n < 30
		prior := changed
		left := vestHand(n)
		x0, _ := turn.project(-160, 0)
		x1, _ := turn.project(160, 0)
		halfHeight := 480 * 48 / (480 - 160*math.Abs(turn.sin))
		for y := range vestH {
			for x := range vestW {
				inBox := float64(x)+.5 >= x0 && float64(x)+.5 < x1 && math.Abs(float64(y)+.5-496) <= halfHeight
				if !hidden && inBox && (x < left || x >= left+132) {
					u, v := turn.fabric(x, y)
					// The model can fill the box. The native fit must additionally
					// protect the silhouette and V opening beyond the sampling footprint.
					if !native || math.Abs(u) <= 160 && math.Abs(v) <= 48 && v >= -math.Abs(u)-2 {
						continue
					}
				}
				l, cb, cr := indices(x, y)
				protected++
				differs := before[l] != after[l] || before[cb] != after[cb] || before[cr] != after[cr]
				// These are fixed probe regions, not inferred face or hand masks.
				if y < 336 {
					upper++
					if differs {
						upperChanged++
					}
				} else if !hidden && x >= left && x < left+132 {
					hand++
					if differs {
						handChanged++
					}
				}
				if differs {
					if arm != "WearAct" {
						t.Fatalf("changed face, hand or background at frame %d, %d,%d", n, x, y)
					}
					changed++
				}
			}
		}
		if hidden {
			if changed != prior {
				hiddenChanged++
			}
			continue
		}
		scored++
		// Probe centres of the 16-pixel bands, omitting samples on
		// the neckline and the hand's shared 2x2 chroma footprint.
		for u := -152; u < 160; u += 16 {
			for v := -40; v < 48; v += 16 {
				panel := vestPanel(float64(u), float64(v))
				if panel < 0 || v <= -max(u, -u) {
					continue
				}
				x, y := turn.project(float64(u), float64(v))
				if int(x) >= left-2 && int(x) < left+134 {
					continue
				}
				l, cb, cr := indices(int(x), int(y))
				r, g, b := color.YCbCrToRGB(after[l], after[cb], after[cr])
				channels := [3]uint8{r, g, b}
				total++
				if channels[panel] > max(channels[(panel+1)%3], channels[(panel+2)%3]) {
					correct++
				} else if native {
					t.Fatalf("frame %d lost panel %d at cloth coordinates %d,%d: %v", n, panel, u, v, channels)
				}
				if panel == 2 {
					if (u+160)/32%2 == 0 {
						shade += int64(after[l])
						ns++
					} else {
						lit += int64(after[l])
						nl++
					}
				}
			}
		}
	}
	t.Logf("changed %d/%d protected pixels, including %d/%d above the hand and %d/%d in its sweep, %d/%d fully hidden frames changed", changed, protected, upperChanged, upper, handChanged, hand, hiddenChanged, vestFrames-scored)
	t.Logf("garment %d/%d probes across %d visible frames, %d fully hidden, blue panel light/shade %.1f/%.1f", correct, total, scored, vestFrames-scored, float64(lit)/float64(nl), float64(shade)/float64(ns))
	if scored != 52 || total == 0 || nl == 0 || ns == 0 || native && lit*ns <= shade*nl {
		t.Fatal("missing turn, re-entry or fabric shading")
	}
	return correct
}
