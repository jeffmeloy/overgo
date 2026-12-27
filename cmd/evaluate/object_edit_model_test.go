//go:build modeltest

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/server"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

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

func propClip(t *testing.T, swap bool) []byte {
	t.Helper()
	var raw bytes.Buffer
	for n := range propFrames {
		pixels := ballFrame(n).Pix
		if swap {
			// Also recolor the foreground and background. A leaky mask
			// must fail even if the candidate is aligned perfectly.
			for j := 0; j < len(pixels); j += 4 {
				pixels[j], pixels[j+2] = pixels[j+2], pixels[j]
			}
		}
		raw.Write(pixels)
	}
	dir := t.TempDir()
	testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Dir: dir, Stdin: &raw, Args: []string{
		"-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-video_size", fmt.Sprintf("%dx%d", propW, propH), "-framerate", "24", "-i", "pipe:0",
		"-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-shortest", "-c:a", "aac", "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", "shot.mp4",
	}}))(t)
	return testcheck.Must(os.ReadFile(filepath.Join(dir, "shot.mp4")))(t)
}

func blueBall(r, g, b uint8) bool { return int(b)*2 > 3*int(max(r, g)) }

// A uniform blue fill loses the shading of the ball. On a fully exposed
// frame its upper left quadrant faces the light, the lower right is in shadow.
func checkBallLight(t *testing.T, n int, luma func(x, y int) int) {
	t.Helper()
	var light, shade int
	for dy := range propRadius / 2 {
		for dx := range propRadius / 2 {
			light += luma(propX(n)-1-dx, propY-1-dy)
			shade += luma(propX(n)+dx, propY+dy)
		}
	}
	if light <= shade {
		t.Errorf("frame %d lost the ball's highlight, lit sum %d, shadow %d", n, light, shade)
	}
}

// Compare the decoded planes directly. RGB conversion interpolates the
// neighbouring chroma samples across a mask edge. Each changed 4:2:0
// sample must belong to four selected pixels.
func checkBallClip(t *testing.T, before, audio, result []byte) (int, int) {
	t.Helper()
	grid := media.MP4Shape{Width: propW, Height: propH, FPS: 24, Frames: propFrames}
	const plane = propW * propH
	after, b := readEdit(t, result, grid)
	if !bytes.Equal(audio, b) {
		t.Fatal("changed AAC packets")
	}
	// Follow the same material points in a four-pixel ring inside
	// the silhouette. Subtract the source change so the moving
	// light and background are not charged to the edit.
	var edgeChange, probes, transitions int
	var scored, hidden, correct int
	for n := range propFrames {
		selected, blue, prior := 0, 0, probes
		start := n * plane * 3 / 2
		for y := range propH {
			for x := range propW {
				luma := start + y*propW + x
				u := start + plane + y/2*(propW/2) + x/2
				v := u + plane/4
				if !visibleBall(n, x, y) {
					if before[luma] != after[luma] || before[u] != after[u] || before[v] != after[v] {
						t.Fatalf("changed protected pixel on frame %d at %d,%d", n, x, y)
					}
					continue
				}
				dx, dy := 2*(x-propX(n))+1, 2*(y-propY)+1
				if n > 0 && dx*dx+dy*dy >= 4*(propRadius-4)*(propRadius-4) {
					step := propX(n) - propX(n-1)
					if visibleBall(n-1, x-step, y) {
						prev := luma - plane*3/2 - step
						delta := int(after[luma]) - int(before[luma]) - (int(after[prev]) - int(before[prev]))
						edgeChange += max(delta, -delta)
						probes++
					}
				}
				selected++
				if blueBall(color.YCbCrToRGB(after[luma], after[u], after[v])) {
					blue++
				}
			}
		}
		if probes > prior {
			transitions++
		}
		if selected == 0 {
			hidden++
			continue
		}
		if propX(n)+propRadius <= palmLeft || propX(n)-propRadius >= palmRight {
			checkBallLight(t, n, func(x, y int) int { return int(after[start+y*propW+x]) })
		}
		// Score every frame with at least half the ball visible, including
		// both sides of the hand. Tiny crescents share foreground chroma.
		if float64(selected) >= math.Pi*propRadius*propRadius/2 {
			scored++
			if blue*2 > selected {
				correct++
			} else {
				t.Logf("frame %d: only %d/%d visible ball pixels blue", n, blue, selected)
			}
		}
	}
	t.Logf("colour scored on %d/%d frames, %d fully protected", scored, propFrames, hidden)
	// Nine visible frames on each side of the hand. Never compare
	// a point behind it with an exposed point on the next frame.
	if transitions != 16 || probes == 0 {
		t.Fatalf("only %d visible edge transitions, %d probes", transitions, probes)
	}
	t.Logf("motion-compensated boundary change %.4f luma levels over %d paired probes", float64(edgeChange)/float64(probes), probes)
	if scored != 14 || hidden != 7 {
		t.Fatal("incomplete motion or occlusion coverage")
	}
	return correct, edgeChange
}

func TestStudioMovingEditQuality(t *testing.T) {
	// Serial: the two model trials share the device. Decode the input once.
	source := propClip(t, false)
	before, audio := readEdit(t, source, media.MP4Shape{Width: propW, Height: propH, FPS: 24, Frames: propFrames})
	if t.Run("aligned", func(t *testing.T) { movingEdit(t, source, before, audio, true) }) {
		t.Run("editors", func(t *testing.T) { movingEdit(t, source, before, audio, false) })
	}
}

func movingEdit(t *testing.T, source, before, audio []byte, aligned bool) {
	ctx := t.Context()
	roots, db := activated.Root(t)
	post, keep := editStudio(t, roots, db)
	track := ballSelection()
	photo := ballFrame(2)
	cover := bookstudio.TrackedSelection{Label: "ball", Still: true, To: 1, Keys: []bookstudio.MaskKeyframe{{Strokes: track.Keys[0].Strokes}}}
	track.Source = keep(source, media.MP4MediaType)
	cover.Source = keep(pngBytes(t, photo), media.PNGMediaType)
	var f bookstudio.Saved
	post("create", map[string]any{"title": "Crossing", "production": bookstudio.Production{Footage: track.Source, Selections: []bookstudio.TrackedSelection{track, cover}}}, &f)
	render := func(selection bookstudio.TrackedSelection, method string, input any) []byte {
		t.Helper()
		start := time.Now()
		var result artifact.ID
		post("alternate", map[string]any{"film": f.Film, "revision": f.Revision, "source": selection.Source, method: input}, &result)
		t.Logf("%s, source %s, output %s, masked delivery %s", method, selection.Source, result, time.Since(start))
		out, found, err := artifact.ReadContent(ctx, db, result)
		if err != nil || !found {
			t.Fatalf("missing edited take: %v", err)
		}
		return out.Data
	}
	if aligned {
		start := time.Now()
		for n := range propFrames {
			mask := track.MaskAt(float64(n)/propFrames, propW, propH)
			for i, alpha := range mask.Pix {
				x, y := i%propW, i/propW
				if (alpha == 255) != visibleBall(n, x, y) || alpha != 0 && alpha != 255 {
					t.Fatalf("frame %d mask at %d,%d before encoding: %d", n, x, y, alpha)
				}
			}
		}
		t.Logf("tracked %d masks through occlusion in %s", propFrames, time.Since(start))
		candidate := keep(propClip(t, true), media.MP4MediaType)
		correct, change := checkBallClip(t, before, audio, render(track, "candidate", candidate))
		if correct != 14 || change != 0 {
			t.Fatalf("constant aligned replacement lost color on %d visible frames, edge change %d", 14-correct, change)
		}
		return
	}
	live := testcheck.Must(dataroot.Resolve())(t)
	video := activated.Capability(t, db, modeltest.Directory(t, "LiveEdit"), recipe.TaskVideoGen)
	still := activated.Capability(t, db, live.References("flux2-klein-4b", "004c5cd45fc1b6f0"), recipe.TaskImageGen)
	edit := func(selection bookstudio.TrackedSelection, id artifact.ID) []byte {
		t.Helper()
		t.Logf("editor %s", id)
		defer func() {
			_, err := capabilityruntime.ReleaseIdleSessions(context.Background())
			testcheck.NoError(t, err)
		}()
		return render(selection, "object", map[string]any{"recipe": id, "color_only": !selection.Still && id == still.ID, "instruction": "Change the red ball to a bright blue ball.", "seed": 42})
	}
	control, controlEdge := checkBallClip(t, before, audio, edit(track, video.ID))
	transfer, transferEdge := checkBallClip(t, before, audio, edit(track, still.ID))
	t.Logf("correct color before and after occlusion: LiveEdit %d/14, tracked hue %d/14, total edge change %d vs %d", control, transfer, controlEdge, transferEdge)
	if transfer != 14 {
		t.Fatalf("lost color on %d visible frames", 14-transfer)
	}
	pic := testcheck.Must(png.Decode(bytes.NewReader(edit(cover, still.ID))))(t)
	if pic.Bounds() != photo.Bounds() {
		t.Fatal("changed still dimensions")
	}
	checkBallLight(t, 2, func(x, y int) int { return int(color.GrayModel.Convert(pic.At(x, y)).(color.Gray).Y) })
	var blue, selected int
	for y := range propH {
		for x := range propW {
			c := color.RGBAModel.Convert(pic.At(x, y)).(color.RGBA)
			if visibleBall(2, x, y) {
				selected++
				if blueBall(c.R, c.G, c.B) {
					blue++
				}
			} else if c != photo.RGBAAt(x, y) {
				t.Fatalf("changed still at %d,%d", x, y)
			}
		}
	}
	if selected == 0 || 2*blue <= selected {
		t.Fatalf("only %d/%d still ball pixels blue", blue, selected)
	}
}

func readEdit(t *testing.T, data []byte, grid media.MP4Shape) ([]byte, []byte) {
	t.Helper()
	if shape := testcheck.Must(media.MP4FrameGrid(data))(t); shape != grid {
		t.Fatalf("source clock or size lost: %+v", shape)
	}
	dir := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "video.mp4"), data, 0600))
	extract := func(args ...string) []byte {
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Dir: dir, Args: append([]string{"-v", "error", "-i", "video.mp4"}, args...)}))(t)
	}
	frames := extract("-map", "0:v", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-")
	audio := extract("-map", "0:a", "-c:a", "copy", "-f", "adts", "-")
	if len(frames) != grid.Width*grid.Height*3/2*grid.Frames || len(audio) == 0 {
		t.Fatal("missing picture or sound")
	}
	return frames, audio
}

func editStudio(t *testing.T, roots dataroot.Roots, db *overgodb.Store) (func(string, any, any), func([]byte, string) artifact.ID) {
	t.Helper()
	post, keep := studioRequests(t, roots, db, mediacapability.Catalog())
	return func(name string, body, out any) {
		t.Helper()
		post("/bookstudio/"+name, body, out)
	}, keep
}

func studioRequests(t *testing.T, roots dataroot.Roots, db *overgodb.Store, capabilities map[recipe.Task]mediacapability.Capability) (func(string, any, any), func([]byte, string) artifact.ID) {
	t.Helper()
	ctx := t.Context()
	catalog := server.BindGenerationCatalog(capabilities, mediacapability.Controls, mediacapability.OutputContent)
	policy, _, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	testcheck.NoError(t, err)
	h := testcheck.Must(server.New(server.Config{RuntimePolicy: policy, Repository: db, OvergoDBPath: roots.Store, Workflows: server.NewStoreGenerationWorkspace(db, catalog, 16)}, server.GenerationRefused{Reason: "media only"}))(t)
	t.Cleanup(func() { h.Close() })
	post := func(name string, body, out any) {
		t.Helper()
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, name, bytes.NewReader(testcheck.Must(json.Marshal(body))(t)))
		req.Header.Set("Content-Type", "application/json")
		answer := httptest.NewRecorder()
		h.ServeHTTP(answer, req)
		if answer.Code != http.StatusOK {
			t.Fatalf("%s: %s", name, answer.Body.String())
		}
		testcheck.NoError(t, json.Unmarshal(answer.Body.Bytes(), out))
	}
	keep := func(data []byte, kind string) artifact.ID {
		file := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: "overgo/attachment/v1"}).ContentBytes(data))(t)
		testcheck.Must(artifact.Publish(ctx, db, artifact.Batch{Key: "test/" + file.Descriptor.ID.String(), Contents: []artifact.Content{file}}))(t)
		return file.Descriptor.ID
	}

	return post, keep
}
