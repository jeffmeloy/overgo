//go:build modeltest

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modeltest"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

const (
	trailerW      = 864
	trailerH      = 480
	trailerFrames = 56
)

// Pixel annotations of the blue and yellow emblem in H3's highway shot.
// It enters from the left and shrinks as the truck recedes. Leave the
// last frame and all frames before the complete emblem untouched.
func emblemBox(n int) image.Rectangle {
	if n < 41 || n > 54 {
		return image.Rectangle{}
	}
	edges := [][3]int{
		{4, 38, 166}, {22, 42, 180}, {28, 46, 186}, {36, 48, 188},
		{44, 50, 194}, {60, 54, 206}, {68, 54, 210}, {74, 56, 214},
		{82, 58, 218}, {96, 62, 228}, {104, 64, 232}, {110, 66, 236},
		{116, 68, 240}, {128, 70, 248},
	}
	p := edges[n-41]
	return image.Rect(p[0], p[1], p[2], 248)
}

func trailerShot(t *testing.T) ([]byte, bookstudio.TrackedSelection) {
	t.Helper()
	root := testcheck.Must(dataroot.Resolve())(t).RoleRoot(dataroot.RoleExperiments)
	clip := filepath.Join(root, "packed-http", "h3", "vidgen", "solo", "native", "20261222.mp4")
	pinShotFixtures(t, map[string]string{clip: "3187747a8e0dfc8100ce4b4332605c3daaebf264b014f1fec8a8c06b6bb158ef"})
	// Add a passing steel post to the real motion and keep the generated
	// AAC. FFmpeg numbers overlay frames from one. The post covers part of
	// the emblem on 46 and 49, and the entire emblem on 47 and 48.
	dir := t.TempDir()
	testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Dir: dir, Args: []string{
		"-v", "error", "-i", clip, "-f", "lavfi", "-i", "color=s=280x480:r=24,geq=lum='60+80*sin(PI*X/W)':cb=136:cr=124",
		"-filter_complex", "[0:v][1:v]overlay=x='32+88*(48-n)':shortest=1[v]", "-map", "[v]", "-map", "0:a",
		"-c:a", "copy", "-c:v", "libx264", "-crf", "0", "shot.mp4",
	}}))(t)
	track := bookstudio.TrackedSelection{Label: "Trailer emblem", From: 41.0 / trailerFrames, To: 55.0 / trailerFrames}
	point := func(x, y int) bookstudio.MaskPoint {
		return bookstudio.MaskPoint{X: float64(x) / trailerW, Y: float64(y) / trailerH}
	}
	for n := 41; n <= 54; n++ {
		b := emblemBox(n)
		k := bookstudio.MaskKeyframe{At: float64(n) / trailerFrames}
		if n == 47 || n == 48 {
			k.Occluded = true
		} else {
			// Protect the T beside the logo and the visible part of the post.
			k.Strokes = []bookstudio.MaskStroke{
				{Tool: "box", Points: []bookstudio.MaskPoint{point(b.Min.X, b.Min.Y), point(b.Max.X, b.Max.Y)}},
				{Tool: "erase", Width: 40.0 / trailerH, Points: []bookstudio.MaskPoint{point(b.Max.X-6, b.Min.Y+80), point(b.Max.X-6, trailerH)}},
			}
			if n == 46 || n == 49 {
				x, width := 260, 280
				if n == 49 {
					x, width = 68, 136
				}
				k.Strokes = append(k.Strokes, bookstudio.MaskStroke{Tool: "erase", Width: float64(width) / trailerH, Points: []bookstudio.MaskPoint{point(x, 0), point(x, trailerH)}})
			}
		}
		track.Keys = append(track.Keys, k)
	}
	return testcheck.Must(os.ReadFile(filepath.Join(dir, "shot.mp4")))(t), track
}

func pharmacySign() image.Image {
	pic := image.NewRGBA(image.Rect(0, 0, 120, 120))
	draw.Draw(pic, pic.Rect, image.NewUniform(color.RGBA{226, 226, 216, 255}), image.Point{}, draw.Src)
	ink := image.NewUniform(color.RGBA{0, 155, 55, 255})
	draw.Draw(pic, image.Rect(16, 44, 104, 76), ink, image.Point{}, draw.Src)
	draw.Draw(pic, image.Rect(44, 16, 76, 104), ink, image.Point{}, draw.Src)
	return pic
}

// Independently of the Studio rasterizer, protect the lettering, post,
// hidden frames and every sample outside the hand-labelled track.
func emblemPixel(n, x, y int, box image.Rectangle) bool {
	if !image.Pt(x, y).In(box) || n >= 47 && n <= 48 || n == 46 && x >= 120 || n == 49 && x < 136 {
		return false
	}
	dx, dy := 2*(x-box.Max.X+6)+1, min(0, 2*(y-box.Min.Y-80)+1)
	return dx*dx+dy*dy > 40*40
}

// The guide itself can resemble the requested result. Require a newly
// published video output from each draw and match its frames by index.
// The annotated boxes span (4,38)-(248,248). A 2x view centred on that
// span and clamped to the left edge covers (0,22)-(432,262), on even
// chroma boundaries. LiveEdit gets 832x462 with 8 rows above and 10 below.
// Removal keeps the whole scene for context. Undo each fit independently
// and discard the seven repeated tail frames.
func trailerDraw(t *testing.T, db *overgodb.Store, editor, original artifact.ID, instruction string, remove bool) []byte {
	t.Helper()
	var run runrecord.Run
	testcheck.Must(overgodb.VisitDecodedDocuments(t.Context(), db, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{
			{Kind: artifact.KindRun, MediaType: runrecord.RunMediaType, Schema: runrecord.LegacyRunSchema},
			{Kind: artifact.KindRun, MediaType: runrecord.RunMediaType, Schema: runrecord.RunSchema},
		},
		Order: overgodb.DocumentNewestFirst, MaxResults: 1,
	}, runrecord.ParseRun, func(_ overgodb.DocumentView, r runrecord.Run) error {
		run = r
		return nil
	}))(t)
	if run.Recipe != editor || run.Outcome != runrecord.OutcomeSucceeded || len(run.Outputs) != 1 {
		t.Fatalf("missing successful video edit: %+v", run)
	}
	raw, found, err := runrecord.ResolveRunRequest(t.Context(), db, run)
	if err != nil || !found {
		t.Fatalf("missing model request: %v", err)
	}
	var req struct {
		Prompt string
		Source artifact.ID `json:"source_artifact"`
	}
	testcheck.NoError(t, json.Unmarshal(raw.Data, &req))
	if req.Prompt != instruction || !req.Source.Valid() || req.Source == original || req.Source.DigestHex() == run.Outputs[0].DigestHex() {
		t.Fatalf("wrong instruction or echoed guide: %+v, output %s", req, run.Outputs[0])
	}
	t.Logf("guide %s, model draw %s, instruction %q", req.Source, run.Outputs[0], req.Prompt)
	draw, found, err := artifact.ReadContent(t.Context(), db, run.Outputs[0])
	if err != nil || !found {
		t.Fatalf("missing model video: %v", err)
	}
	dir := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "draw.mp4"), draw.Data, 0600))
	inverse := "crop=832:462:0:8,scale=432:240" + media.ResizeSiting + ",pad=864:480:0:22"
	if remove {
		inverse = "crop=832:462:0:8,scale=864:480" + media.ResizeSiting
	}
	pixels := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Dir: dir, Args: []string{
		"-v", "error", "-i", "draw.mp4", "-vf", inverse,
		"-frames:v", "14", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
	}}))(t)
	if len(pixels) != 14*trailerW*trailerH*3/2 {
		t.Fatal("incomplete model draw")
	}
	return pixels
}

func checkTrailer(t *testing.T, before, after, generated []byte, remove bool) {
	t.Helper()
	const plane = trailerW * trailerH
	var scored int
	for n := range trailerFrames {
		b := emblemBox(n)
		start := n * plane * 3 / 2
		// The post crosses column 128 only on these four frames, with
		// its edges passing through that column on entry and exit.
		if n >= 46 && n <= 49 {
			u := start + plane + 70*(trailerW/2) + 64
			if before[u] != 136 || before[u+plane/4] != 124 {
				t.Fatalf("frame %d is missing the foreground post", n)
			}
		}
		var original, residual, clean, selected int
		var hits, total [3][3]int
		for y := range trailerH {
			for x := range trailerW {
				i := start + y*trailerW + x
				u := start + plane + y/2*(trailerW/2) + x/2
				v := u + plane/4
				if !emblemPixel(n, x, y, b) {
					if before[i] != after[i] || before[u] != after[u] || before[v] != after[v] {
						t.Fatalf("frame %d changed protected sample at (%d,%d)", n, x, y)
					}
					continue
				}
				selected++
				const offset = 41 * plane * 3 / 2
				fullBlock := x%2 == 0 && y%2 == 0 && emblemPixel(n, x+1, y, b) &&
					emblemPixel(n, x, y+1, b) && emblemPixel(n, x+1, y+1, b)
				if after[i] != generated[i-offset] || fullBlock && (after[u] != generated[u-offset] || after[v] != generated[v-offset]) {
					t.Fatalf("frame %d at (%d,%d) did not come from model frame %d", n, x, y, n-41)
				}
				// Blue and yellow lie on opposite sides of neutral Cb.
				// Count the visible source mark itself, not just the box.
				if before[u] < 96 && before[v] > 128 || before[u] > 152 {
					original++
				}
				if after[u] < 96 && after[v] > 128 || after[u] > 152 {
					residual++
				}
				// The same column below the emblem is bare trailer panel.
				// Allow a quarter of the yellow-to-panel chroma contrast
				// for lighting and re-encoding on all three channels.
				closePanel := func(a, b byte) bool { return max(a, b)-min(a, b) <= 24 }
				if remove {
					dy := 280 - y
					chroma := (140 - y/2) * trailerW / 2
					if closePanel(after[i], before[i+dy*trailerW]) && closePanel(after[u], before[u+chroma]) && closePanel(after[v], before[v+chroma]) {
						clean++
					}
					continue
				}
				// Nine probes centred at 1/4, 1/2 and 3/4 of each axis.
				// Require each visible arm, the centre and four clear
				// corners separately. A moving green rectangle fails.
				col, row := 16*(x-b.Min.X)/b.Dx(), 16*(y-b.Min.Y)/b.Dy()
				if col < 3 || row < 3 || col > 12 || row > 12 || (col+1)%4 >= 2 || (row+1)%4 >= 2 {
					continue
				}
				c, r := (col+1)/4-1, (row+1)/4-1
				total[r][c]++
				red, green, blue := color.YCbCrToRGB(after[i], after[u], after[v])
				if r == 1 || c == 1 {
					if int(green) > int(max(red, blue))+40 {
						hits[r][c]++
					}
				} else if after[i] > 160 && closePanel(after[u], 128) && closePanel(after[v], 128) {
					hits[r][c]++
				}
			}
		}
		if selected == 0 {
			continue
		}
		scored++
		if original == 0 || residual*10 > original {
			t.Errorf("frame %d retained %d blue/yellow pixels, original %d", n, residual, original)
		}
		if remove {
			if clean*10 < 9*selected {
				t.Errorf("frame %d restored only %d/%d panel pixels", n, clean, selected)
			}
		} else {
			for r := range total {
				for c, count := range total[r] {
					if count != 0 && hits[r][c]*2 <= count {
						t.Errorf("frame %d cross probe (%d,%d) matched %d/%d pixels", n, c, r, hits[r][c], count)
					}
				}
			}
		}
	}
	if scored != 12 {
		t.Fatalf("scored %d visible frames, want 12", scored)
	}
	t.Logf("remove %t, scored %d visible frames including two partial occlusions, protected %d whole frames", remove, scored, trailerFrames-scored)
}

func TestMovingObjectReplacementAndRemoval(t *testing.T) {
	source, track := trailerShot(t)
	grid := media.MP4Shape{Width: trailerW, Height: trailerH, FPS: 24, Frames: trailerFrames}
	before, audio := readEdit(t, source, grid)
	roots, db := activated.Root(t)
	video := activated.Capability(t, db, modeltest.Directory(t, "LiveEdit"), recipe.TaskVideoGen)
	defer func() {
		_, err := capabilityruntime.ReleaseIdleSessions(context.Background())
		testcheck.NoError(t, err)
	}()
	post, keep := editStudio(t, roots, db)
	track.Source = keep(source, media.MP4MediaType)
	reference := keep(pngBytes(t, pharmacySign()), media.PNGMediaType)
	var f bookstudio.Saved
	post("create", map[string]any{"title": "Highway", "production": bookstudio.Production{Footage: track.Source, Selections: []bookstudio.TrackedSelection{track}}}, &f)
	for _, remove := range []bool{false, true} {
		edit := map[string]any{"recipe": video.ID, "seed": 42, "color_only": false}
		// Both guides already show the change. Describe what the editor
		// should keep in motion, without asking for a second emblem.
		instruction := "A bold green plus sign with thick arms on the white truck trailer moves to the right behind a passing pole. Keep its color and shape."
		if remove {
			edit["remove"] = true
			instruction = "Remove all text and graphics from the truck. Make its side a completely blank plain white panel."
		} else {
			edit["replacement"] = reference
		}
		edit["instruction"] = instruction
		var id artifact.ID
		post("alternate", map[string]any{"film": f.Film, "revision": f.Revision, "source": track.Source, "object": edit}, &id)
		t.Logf("editor %s, source %s, remove %t, output %s", video.ID, track.Source, remove, id)
		result, found, err := artifact.ReadContent(t.Context(), db, id)
		if err != nil || !found {
			t.Fatalf("missing edited clip: %v", err)
		}
		after, sound := readEdit(t, result.Data, grid)
		if !bytes.Equal(audio, sound) {
			t.Fatal("changed AAC packets")
		}
		checkTrailer(t, before, after, trailerDraw(t, db, video.ID, track.Source, instruction, remove), remove)
	}
}
