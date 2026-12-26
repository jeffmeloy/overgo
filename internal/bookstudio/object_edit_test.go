package bookstudio

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestObjectEditFollowsTheSourceGrid(t *testing.T) {
	// Serial: smallScreen changes the production canvas and data root.
	m := smallScreen(t)
	ctx := t.Context()
	const frames = 24
	source := clip(t, frames, 10, 1)
	box := selectionBox(0, .25, 1)
	mov := TrackedSelection{Source: m.keep(source, media.MP4MediaType), From: .25, To: .875, Keys: []MaskKeyframe{
		{At: .25, Strokes: box(0)}, {At: .5, Occluded: true}, {At: .75, Strokes: box(.75)},
	}}
	solid := func(c color.Color, w, h int) artifact.ID {
		img := image.NewNRGBA(image.Rect(0, 0, w, h))
		draw.Draw(img, img.Rect, image.NewUniform(c), image.Point{}, draw.Src)
		var b bytes.Buffer
		testcheck.NoError(t, png.Encode(&b, img))
		return m.keep(b.Bytes(), media.PNGMediaType)
	}
	card := TrackedSelection{Still: true, Source: solid(color.Black, 17, 9), To: 1, Keys: []MaskKeyframe{{Strokes: box(0)}}}
	prop := solid(color.White, 16, 16)
	f := river()
	f.Production.Selections = []TrackedSelection{mov, card}
	film := m.create(f)
	videoID := testutil.ArtifactID(t, artifact.KindRecipe, "edit-video")
	imageID := testutil.ArtifactID(t, artifact.KindRecipe, "edit-image")
	clipID := make(chan artifact.ID, 1)
	redraw := make(chan artifact.ID, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/generation/capabilities" && r.Method == http.MethodGet {
			fmt.Fprintf(w, `[
				{"task":"video-gen","recipe":%q,"controls":[{"name":"source_artifact","type":"artifact","media":"video",
				 "shape":{"width":128,"height":128,"rate":16,"min_frames":21,"max_frames":33,"step":12}}]},
				{"task":"image-gen","recipe":%q,"controls":[{"name":"width","bounds":{"default":32,"step":8}},
				 {"name":"height","bounds":{"default":32,"step":8}},{"name":"reference_1","media":"image"},{"name":"reference_2","media":"image"}]}
			]`, videoID, imageID)
			return
		}
		var q struct {
			Model          artifact.ID
			Prompt, Format string
			Seed           int
			Width, Height  int
			Source         artifact.ID `json:"source_artifact"`
			From           []reference `json:"reference_images"`
		}
		if err := json.NewDecoder(r.Body).Decode(&q); err != nil || q.Prompt != "polish the prop" || q.Seed != 7 {
			t.Errorf("wrong instruction %+v, %v", q, err)
		}
		id := q.Source
		switch r.URL.Path {
		case "/v1/videos/generations":
			if q.Model != videoID || q.Format != "mp4" || q.Source == mov.Source {
				t.Errorf("wrong clip request %+v", q)
			}
			clipID <- q.Source
			select {
			case id = <-redraw:
			default:
			}
		case "/v1/images/generations":
			if q.Model != imageID || len(q.From) != 2 || q.From[1].SHA256 != prop.DigestHex() {
				t.Errorf("wrong reference request %+v", q)
			}
			id = solid(color.White, q.Width, q.Height)
		default:
			t.Errorf("unexpected %v", r.URL)
		}
		fmt.Fprintf(w, `{"data":[{"url":"/artifacts/content?id=%s"}]}`, id)
	}))
	defer server.Close()
	m.Server = server.URL
	alternate := testcheck.Must(OperationNamed("alternate"))(t)
	request := func(s TrackedSelection, recipe artifact.ID) (any, error) {
		t.Helper()
		body := testcheck.Must(json.Marshal(map[string]any{
			"film": film.ID, "revision": film.Revision, "source": s.Source,
			"object": map[string]any{"recipe": recipe, "instruction": "polish the prop", "replacement": prop, "seed": 7},
		}))(t)
		return alternate.Do(ctx, m.Studio, body)
	}
	if _, err := request(mov, imageID); err == nil {
		t.Fatal("accepted a still editor for a clip")
	}
	if _, err := request(card, videoID); err == nil {
		t.Fatal("accepted a clip editor for a still")
	}
	preview := func(s TrackedSelection, recipe artifact.ID) []byte {
		t.Helper()
		got, err := request(s, recipe)
		if err != nil {
			t.Fatalf("local edit: %v", err)
		}
		out, _, err := m.file(ctx, got.(artifact.ID))
		testcheck.NoError(t, err)
		return out
	}
	output := preview(mov, videoID)
	if len(clipID) != 1 {
		t.Fatal("missing editor input")
	}
	white := <-clipID
	prepared, _, err := m.file(ctx, white)
	testcheck.NoError(t, err)
	if got := testcheck.Must(media.MP4FrameGrid(prepared))(t); got != (media.MP4Shape{Width: 128, Height: 128, FPS: 16, Frames: 21}) {
		t.Fatalf("model got %+v", got)
	}
	decode := func(data []byte) []image.Image {
		return testcheck.Must(media.DecodeEncodedVideo(ctx, data, "", frames, frames))(t)
	}
	before, after := decode(source), decode(output)
	if len(after) != frames {
		t.Fatalf("got %d frames", len(after))
	}
	for n, img := range after {
		for _, x := range []int{20, 200} {
			for _, y := range []int{4, clipHeight - 5} {
				p := img.At(x, y)
				if x == 20 && n >= 6 && n < 12 || x == 200 && n >= 18 && n < 21 {
					if color.GrayModel.Convert(p).(color.Gray).Y < 220 {
						t.Fatalf("lost replacement at frame %d (%d,%d): %v", n, x, y, p)
					}
				} else if p != before[n].At(x, y) {
					t.Fatalf("changed source at frame %d (%d,%d)", n, x, y)
				}
			}
		}
	}
	still := testcheck.Must(png.Decode(bytes.NewReader(preview(card, imageID))))(t)
	if still.Bounds() != image.Rect(0, 0, 17, 9) || color.GrayModel.Convert(still.At(2, 4)) != (color.Gray{Y: 255}) || color.GrayModel.Convert(still.At(5, 4)) != (color.Gray{}) {
		t.Fatal("wrong still mask or grid")
	}

	// Remove the white prop again. The editor must see the surrounding
	// grey on both sides of the occlusion. Deliberately have it draw the
	// white prop back in to detect delivering the guide instead of its draw.
	remove := mov
	remove.Source = m.keep(output, media.MP4MediaType)
	film = testcheck.Must(m.Change(ctx, film.ID, func(f *Film) error {
		f.Production.Selections = append(f.Production.Selections, remove)
		return nil
	}))(t)
	ask := askAlternate{Film: film.ID, Revision: film.Revision, Source: remove.Source,
		Object: &objectEdit{Recipe: videoID, Remove: true, Instruction: "polish the prop", Seed: 7, Replacement: prop}}
	if _, err := m.alternate(ctx, ask); err == nil {
		t.Fatal("accepted removal and replacement together")
	}
	ask.Object.Replacement = artifact.ID{}
	redraw <- white
	id := testcheck.Must(m.alternate(ctx, ask))(t)
	if len(clipID) != 1 || id != remove.Source {
		t.Fatal("removal did not deliver the editor's draw")
	}
	guide, _, err := m.file(ctx, <-clipID)
	testcheck.NoError(t, err)
	input := testcheck.Must(media.DecodeEncodedVideo(ctx, guide, "", 16, 21))(t)
	for n, x := range map[int]int{0: 12, 14: 116} {
		// The source is 50% grey over black with 12 levels of noise.
		// Compare to the untouched centre, allowing noise on both samples.
		luma := func(x int) uint8 { return color.GrayModel.Convert(input[n].At(x, 64)).(color.Gray).Y }
		y, background := luma(x), luma(64)
		if max(y, background)-min(y, background) > 2*12 {
			t.Fatalf("frame %d removal guide has luma %d, background %d", n, y, background)
		}
	}

	// The smaller prop travels from x=112..140 to 168..196. Both poses
	// fit one 112x64 view at (98,16). In the 128x128 editor its centre
	// travels from x=32 to x=96. A full shot or a recentered crop loses
	// that motion. Check the returned clip on the original grid too.
	box = selectionBox(.25, .125, .5)
	mov.Keys = []MaskKeyframe{
		{At: .25, Strokes: box(.5)}, {At: .5, Occluded: true}, {At: .75, Strokes: box(.75)},
	}
	film = testcheck.Must(m.Change(ctx, film.ID, func(f *Film) error {
		f.Production.Selections[0] = mov
		return nil
	}))(t)
	after = decode(preview(mov, videoID))
	if len(clipID) != 1 {
		t.Fatal("missing guided clip")
	}
	guide, _, err = m.file(ctx, <-clipID)
	testcheck.NoError(t, err)
	input = testcheck.Must(media.DecodeEncodedVideo(ctx, guide, "", 16, 21))(t)
	for n := range frames {
		for i, x := range []int{126, 182} {
			selected := i == 0 && n >= 6 && n < 12 || i == 1 && n >= 18 && n < 21
			white := func(c color.Color) bool { return color.GrayModel.Convert(c).(color.Gray).Y > 220 }
			if n >= 6 && n < 21 && white(input[n-6].At(32+64*i, 64)) != selected {
				t.Fatalf("wrong guide position at frame %d for x=%d", n, x)
			}
			got := after[n].At(x, 48)
			if white(got) != selected || !selected && got != before[n].At(x, 48) {
				t.Fatalf("wrong inverse crop at frame %d for x=%d", n, x)
			}
		}
	}
}
