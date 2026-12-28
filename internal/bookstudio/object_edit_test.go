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
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestObjectEditFollowsTheSourceGrid(t *testing.T) {
	t.Parallel()
	m := newServed(t)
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

func TestStillEditWindowFollowsTheSelection(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	source := image.NewNRGBA(image.Rect(0, 0, 16, 12))
	draw.Draw(source, source.Rect, image.Black, image.Point{}, draw.Src)
	window := image.Rect(8, 6, 16, 12)
	draw.Draw(source, window, image.White, image.Point{}, draw.Src)
	keep := func(pic image.Image) artifact.ID {
		return m.keep(testcheck.Must(pngPicture(pic))(t), media.PNGMediaType)
	}
	id, want := keep(source), keep(source.SubImage(window))
	out := keep(image.NewNRGBA(window))
	editor := testutil.ArtifactID(t, artifact.KindRecipe, "still-window")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/generation/capabilities":
			fmt.Fprintf(w, `[{"task":"image-gen","recipe":%q,"controls":[{"name":"width","bounds":{"default":8,"step":1}},{"name":"height","bounds":{"default":6,"step":1}},{"name":"reference_1","media":"image"}]}]`, editor)
		case "/v1/images/generations":
			var q pictureRequest
			if err := json.NewDecoder(r.Body).Decode(&q); err != nil || len(q.From) != 1 || q.From[0].SHA256 != want.DigestHex() {
				t.Errorf("editor saw the wrong window %v: %v", q.From, err)
			}
			fmt.Fprintf(w, `{"data":[{"url":"/artifacts/content?id=%s"}]}`, out)
		default:
			t.Errorf("unexpected %s", r.URL.Path)
		}
	}))
	defer server.Close()
	m.Server = server.URL
	f := river()
	f.Production.Still = id
	f.Production.Selections = []TrackedSelection{{Still: true, Source: id, To: 1, Label: "corner", Keys: []MaskKeyframe{{Strokes: []MaskStroke{{Tool: "box", Points: []MaskPoint{{X: .5, Y: .5}, {X: 1, Y: 1}}}}}}}}
	film := m.create(f)
	op := testcheck.Must(OperationNamed("alternate"))(t)
	body := fmt.Sprintf(`{"film":%q,"revision":%d,"source":%q,"object":{"recipe":%q,"instruction":"edit","detail":2}}`, film.ID, film.Revision, id, editor)
	if _, err := op.Do(t.Context(), m.Studio, []byte(body)); err != nil {
		t.Fatal(err)
	}
}

func TestStillRepaintRequestCarriesStrength(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	source := image.NewNRGBA(image.Rect(0, 0, 38, 26))
	for i := range source.Pix {
		source.Pix[i] = byte(i)
	}
	window := image.Rect(22, 18, 38, 26)
	keep := func(pic image.Image) artifact.ID {
		return m.keep(testcheck.Must(pngPicture(pic))(t), media.PNGMediaType)
	}
	id, want := keep(source), keep(source.SubImage(window))
	white := image.NewNRGBA(window)
	draw.Draw(white, window, image.White, image.Point{}, draw.Src)
	out := keep(white)
	editor := testutil.ArtifactID(t, artifact.KindRecipe, "repaint")
	var draws atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/generation/capabilities":
			fmt.Fprintf(w, `[{"task":"image-gen","recipe":%q,"controls":[
				{"name":"width","bounds":{"step":4}},{"name":"height","bounds":{"step":4}},
				{"name":"image","type":"artifact","media":"image"},{"name":"denoise","type":"number"},{"name":"sharpen","type":"object"},
				{"name":"preset","choices":["paint","text"],"shows":{"paint":["image","denoise"],"text":[]},
				"canvas_multiples":{"paint":8,"text":8},"settings":{"paint":{"sharpen":{"radius":1,"sigma":0.6,"alpha":0.7}}}}]}]`, editor)
		case "/v1/images/generations":
			draws.Add(1)
			var q struct {
				Model, Preset, Prompt string
				Seed, Width, Height   int
				Image                 artifact.ID
				From                  []reference `json:"reference_images"`
				Denoise               float64
				Sharpen               *media.Sharpening
			}
			if err := json.NewDecoder(r.Body).Decode(&q); err != nil || q.Model != editor.String() || q.Preset != "paint" || q.Prompt != "snow" || q.Seed != 9 ||
				q.Image != want || q.Width != 16 || q.Height != 8 || len(q.From) != 0 || q.Denoise != .37 || q.Sharpen == nil || *q.Sharpen != (media.Sharpening{Radius: 1, Sigma: .6}) {
				t.Errorf("unexpected repaint %+v: %v", q, err)
			}
			fmt.Fprintf(w, `{"data":[{"url":"/artifacts/content?id=%s"}]}`, out)
		default:
			t.Errorf("unexpected %s", r.URL.Path)
		}
	}))
	defer server.Close()
	m.Server = server.URL
	f := river()
	f.Production.Still = id
	f.Production.Selections = []TrackedSelection{{Still: true, Source: id, To: 1, Label: "corner", Keys: []MaskKeyframe{{Strokes: selectionBox(.75, .25, 1)(.75)}}}}
	film := m.create(f)
	op := testcheck.Must(OperationNamed("alternate"))(t)
	try := func(preset string, strength float64, detail int) (any, error) {
		body := fmt.Sprintf(`{"film":%q,"revision":%d,"source":%q,"object":{"recipe":%q,"preset":%q,"strength":%g,"detail":%d,"instruction":"snow","seed":9}}`, film.ID, film.Revision, id, editor, preset, strength, detail)
		return op.Do(ctx, m.Studio, []byte(body))
	}
	for _, strength := range []float64{0, -1, 1.1} {
		if _, err := try("paint", strength, 2); err == nil {
			t.Errorf("accepted strength %g", strength)
		}
	}
	if _, err := try("text", .37, 2); err == nil {
		t.Error("accepted text section")
	}
	if _, err := try("paint", .37, 3); err == nil {
		t.Error("rounded window cropped the selection")
	}
	result := testcheck.Must(try("paint", .37, 2))(t)
	data, _, err := m.file(ctx, result.(artifact.ID))
	testcheck.NoError(t, err)
	pic := testcheck.Must(editImage(data))(t)
	if pic.Bounds() != source.Bounds() || pic.At(37, 25) != white.At(37, 25) || pic.At(22, 18) != source.At(22, 18) || draws.Load() != 1 {
		t.Fatalf("repaint moved or drew outside the selection: %v %v %v in %d draws", pic.Bounds(), pic.At(37, 25), pic.At(22, 18), draws.Load())
	}
}

func TestStillFrameVersionCarriesItsSelection(t *testing.T) {
	t.Parallel()
	for _, left := range []int{-1, -4} {
		m := newServed(t)
		ctx := t.Context()
		src := image.NewNRGBA(image.Rect(0, 0, 12, 8))
		for i := range src.Pix {
			src.Pix[i] = byte(i)
		}
		id := m.keep(testcheck.Must(pngPicture(src))(t), media.PNGMediaType)
		f := river()
		f.Production.Still = id
		mask := TrackedSelection{Still: true, Label: "Sign", Source: id, To: 1, Feather: 1, Keys: []MaskKeyframe{{Strokes: selectionBox(.25, .25, .75)(.25)}}}
		f.Production.Selections = []TrackedSelection{mask}
		film := m.create(f)
		ask := askAlternate{Film: film.ID, Revision: film.Revision, Source: id, Object: &objectEdit{Extend: &media.CanvasExtension{Left: left, Bottom: -1}}}
		result := testcheck.Must(m.alternate(ctx, ask))(t)
		next := film.Production
		next.Still = result
		next.Alternates = []Alternate{{Source: id, Picture: result, Kind: "still", Name: "Crop", Inputs: &alternateInputs{Request: ask}}}
		now := testcheck.Must(m.Edit(ctx, Edit{Film: film.ID, At: []string{"production"}, Was: testcheck.Must(json.Marshal(film.Production))(t), To: testcheck.Must(json.Marshal(next))(t)}))(t)
		if now.Production.Still != result || now.Production.Selections[0].Source != id {
			t.Fatal("original selection lost")
		}
		if left == -1 {
			if len(now.Production.Selections) != 2 || now.Production.Selections[1].Source != result {
				t.Fatal("missing translated mask")
			}
			old := mask.MaskAt(0, 12, 8)
			got := testcheck.Must(m.selectionMask(ctx, now.Production.Selections[1], 0, 11, 7))(t)
			for y := range 7 {
				for x := range 11 {
					if got.AlphaAt(x, y) != old.AlphaAt(x+1, y) {
						t.Fatalf("moved feather at %d,%d", x, y)
					}
				}
			}
		} else if len(now.Production.Selections) != 1 {
			t.Fatal("copied a clipped mask")
		}
		back := testcheck.Must(m.history(ctx, askHistory{Film: film.ID}))(t)
		if back.Production.Still != id || len(back.Production.Selections) != 1 || len(back.Production.Alternates) != 0 {
			t.Fatal("undo did not restore the original")
		}
	}
}
