//go:build modeltest

package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"image"
	"image/draw"
	"image/png"
	"maps"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// BenchmarkStillEditDrift repeats the full edit comparison on request.
// Use -benchtime=1x for a new set of readings. The ordinary check
// replays the saved comparison without regenerating 16 pictures.
func BenchmarkStillEditDrift(t *testing.B) {
	live := testcheck.Must(dataroot.Resolve())(t)
	for _, editor := range []struct{ name, path string }{
		{"klein", live.References("flux2-klein-4b", "004c5cd45fc1b6f0")},
		{"kontext", live.References("bookstudio", "flux1-kontext")},
		{"moss", live.ResolveModelPath("moss-ultra")},
	} {
		t.Run(editor.name, func(t *testing.B) {
			for t.Loop() {
				measureStillEditor(t, live, editor.name, editor.path)
			}
		})
	}
}

func measureStillEditor(t testing.TB, live dataroot.Roots, name, sourcePath string) {
	t.Helper()
	if name == "moss" {
		// Keep the staged checkpoint on the data volume. It can
		// exceed the entire temporary filesystem in memory.
		t.Setenv("TMPDIR", live.Scratch())
	}
	roots, db := activated.Root(t)
	defer func() {
		_, err := capabilityruntime.ReleaseIdleSessions(context.Background())
		testcheck.NoError(t, err)
	}()
	path := sourcePath
	if name == "moss" {
		// The Studio preset names both adapters. Use the Ultra
		// base with its own weights and the shared pipeline files,
		// as in latentimage's ultraModelRoot.
		path = filepath.Join(roots.Models, "repaint")
		overgodbtest.StageDir(t, path, sourcePath)
		sft := live.ResolveModelPath("MOSS-Image-SFT-797fa8e678b4f")
		for _, name := range []string{"model_index.json", "scheduler/scheduler_config.json", "transformer/config.json",
			"text_encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja", "vae/config.json"} {
			overgodbtest.StageFile(t, filepath.Join(path, name), filepath.Join(sft, name))
		}
	}
	id := activated.Capability(t, db, path, recipe.TaskImageGen).ID
	catalog := maps.Clone(mediacapability.Catalog())
	cap := catalog[recipe.TaskImageGen]
	execute := cap.Execute
	var rawPicture []byte
	cap.Execute = func(ctx context.Context, store artifact.Repository, path string, sel modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		result, err := execute(ctx, store, path, sel, raw)
		if err == nil {
			rawPicture = capabilityruntime.Unwrap(result).(latentimage.EncodedImage).Data
		}
		return result, err
	}
	catalog[recipe.TaskImageGen] = cap
	post, keep := studioRequests(t, roots, db, catalog)
	for _, scene := range stillScenes {
		base := cmp.Or(live.Source, filepath.Dir(live.Store))
		source := testcheck.Must(os.ReadFile(dataroot.ReadPath(filepath.Join(base, "bookstudio/dcc_v14_painterly/v2/assets", scene.file))))(t)
		if artifact.SHA256Hex(source) != scene.digest {
			t.Fatal("different location card")
		}
		picture := testcheck.Must(png.Decode(bytes.NewReader(source)))(t)
		size := picture.Bounds().Size()
		file := keep(source, media.PNGMediaType)
		selection := driftSelection(file, scene.box, size)
		mask := selection.MaskAt(0, size.X, size.Y)
		if media.SelectionBounds(mask) != scene.box {
			t.Fatal("selection moved")
		}
		var saved bookstudio.Saved
		post("/bookstudio/create", map[string]any{"title": scene.file, "production": bookstudio.Production{Still: file, Selections: []bookstudio.TrackedSelection{selection}}}, &saved)
		strengths := []float64{0}
		if name == "moss" {
			strengths = []float64{.72, 1}
		}
		for _, strength := range strengths {
			for _, detail := range []int{1, 2} {
				object := map[string]any{"recipe": id, "instruction": scene.instruction, "seed": driftSeed, "detail": detail}
				multiple := 1
				if strength != 0 {
					object["preset"] = driftRepaint
					object["strength"] = strength
					multiple = 32
				}
				rawPicture = nil
				var alternate artifact.ID
				started := time.Now()
				post("/bookstudio/alternate", map[string]any{"film": saved.Film, "revision": saved.Revision, "source": file, "object": object}, &alternate)
				r := driftReading{Saved: saved, Selection: selection, Instruction: scene.instruction, Editor: name, Recipe: id, Detail: detail, Strength: strength, Seconds: time.Since(started).Seconds(), Output: artifact.SHA256Hex(rawPicture)}
				r.measure(t, picture, mask, multiple, rawPicture, alternate)
				checkDrift(t, r)
				t.Logf("reading %s", testcheck.Must(json.Marshal(r))(t))
			}
		}
	}
}

func (r *driftReading) measure(t testing.TB, picture image.Image, mask *image.Alpha, multiple int, rawPicture []byte, alternate artifact.ID) {
	t.Helper()
	raw := testcheck.Must(png.Decode(bytes.NewReader(rawPicture)))(t)
	r.Canvas = raw.Bounds().Size()
	// Replay Studio's exact crop and output fit. Inspect the unblended
	// window and its one-pixel outer edge before the compositor runs.
	result := testcheck.Must(media.MaskedCompositeAtDetail(picture, mask, nil, r.Detail, multiple, func(ref image.Image) (image.Image, error) {
		r.Window = ref.Bounds()
		box := image.Rectangle{Max: r.Window.Size()}
		crop := image.NewNRGBA(box)
		draw.Draw(crop, box, ref, r.Window.Min, draw.Src)
		area := image.NewAlpha(box)
		draw.Draw(area, box, mask, r.Window.Min, draw.Src)
		fit := func(img image.Image) image.Image {
			if img.Bounds().Size() == box.Size() {
				return img
			}
			return media.ResizeBicubic(img, box.Dx(), box.Dy())
		}
		resized := image.Image(crop)
		if box.Size() != r.Canvas {
			resized = media.ResizeBicubic(crop, r.Canvas.X, r.Canvas.Y)
		}
		edited := fit(raw)
		r.Resize = testcheck.Must(media.RegionChange(crop, fit(resized), area))(t)
		r.Protected = testcheck.Must(media.RegionChange(crop, edited, area))(t)
		edge := image.NewAlpha(box)
		draw.Draw(edge, box, image.Opaque, image.Point{}, draw.Src)
		subject := media.SelectionBounds(area)
		draw.Draw(edge, subject.Inset(-1), image.Transparent, image.Point{}, draw.Src)
		draw.Draw(edge, subject, image.Opaque, image.Point{}, draw.Src)
		r.Edge = testcheck.Must(media.RegionChange(crop, edited, edge))(t)
		return edited, nil
	}))(t)
	if artifact.SHA256Hex(pngBytes(t, result)) != alternate.DigestHex() {
		t.Fatal("the crop replay did not reproduce the saved composite")
	}
}
