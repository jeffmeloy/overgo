// Package hfconvert_test holds the Gemma 4 conversion to what it serves through the packages that open models: a
// projector opened from a checkpoint's own directory is the one its conversion writes.
package hfconvert_test

import (
	"image"
	"image/color"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/gemma4convert"
	"overgo/internal/gemma4convert/gemma4test"
	"overgo/internal/hfconvert"
	"overgo/internal/projector"
	"overgo/internal/testcheck"
)

// TestAProjectorIsReadFromItsPublishedFiles: a Gemma 4 checkpoint's media projector opens from the checkpoint's own
// directory, as its text does, with nothing written there, and is the projector its conversion writes: the same spec,
// and the same embeddings of a picture to the bit. gemma-4-12B-it's vision was reachable only through a converted copy,
// which the rule that a model is served from its tensors as published forbids (judge-calibration/published-tower).
func TestAProjectorIsReadFromItsPublishedFiles(t *testing.T) {
	t.Parallel()
	directory := gemma4test.PublishedCheckpoint(t)
	published := testcheck.Must(os.ReadDir(directory))(t)

	converted := filepath.Join(t.TempDir(), "mmproj.gguf")
	testcheck.Must(gemma4convert.Convert(gemma4convert.Options{Directory: directory, MMProjPath: converted}))(t)
	fromFile := testcheck.Must(projector.OpenAs[*projector.Gemma4Runner](t.Context(), converted, projector.OpenOptions{}))(t)
	defer fromFile.Close()
	fromDirectory := testcheck.Must(projector.OpenAs[*projector.Gemma4Runner](t.Context(), directory, projector.OpenOptions{Directory: hfconvert.OpenProjectorDirectory}))(t)
	defer fromDirectory.Close()
	if fromFile.Spec != fromDirectory.Spec {
		t.Fatalf("the projector read from the directory has spec %+v, the converted one %+v", fromDirectory.Spec, fromFile.Spec)
	}
	picture := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for index := range picture.Pix {
		picture.Pix[index] = uint8(index * 7)
	}
	picture.Set(0, 0, color.RGBA{R: 255, A: 255})
	want := testcheck.Must(fromFile.EncodeImage(t.Context(), picture))(t)
	got := testcheck.Must(fromDirectory.EncodeImage(t.Context(), picture))(t)
	if len(want.Embeddings.Data) == 0 || !slices.ContainsFunc(want.Embeddings.Data, func(value float32) bool { return value != 0 }) {
		t.Fatalf("the converted projector embedded the picture as %v, want values", want.Embeddings.Data)
	}
	if !slices.Equal(got.Embeddings.Data, want.Embeddings.Data) || got.GridH != want.GridH || got.GridW != want.GridW {
		t.Fatalf("the projector read from the directory embedded the picture as %v (%d x %d), the converted one as %v (%d x %d)",
			got.Embeddings.Data, got.GridH, got.GridW, want.Embeddings.Data, want.GridH, want.GridW)
	}
	if after := testcheck.Must(os.ReadDir(directory))(t); len(after) != len(published) {
		t.Fatalf("reading the projector from the directory left %d entries in it, want the %d published", len(after), len(published))
	}
}
