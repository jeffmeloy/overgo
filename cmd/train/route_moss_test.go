package main

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata"
)

// mossRouteFixture writes a compact checkpoint's manifest of gradient pictures
// and captions, and returns the checkpoint and the manifest.
func mossRouteFixture(t *testing.T) (root, manifest string) {
	t.Helper()
	base := t.TempDir()
	root = testutil.ExtractTarGzipInto(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db", filepath.Join(base, "models", "moss"))
	// The checkpoint's layout: its weights are all in the components model_index.json names.
	testcheck.NoError(t, os.Remove(filepath.Join(root, "reference.safetensors")))
	directory := filepath.Join(base, "datasets", "pictures")
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	var lines bytes.Buffer
	for index, caption := range []string{"a red square", "a green square", "a blue square"} {
		picture := image.NewRGBA(image.Rect(0, 0, mossRouteSize, mossRouteSize))
		for y := range mossRouteSize {
			for x := range mossRouteSize {
				shade := [3]uint8{uint8(4 * x), uint8(4 * y), 32}
				shade[index] = 240
				picture.SetRGBA(x, y, color.RGBA{shade[0], shade[1], shade[2], 255})
			}
		}
		var encoded bytes.Buffer
		testcheck.NoError(t, png.Encode(&encoded, picture))
		name := fmt.Sprintf("picture-%d.png", index)
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, name), encoded.Bytes(), 0o600))
		fmt.Fprintf(&lines, "%s\t%s\n", name, caption)
	}
	manifest = filepath.Join(directory, "pictures.tsv")
	testcheck.NoError(t, os.WriteFile(manifest, lines.Bytes(), 0o600))
	return root, manifest
}

// TestInterleavedRowsKeepTheProcessorsRange holds a picture to the signed unit
// range the encoder reads, which is the processor's own. Stretching it again
// makes the pictures darker and harsher, and training then learns exactly that
// while its loss falls.
func TestInterleavedRowsKeepTheProcessorsRange(t *testing.T) {
	t.Parallel()
	picture := image.NewRGBA(image.Rect(0, 0, 2, 2))
	picture.SetRGBA(0, 0, color.RGBA{255, 255, 255, 255})
	picture.SetRGBA(1, 1, color.RGBA{0, 0, 0, 255})
	var encoded bytes.Buffer
	testcheck.NoError(t, png.Encode(&encoded, picture))
	example := testcheck.Must(trainingdata.ImageProcessor(trainingdata.RoleTarget)(t.Context(), trainingdata.RawRecord{ID: "picture", Group: "picture", Data: encoded.Bytes()}))(t)
	rows := testcheck.Must(interleavedRows(example.Values[0], 2))(t)
	const channels = 3
	for channel := range channels {
		if white, black := rows[channel], rows[len(rows)-channels+channel]; white != 1 || black != -1 {
			t.Fatalf("channel %d: white %v, black %v, want 1 and -1", channel, white, black)
		}
	}
}

// mossRouteSize is a compact checkpoint's smallest picture.
const mossRouteSize = 32
