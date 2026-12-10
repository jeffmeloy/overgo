// Package mediatest holds the media tests' helpers, kept out of internal/testutil so editing them rebuilds only media
// test packages (SQA-628): a picture's canonical pixels, the output the coverage accepted for a frozen request, and the
// record of every exact output pin a GPU test holds, keyed by the numeric environment it holds on.
package mediatest

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"image"
	"image/draw"
	"image/png"
	"testing"

	"overgo/internal/testcheck"
)

// CanonicalPixels decodes a PNG into its canonical opaque RGBA byte sequence
// prefixed with 4-byte big-endian width and height. Comparing or hashing
// decoded pixels instead of re-encoded PNG deflate streams keeps bit-exact
// pixel pins invariant across Go compress/flate versions, compression levels,
// and PNG filter heuristics.
func CanonicalPixels(t testing.TB, encoded []byte) []byte {
	t.Helper()
	decoded := testcheck.Must(png.Decode(bytes.NewReader(encoded)))(t)
	bounds := decoded.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	canvas := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(canvas, canvas.Bounds(), decoded, bounds.Min, draw.Src)
	out := make([]byte, 8+len(canvas.Pix))
	binary.BigEndian.PutUint32(out[0:4], uint32(w))
	binary.BigEndian.PutUint32(out[4:8], uint32(h))
	copy(out[8:], canvas.Pix)
	return out
}

// PixelDigest is the lowercase SHA-256 hex digest of CanonicalPixels(t, encoded).
func PixelDigest(t testing.TB, encoded []byte) string {
	t.Helper()
	sum := sha256.Sum256(CanonicalPixels(t, encoded))
	return hex.EncodeToString(sum[:])
}

// PixelGap says how a PNG's canonical pixels part from another's: their sizes, or how many of their RGBA values
// differ and by how many levels at most. It measures the gap a failure names, and bounds nothing.
func PixelGap(t testing.TB, encoded, other []byte) string {
	t.Helper()
	got, want := CanonicalPixels(t, encoded), CanonicalPixels(t, other)
	if !bytes.Equal(got[:8], want[:8]) {
		return fmt.Sprintf("its size, %dx%d, is not %dx%d", binary.BigEndian.Uint32(got[0:4]), binary.BigEndian.Uint32(got[4:8]),
			binary.BigEndian.Uint32(want[0:4]), binary.BigEndian.Uint32(want[4:8]))
	}
	differing, largest := 0, 0
	for at := 8; at < len(want); at++ {
		if moved := max(int(got[at])-int(want[at]), int(want[at])-int(got[at])); moved != 0 {
			differing, largest = differing+1, max(largest, moved)
		}
	}
	return fmt.Sprintf("%d of its %d RGBA values differ, by at most %d levels", differing, len(want)-8, largest)
}
