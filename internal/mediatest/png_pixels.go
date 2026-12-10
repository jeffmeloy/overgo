// Package mediatest holds the media tests' helpers, kept out of internal/testutil so editing them rebuilds only media
// test packages (SQA-628): a picture's canonical pixels, the output the coverage accepted for a frozen request, and the
// record of every exact output pin a GPU test holds, keyed by the numeric environment it holds on.
package mediatest

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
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
