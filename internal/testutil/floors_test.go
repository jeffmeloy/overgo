package testutil

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"testing"

	"overgo/internal/testcheck"
)

func encodeTestPNG(t *testing.T, width, height int, pixel func(x, y int) color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			img.SetRGBA(x, y, pixel(x, y))
		}
	}
	var buf bytes.Buffer
	testcheck.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

// TestAFloorIsSetFromItsRecordingsOwnSpread verifies FloorFromSpread derives a floor strictly between a recording's
// same-seed pass agreement and its different-seed agreement, refuses recordings whose seeds do not stand apart, and
// refuses cases missing a declared floor before any draw runs.
func TestAFloorIsSetFromItsRecordingsOwnSpread(t *testing.T) {
	t.Parallel()
	floor := testcheck.Must(FloorFromSpread(36.0, 12.0))(t)
	if !(floor > 12.0 && floor < 36.0) {
		t.Fatalf("FloorFromSpread(36, 12) = %.2f; want strictly between 12 and 36", floor)
	}
	exactFloor := testcheck.Must(FloorFromSpread(math.Inf(1), 14.0))(t)
	if !(exactFloor > 14.0) || math.IsInf(exactFloor, 0) {
		t.Fatalf("FloorFromSpread(+Inf, 14) = %.2f; want finite floor > 14", exactFloor)
	}
	if _, err := FloorFromSpread(12.0, 14.0); err == nil {
		t.Error("FloorFromSpread accepted a second seed closer than same-seed pass")
	}
	floors := map[string]MediaFloor{"case-a": {Latent: floor, Picture: 24.0}}
	if err := CheckFloors([]string{"case-a", "undeclared"}, floors); err == nil {
		t.Error("CheckFloors accepted a case with no declared floor")
	}
	testcheck.NoError(t, CheckFloors([]string{"case-a"}, floors))
	testcheck.NoError(t, HoldFloor("case-a", MediaReading{Latent: 30.0, Picture: 28.0, ControlLatent: 10.0, ControlPicture: 12.0, HasControlPic: true}, floors["case-a"]))
	if err := HoldFloor("case-a", MediaReading{Latent: 30.0, Picture: 28.0, ControlLatent: 25.0}, floors["case-a"]); err == nil {
		t.Error("HoldFloor accepted a changed-input control above the latent floor")
	}
	if err := HoldFloor("case-a", MediaReading{Latent: 30.0, Picture: 28.0, ControlLatent: 10.0, ControlPicture: 25.0, HasControlPic: true}, floors["case-a"]); err == nil {
		t.Error("HoldFloor accepted a changed-input control picture above the picture floor")
	}
}

// TestAFrameIsHeldToItsFloorAsAPictureIs verifies that ClipMeans scores every frame of a clip through the
// same square-mean picture scorer used for still pictures, passes matching clips, and drops below the floor when a
// single frame diverges.
func TestAFrameIsHeldToItsFloorAsAPictureIs(t *testing.T) {
	t.Parallel()
	makeFrame := func(shift uint8) []byte {
		return encodeTestPNG(t, 32, 32, func(x, y int) color.RGBA {
			return color.RGBA{R: uint8((x*7 + int(shift)) % 256), G: uint8((y*7 + int(shift)) % 256), B: uint8(((x + y) * 3) % 256), A: 255}
		})
	}
	want := [][]byte{makeFrame(0), makeFrame(20), makeFrame(40)}
	near := [][]byte{makeFrame(1), makeFrame(21), makeFrame(41)}
	ref := testcheck.Must(PNGClip(want))(t)
	var decoded ClipMeans
	for _, frame := range near {
		decoded.Add(testcheck.Must(png.Decode(bytes.NewReader(frame)))(t))
	}
	minDB, perFrame, err := decoded.Decibels(ref)
	testcheck.NoError(t, err)
	if len(perFrame) != 3 || !(minDB > 30.0) {
		t.Fatalf("matching clip scored min=%.2f dB (%v); want 3 frames > 30 dB", minDB, perFrame)
	}
	for i, db := range perFrame {
		if db != testcheck.Must(PictureDecibels(near[i], want[i], DefaultFloorSquare))(t) {
			t.Fatalf("frame %d differs from the picture score", i)
		}
	}
	if _, _, err := decoded[:2].Decibels(ref); err == nil {
		t.Fatal("accepted a truncated clip")
	}
	// Corrupt one frame: the clip's minimum dB must drop below the floor.
	corrupted := [][]byte{near[0], makeFrame(180), near[2]}
	badMin, _, err := testcheck.Must(PNGClip(corrupted))(t).Decibels(ref)
	testcheck.NoError(t, err)
	if !(badMin < 20.0) {
		t.Fatalf("clip with corrupted frame 1 scored min=%.2f dB; want < 20 dB", badMin)
	}
	// Mismatched picture sizes are refused before scoring.
	smaller := encodeTestPNG(t, 16, 16, func(x, y int) color.RGBA { return color.RGBA{R: uint8(x * 10), G: uint8(y * 10), B: 50, A: 255} })
	if _, err := PictureDecibels(smaller, want[0], DefaultFloorSquare); err == nil {
		t.Error("PictureDecibels accepted pictures of different sizes")
	}
}

// TestAReferenceOfNoSignalIsRefused verifies that zero latents, flat single-colour pictures, and clips of flat frames
// are all refused as references.
func TestAReferenceOfNoSignalIsRefused(t *testing.T) {
	t.Parallel()
	if _, err := LatentDecibels([]float32{0.5, -0.25}, []float32{0, 0}); err == nil {
		t.Error("LatentDecibels accepted an all-zero reference")
	}
	if db, err := LatentDecibels([]float32{0.5, -0.25}, []float32{0.5, -0.25}); err != nil || !math.IsInf(db, 1) {
		t.Errorf("LatentDecibels exact match = (%v, %v); want (+Inf, nil)", db, err)
	}
	flat := encodeTestPNG(t, 32, 32, func(x, y int) color.RGBA { return color.RGBA{R: 128, G: 128, B: 128, A: 255} })
	if _, err := PictureDecibels(flat, flat, DefaultFloorSquare); err == nil {
		t.Error("PictureDecibels accepted a flat reference picture")
	}
	clip := testcheck.Must(PNGClip([][]byte{flat, flat}))(t)
	if _, _, err := clip.Decibels(clip); err == nil {
		t.Error("accepted a clip of flat frames as a reference")
	}
}
