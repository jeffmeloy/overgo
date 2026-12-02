package media

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"image/png"
	"math"
	"os"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestScaleMatchesComfyUIsImageScale holds the scaling of image to image's source (moss-ultra-sections/img2img) to
// ComfyUI's ImageScale at lanczos with a centre crop, run as it is (scripts/python_golden_references/
// comfy_image_scale_golden.py, Pillow 12.3.0): a 160 x 96 crop of the recorder's input scaled to its own size (a copy,
// through ComfyUI's 8-bit round trip), down, up, cropped to a square, to a portrait, to sizes no scale divides and to a
// thin strip, each to the bytes ComfyUI gives. A crop margin that rounds half way rounds to even, as Python's does.
func TestScaleMatchesComfyUIsImageScale(t *testing.T) {
	t.Parallel()
	var golden struct {
		Source string `json:"source_sha256"`
		Cases  []struct {
			Width  int    `json:"width"`
			Height int    `json:"height"`
			RGB    string `json:"rgb_sha256"`
		} `json:"cases"`
		Bilinear []struct {
			Width   int    `json:"width"`
			Height  int    `json:"height"`
			Float32 string `json:"float32_sha256"`
		} `json:"bilinear"`
	}
	testcheck.NoError(t, jsonfile.Decode("testdata/comfy_scale/scale.json", &golden))
	data := testcheck.Must(os.ReadFile("testdata/comfy_scale/source.png"))(t)
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != golden.Source {
		t.Fatalf("the source hashes %x; want the one the golden scaled, %s", sum, golden.Source)
	}
	file := testcheck.Must(os.Open("testdata/comfy_scale/source.png"))(t)
	defer file.Close()
	picture := testcheck.Must(png.Decode(file))(t)
	if len(golden.Cases) == 0 {
		t.Fatal("the golden scales to no canvas")
	}
	for _, scaled := range golden.Cases {
		levels := testcheck.Must(ScaleLikeComfyUI(picture, scaled.Width, scaled.Height))(t)
		if sum := sha256.Sum256(levels); hex.EncodeToString(sum[:]) != scaled.RGB {
			t.Errorf("scaled to %dx%d, the picture hashes %x; want ComfyUI's %s", scaled.Width, scaled.Height, sum, scaled.RGB)
		}
	}
	// At bilinear without a crop, as the depth section scales its map back, ComfyUI scales the picture's float32 values
	// over 255: up, down and to sizes no scale divides, each to ComfyUI's float32 bytes (moss-ultra-sections/depth).
	bounds := picture.Bounds()
	unit := make([]float32, 0, bounds.Dx()*bounds.Dy()*RGBChannels)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			r, g, b, _ := picture.At(x, y).RGBA()
			unit = append(unit, float32(r>>8)/UnitLevels, float32(g>>8)/UnitLevels, float32(b>>8)/UnitLevels)
		}
	}
	if len(golden.Bilinear) == 0 {
		t.Fatal("the golden scales bilinearly to no canvas")
	}
	for _, scaled := range golden.Bilinear {
		values := testcheck.Must(BilinearLikeComfyUI(unit, bounds.Dy(), bounds.Dx(), RGBChannels, scaled.Height, scaled.Width))(t)
		data := make([]byte, 0, 4*len(values))
		for _, value := range values {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(value))
		}
		if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != scaled.Float32 {
			t.Errorf("scaled bilinearly to %dx%d, the picture hashes %x; want ComfyUI's %s", scaled.Width, scaled.Height, sum, scaled.Float32)
		}
	}
	for _, crop := range []struct{ inputWidth, inputHeight, width, height, left, top int }{
		{1024, 576, 1024, 576, 0, 0}, {1024, 576, 576, 576, 224, 0}, {576, 1024, 1024, 576, 0, 350}, {5, 2, 2, 2, 2, 0}, {7, 2, 2, 2, 2, 0},
	} {
		if left, top := centreCrop(crop.inputWidth, crop.inputHeight, crop.width, crop.height); left != crop.left || top != crop.top {
			t.Errorf("a %dx%d picture cropped for %dx%d loses %d and %d a side; want %d and %d", crop.inputWidth, crop.inputHeight, crop.width, crop.height, left, top, crop.left, crop.top)
		}
	}
	if _, err := ScaleLikeComfyUI(picture, 0, 10); err == nil {
		t.Error("a canvas of no width was scaled to; want it refused")
	}
}

// TestFramesAreSizedAsComfyUIsCommonUpscaleDoes holds ScaleBilinearLikeComfyUI
// to comfy.utils.common_upscale(..., "bilinear", "center"): exact copy when the
// size matches, centre-crop (half-to-even) followed by align_corners=False
// bilinear interpolation when aspect or size differs, and refusal of invalid
// images or dimensions.
func TestFramesAreSizedAsComfyUIsCommonUpscaleDoes(t *testing.T) {
	t.Parallel()
	file := testcheck.Must(os.Open("testdata/comfy_scale/source.png"))(t)
	defer file.Close()
	picture := testcheck.Must(png.Decode(file))(t)
	bounds := picture.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()

	// Helper: extract full float32 RGB [srcH, srcW, 3] matching ComfyUI LoadImage.
	full := make([]float32, srcW*srcH*RGBChannels)
	for y := range srcH {
		for x := range srcW {
			r, g, b, _ := picture.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			at := (y*srcW + x) * RGBChannels
			full[at], full[at+1], full[at+2] = float32(r>>8)/UnitLevels, float32(g>>8)/UnitLevels, float32(b>>8)/UnitLevels
		}
	}

	// Exact size: bit-identical to full [0, 1] float32.
	same := testcheck.Must(ScaleBilinearLikeComfyUI(picture, srcW, srcH))(t)
	if len(same) != len(full) {
		t.Fatalf("same-size len=%d, want %d", len(same), len(full))
	}
	for i := range full {
		if same[i] != full[i] {
			t.Fatalf("same-size pixel[%d] = %g, want %g", i, same[i], full[i])
		}
	}

	// Aspect-preserving and aspect-cropping targets (landscape, portrait, square, odd dims):
	// must equal manual CropLikeComfyUI followed by BilinearLikeComfyUI bit-for-bit.
	for _, tc := range []struct{ w, h int }{
		{80, 48},   // same aspect, downscale
		{320, 192}, // same aspect, upscale
		{96, 96},   // narrower aspect -> horizontal centre crop
		{48, 96},   // portrait -> wide horizontal centre crop
		{160, 40},  // wider aspect -> vertical centre crop
		{73, 55},   // non-divisible aspect and scale
	} {
		got := testcheck.Must(ScaleBilinearLikeComfyUI(picture, tc.w, tc.h))(t)
		left, top, cw, ch, err := CropLikeComfyUI(srcW, srcH, tc.w, tc.h)
		testcheck.NoError(t, err)
		cropped := make([]float32, cw*ch*RGBChannels)
		for y := range ch {
			srcOff := ((top+y)*srcW + left) * RGBChannels
			copy(cropped[y*cw*RGBChannels:(y+1)*cw*RGBChannels], full[srcOff:srcOff+cw*RGBChannels])
		}
		want := cropped
		if cw != tc.w || ch != tc.h {
			want = testcheck.Must(BilinearLikeComfyUI(cropped, ch, cw, RGBChannels, tc.h, tc.w))(t)
		}
		if len(got) != len(want) {
			t.Fatalf("%dx%d len=%d, want %d", tc.w, tc.h, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%dx%d mismatch at %d: got %g, want %g", tc.w, tc.h, i, got[i], want[i])
			}
		}
	}

	if _, err := ScaleBilinearLikeComfyUI(nil, 16, 16); err == nil {
		t.Error("nil image scaled; want refusal")
	}
	if _, err := ScaleBilinearLikeComfyUI(picture, 0, 16); err == nil {
		t.Error("zero width scaled; want refusal")
	}
}
