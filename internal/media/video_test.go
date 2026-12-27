package media

import (
	"bytes"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"path/filepath"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

func TestValidateEncodedRGBVideo(t *testing.T) {
	testcheck.NoError(t, ValidateEncodedRGBVideo([]byte{1}, GIFMediaType, GIFMediaType, 1, RGBChannels, 2, 2, 8))
	if err := ValidateEncodedRGBVideo(nil, GIFMediaType, GIFMediaType, 1, RGBChannels, 2, 2, 8); err == nil {
		t.Fatal("accepted empty encoded video")
	}
}

func TestValidatePlanarVideo(t *testing.T) {
	testcheck.NoError(t, ValidatePlanarVideo(make([]float32, 3*2*4*4), 3, 2, 4, 4))
	if err := ValidatePlanarVideo(make([]float32, 1), 3, 2, 4, 4); err == nil {
		t.Fatal("accepted mismatched planar video")
	}
}

func TestDecodeGIFCompositesDisposalAndSamples(t *testing.T) {
	palette := color.Palette{
		color.RGBA{}, color.RGBA{R: ^uint8(0), A: ^uint8(0)},
		color.RGBA{G: ^uint8(0), A: ^uint8(0)}, color.RGBA{B: ^uint8(0), A: ^uint8(0)},
	}
	full := image.NewPaletted(image.Rect(0, 0, tensor.PairedExtent, tensor.SingletonExtent), palette)
	full.Pix = []uint8{tensor.SingletonExtent, tensor.SingletonExtent}
	green := image.NewPaletted(image.Rect(0, 0, tensor.SingletonExtent, tensor.SingletonExtent), palette)
	green.Pix = []uint8{tensor.PairedExtent}
	blue := image.NewPaletted(image.Rect(tensor.SingletonExtent, 0, tensor.PairedExtent, tensor.SingletonExtent), palette)
	blue.Pix = []uint8{RGBChannels}
	final := image.NewPaletted(image.Rect(0, 0, tensor.SingletonExtent, tensor.SingletonExtent), palette)
	final.Pix = []uint8{tensor.PairedExtent}
	encoded := gif.GIF{
		Image:    []*image.Paletted{full, green, blue, final},
		Delay:    []int{tensor.SingletonExtent, tensor.SingletonExtent, tensor.SingletonExtent, tensor.SingletonExtent},
		Disposal: []byte{gif.DisposalNone, gif.DisposalBackground, gif.DisposalPrevious, gif.DisposalNone},
		Config:   image.Config{ColorModel: palette, Width: tensor.PairedExtent, Height: tensor.SingletonExtent},
	}
	var data bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&data, &encoded))
	frames := testcheck.Must(DecodeGIF(bytes.NewReader(data.Bytes()), len(encoded.Image)))(t)
	if len(frames) != len(encoded.Image) {
		t.Fatalf("frames = %d", len(frames))
	}
	want := [][tensor.PairedExtent]color.RGBA{
		{{R: ^uint8(0), A: ^uint8(0)}, {R: ^uint8(0), A: ^uint8(0)}},
		{{G: ^uint8(0), A: ^uint8(0)}, {R: ^uint8(0), A: ^uint8(0)}},
		{{A: ^uint8(0)}, {B: ^uint8(0), A: ^uint8(0)}},
		{{G: ^uint8(0), A: ^uint8(0)}, {R: ^uint8(0), A: ^uint8(0)}},
	}
	for frameIndex, frame := range frames {
		for x := range tensor.PairedExtent {
			got := color.RGBAModel.Convert(frame.At(x, tensor.FirstOffset)).(color.RGBA)
			if got != want[frameIndex][x] {
				t.Fatalf("frame %d pixel %d = %v, want %v", frameIndex, x, got, want[frameIndex][x])
			}
		}
	}
	sampled := testcheck.Must(DecodeGIF(bytes.NewReader(data.Bytes()), RGBChannels))(t)
	if len(sampled) != RGBChannels || color.RGBAModel.Convert(sampled[tensor.PairedExtent].At(0, 0)).(color.RGBA) != want[len(want)-tensor.SingletonExtent][tensor.FirstOffset] {
		t.Fatalf("sampled frames = %d", len(sampled))
	}
}

func TestDecodeEncodedVideoGIF(t *testing.T) {
	var data bytes.Buffer
	frames := &gif.GIF{Image: []*image.Paletted{
		image.NewPaletted(image.Rect(0, 0, tensor.PairedExtent, tensor.PairedExtent), color.Palette{color.Black, color.White}),
		image.NewPaletted(image.Rect(0, 0, tensor.PairedExtent, tensor.PairedExtent), color.Palette{color.Black, color.White}),
	}, Delay: []int{tensor.SingletonExtent, tensor.SingletonExtent}}
	testcheck.NoError(t, gif.EncodeAll(&data, frames))
	decoded := testcheck.Must(DecodeEncodedVideo(t.Context(), data.Bytes(), "", tensor.PairedExtent, tensor.SingletonExtent))(t)
	if len(decoded) != tensor.SingletonExtent || decoded[tensor.FirstOffset].Bounds() != image.Rect(0, 0, tensor.PairedExtent, tensor.PairedExtent) {
		t.Fatalf("decoded frames = %d, bounds=%v", len(decoded), decoded[tensor.FirstOffset].Bounds())
	}
}

func TestVideoFrameBoundaries(t *testing.T) {
	var stream bytes.Buffer
	for _, c := range []color.Gray16{{Y: 1234}, {Y: 45678}} {
		frame := image.NewGray16(image.Rect(0, 0, 1, 1))
		frame.SetGray16(0, 0, c)
		testcheck.NoError(t, png.Encode(&stream, frame))
	}
	raw := stream.Bytes()
	frames := testcheck.Must(DecodePNGFrames(bytes.NewReader(raw), 3))(t)
	if len(frames) != 2 || frames[0].At(0, 0) != (color.Gray16{Y: 1234}) || frames[1].At(0, 0) != (color.Gray16{Y: 45678}) {
		t.Fatal("expected two complete 16-bit frames at clean EOF")
	}
	short := raw[:len(raw)-1]
	if got, err := DecodePNGFrames(bytes.NewReader(short), 2); err == nil || got != nil {
		t.Fatal("returned a partial clip with a truncated second picture")
	}
	if got := testcheck.Must(DecodePNGFrames(bytes.NewReader(short), 1))(t); len(got) != 1 {
		t.Fatal("the requested first frame was complete")
	}
}

func TestVideoDecodeRejectsInvalidInput(t *testing.T) {
	if _, err := DecodeGIF(bytes.NewReader(nil), tensor.SingletonExtent); err == nil {
		t.Fatal("empty GIF was accepted")
	}
	if _, err := DecodeGIF(bytes.NewReader([]byte("GIF89a")), tensor.FirstOffset); err == nil {
		t.Fatal("zero frame limit was accepted")
	}
	if _, err := ResolveFFmpeg(filepath.Join(t.TempDir(), "missing.exe")); err == nil {
		t.Fatal("missing FFmpeg executable was accepted")
	}
}
