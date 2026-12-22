package latentimage

import (
	"image"
	"image/color"
	"math"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestKleinReferencePixels(t *testing.T) {
	// Both PNG layouts can have a stride wider than their visible crop.
	// Keep the output allocation independent of pixel count.
	parent := image.NewRGBA(image.Rect(0, 0, 44, 40))
	crop := parent.SubImage(image.Rect(3, 5, 36, 22)).(*image.RGBA)
	for y := 5; y < 22; y++ {
		for x := 3; x < 36; x++ {
			crop.SetRGBA(x, y, color.RGBA{R: byte(x), G: byte(y), A: 255})
		}
	}
	for _, src := range []image.Image{crop, image.NewNRGBA(parent.Bounds()).SubImage(crop.Bounds())} {
		if allocs := testing.AllocsPerRun(3, func() {
			_, _ = fluxPicturePixels(src, image.Pt(32, 16))
		}); allocs > 1 {
			t.Fatalf("%T reference allocated %.0f times for one RGB buffer", src, allocs)
		}
	}
	crop.SetRGBA(3, 5, color.RGBA{R: 36, G: 64, A: 128})
	// Compare against the generic image path including unpremultiplication.
	size := image.Pt(16, 32)
	got := testcheck.Must(fluxPicturePixels(crop, size))(t)
	want := testcheck.Must(fluxPicturePixels(struct{ image.Image }{crop}, size))(t)
	if !slices.Equal(got, want) {
		t.Fatal("resized reference lost crop coordinates or straight RGB")
	}
	picture := image.NewNRGBA(image.Rect(5, 7, 37, 23))
	picture.SetNRGBA(5, 7, color.NRGBA{R: 255, G: 128, B: 0, A: 0})
	picture.SetNRGBA(5, 8, color.NRGBA{R: 0, G: 255, B: 64, A: 128})
	pixels := testcheck.Must(fluxPicturePixels(picture, picture.Bounds().Size()))(t)
	if len(pixels) != 32*16*3 || !slices.Equal(pixels[:3], []float32{1, 0.003921628, -1}) ||
		!slices.Equal(pixels[96:99], []float32{-1, 1, -0.4980392}) {
		t.Fatalf("unexpected signed RGB rows %v and %v", pixels[:3], pixels[96:99])
	}
	if _, err := fluxPicturePixels(nil, image.Pt(16, 16)); err == nil {
		t.Fatal("missing reference accepted")
	}
	for _, size := range []image.Point{image.Pt(8, 16), image.Pt(32, 17)} {
		if _, err := fluxPicturePixels(picture, size); err == nil {
			t.Errorf("invalid size %v accepted", size)
		}
	}
}

// TestKleinReferenceMean checks AutoEncoderKLModel::encode and vae_to_diffusion_latents
// at 532d2c15c4 with a quant_conv that swaps the two halves of each pixel.
func TestKleinReferenceMean(t *testing.T) {
	const h, w = 4, 6
	e := &VAEEncoder{
		ZDim: 32, InChannels: 64, SpatialScale: 1, patch: 2,
		latentMean: make([]float32, 128), latentVariance: make([]float32, 128), batchEpsilon: 1e-4,
	}
	for i := range e.latentVariance {
		e.latentVariance[i] = 1 - e.batchEpsilon
	}
	// First patch of the first channel in the installed FLUX.2 VAE.
	copy(e.latentMean, []float32{-0.06761777, -0.071522355, -0.07534134, -0.07449394})
	copy(e.latentVariance, []float32{3.250212, 3.1634073, 3.192434, 3.1813715})
	weight := make([]float32, 64*64)
	for i := range 64 {
		weight[64*i+(i+32)%64] = 1
	}
	quant := media.NewSpatialCodecOperation[[]float32](media.CodecPointwise, "quant_conv", 64, 64, 32, 1e-6)
	quant.Bindings = testcheck.Must(media.BindCodecWeights(media.CodecPointwise, false, [][]float32{weight, make([]float32, 64)}))(t)
	e.Operations = append(e.Operations, quant)
	p := testcheck.Must(compileVAEEncoderProgram(e, h, w))(t)
	input := make([]float32, h*w*64)
	for pixel := range h * w {
		for c := range 32 {
			input[64*pixel+c] = -1
			input[64*pixel+32+c] = float32(32*pixel + c)
		}
	}
	feeds := map[*tensor.Tensor]reference.Value{p.Pixels: {Shape: p.Pixels.Shape, Data: input}}
	for _, f := range p.feeds {
		feeds[f.node] = reference.Value{Shape: f.node.Shape, Data: f.data}
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{p.Output}, feeds))(t)
	mean := out[p.Output].Data
	rows := testcheck.Must(kleinReferenceLatent(e, mean, h, w))(t)
	if len(rows) != 6*128 {
		t.Fatalf("packed length %d", len(rows))
	}
	center := [...]float32{-0.0676, -0.0715, -0.0753, -0.0745}
	std := [...]float32{1.8029, 1.7786, 1.7868, 1.7837}
	for token, start := range []int{0, 2, 4, 12, 14, 16} {
		for c := range 32 {
			for corner, delta := range []int{0, 1, 6, 7} {
				want := float32((start+delta)*32 + c)
				if c == 0 {
					want = (want - center[corner]) / std[corner]
				}
				if got := rows[128*token+4*c+corner]; got != want {
					t.Fatalf("token %d channel %d corner %d = %g, want %g", token, c, corner, got, want)
				}
			}
		}
	}
	mean[0] = float32(math.NaN())
	if _, err := kleinReferenceLatent(e, mean, h, w); err == nil {
		t.Fatal("accepted nonfinite encoder output")
	}
}
