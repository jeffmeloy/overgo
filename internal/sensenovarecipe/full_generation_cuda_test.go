//go:build modeltest

package sensenovarecipe

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// senseNovaFullGenerationQuality is the reviewed signature of the full 1536x2720, 50-step request's picture
// (TestFrozenSenseNovaGeneration's case 2): its luminance, colour shares and 8x8 luminance grid, read from the picture
// reviewed at its original resolution, and how far a picture may stand from each.
var senseNovaFullGenerationQuality = filepath.FromSlash("../../fixtures/sensenova/full_generation_quality.json")

type fullImageQuality struct {
	Mean              float64   `json:"mean"`
	StandardDeviation float64   `json:"standard_deviation"`
	EdgeMean          float64   `json:"edge_mean"`
	BlueFraction      float64   `json:"blue_fraction"`
	OrangeFraction    float64   `json:"orange_fraction"`
	WhiteFraction     float64   `json:"white_fraction"`
	DarkFraction      float64   `json:"dark_fraction"`
	Grid              []float64 `json:"grid"`
	ScalarTolerance   float64   `json:"scalar_tolerance"`
	GridMAEMax        float64   `json:"grid_mae_max"`
	GridWorstMax      float64   `json:"grid_worst_max"`
}

// holdFullGenerationQuality holds the picture data, drawn for request, to the reviewed signature of the full request's
// picture (senseNovaFullGenerationQuality). Where the picture hashes as its exact pin this adds nothing; it guards a run
// that records a new pin, whose latent parity alone does not say the decoded picture is still the reviewed one.
func holdFullGenerationQuality(t testing.TB, request GenerationRequest, data []byte) {
	t.Helper()
	var oracle struct {
		Source struct {
			PromptSHA string `json:"prompt_sha256"`
		} `json:"source"`
		Request GenerationRequest `json:"request"`
		Overgo  struct {
			Signature fullImageQuality `json:"signature"`
		} `json:"overgo_quality"`
	}
	testcheck.NoError(t, jsonfile.Decode(senseNovaFullGenerationQuality, &oracle))
	want := oracle.Overgo.Signature
	reviewed := oracle.Request
	reviewed.Prompt = request.Prompt
	if prompt := fmt.Sprintf("%x", sha256.Sum256([]byte(request.Prompt))); prompt != oracle.Source.PromptSHA || reviewed != request {
		t.Fatalf("%s reviews the request %+v with prompt %s; the case draws %+v with prompt %s", senseNovaFullGenerationQuality, oracle.Request, oracle.Source.PromptSHA, request, prompt)
	}
	if len(want.Grid) != 64 || want.ScalarTolerance <= 0 || want.GridMAEMax <= 0 || want.GridWorstMax <= 0 {
		t.Fatal("SenseNova reviewed signature is incomplete")
	}
	decoded, _, err := image.Decode(bytes.NewReader(data))
	testcheck.NoError(t, err)
	bounds := decoded.Bounds()
	pixels := bounds.Dx() * bounds.Dy()
	values := make([]float64, pixels)
	got := fullImageQuality{Grid: make([]float64, 64)}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			r16, g16, b16, _ := decoded.At(x, y).RGBA()
			r, g, blue := float64(r16>>8), float64(g16>>8), float64(b16>>8)
			luminance := (0.2126*r + 0.7152*g + 0.0722*blue) / 255
			index := (y-bounds.Min.Y)*bounds.Dx() + x - bounds.Min.X
			values[index] = luminance
			got.Mean += luminance
			cell := min(7, (y-bounds.Min.Y)*8/bounds.Dy())*8 + min(7, (x-bounds.Min.X)*8/bounds.Dx())
			got.Grid[cell] += luminance
			if blue > 100 && blue > r*1.2 && blue > g*1.05 {
				got.BlueFraction++
			}
			if r > 180 && g > 50 && g < 190 && blue < 100 {
				got.OrangeFraction++
			}
			if r > 230 && g > 230 && blue > 230 {
				got.WhiteFraction++
			}
			if r < 70 && g < 70 && blue < 70 {
				got.DarkFraction++
			}
		}
	}
	count := float64(pixels)
	got.Mean /= count
	for _, value := range values {
		delta := value - got.Mean
		got.StandardDeviation += delta * delta
	}
	got.StandardDeviation = math.Sqrt(got.StandardDeviation / count)
	var edges float64
	for y := range bounds.Dy() {
		for x := range bounds.Dx() {
			index := y*bounds.Dx() + x
			if x > 0 {
				got.EdgeMean += math.Abs(values[index] - values[index-1])
				edges++
			}
			if y > 0 {
				got.EdgeMean += math.Abs(values[index] - values[index-bounds.Dx()])
				edges++
			}
		}
	}
	got.EdgeMean /= edges
	cellPixels := count / 64
	for index := range got.Grid {
		got.Grid[index] /= cellPixels
	}
	got.BlueFraction /= count
	got.OrangeFraction /= count
	got.WhiteFraction /= count
	got.DarkFraction /= count
	scalars := []struct {
		name      string
		got, want float64
	}{
		{"mean", got.Mean, want.Mean}, {"standard deviation", got.StandardDeviation, want.StandardDeviation},
		{"edge mean", got.EdgeMean, want.EdgeMean}, {"blue fraction", got.BlueFraction, want.BlueFraction},
		{"orange fraction", got.OrangeFraction, want.OrangeFraction}, {"white fraction", got.WhiteFraction, want.WhiteFraction},
		{"dark fraction", got.DarkFraction, want.DarkFraction},
	}
	for _, scalar := range scalars {
		if math.Abs(scalar.got-scalar.want) > want.ScalarTolerance {
			t.Fatalf("SenseNova quality %s=%g want %g +/- %g", scalar.name, scalar.got, scalar.want, want.ScalarTolerance)
		}
	}
	mae, worst := 0.0, 0.0
	for index := range want.Grid {
		delta := math.Abs(got.Grid[index] - want.Grid[index])
		mae += delta
		worst = max(worst, delta)
	}
	mae /= float64(len(want.Grid))
	if mae > want.GridMAEMax || worst > want.GridWorstMax {
		t.Fatalf("SenseNova spatial quality MAE=%g worst=%g, limits=%g/%g", mae, worst, want.GridMAEMax, want.GridWorstMax)
	}
	t.Logf("SenseNova reviewed quality: mean=%.4f std=%.4f edge=%.4f blue=%.4f orange=%.4f white=%.4f dark=%.4f grid_mae=%.4f grid_worst=%.4f",
		got.Mean, got.StandardDeviation, got.EdgeMean, got.BlueFraction, got.OrangeFraction, got.WhiteFraction, got.DarkFraction, mae, worst)
}
