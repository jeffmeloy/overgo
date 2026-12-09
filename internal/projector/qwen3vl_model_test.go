//go:build modeltest

package projector

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"overgo/internal/testcheck"
	"testing"

	"overgo/internal/jsonfile"
)

func TestQwen3VLRealFixture(t *testing.T) {
	projectorPath, imagePath := realProjectorFile(t, qwen35Projector), realProjectorFile(t, "qwen35_mm_image.png")
	goldenPath := realProjectorFile(t, "qwen35_mm_golden.json")
	type probeRecord struct {
		Shape      []int     `json:"shape"`
		ProbeIndex []int     `json:"probe_index"`
		ProbeValue []float32 `json:"probe_value"`
		L2         float64   `json:"l2"`
	}
	var golden struct {
		ImageGridTHW   []int       `json:"image_grid_thw"`
		NumImageTokens int         `json:"num_image_tokens"`
		PixelValues    probeRecord `json:"pixel_values"`
		Intermediates  struct {
			Merger probeRecord `json:"merger"`
		} `json:"vit_intermediates"`
	}
	testcheck.NoError(t, jsonfile.Decode(goldenPath, &golden))
	file := testcheck.Must(os.Open(imagePath))(t)
	input, err := png.Decode(file)
	_ = file.Close()
	testcheck.NoError(t, err)
	runner := testcheck.Must(openQwen3VLFixture(projectorPath))(t)
	defer runner.Close()
	processed := testcheck.Must(PreprocessQwen3VLFrames([]image.Image{input}, runner.Spec(), fixtureMediaPreprocessProfile(t).Image))(t)
	if len(golden.ImageGridTHW) != 3 || processed.GridT != golden.ImageGridTHW[0] ||
		processed.GridH != golden.ImageGridTHW[1] || processed.GridW != golden.ImageGridTHW[2] {
		t.Fatalf("grid = %d,%d,%d, want %v", processed.GridT, processed.GridH, processed.GridW, golden.ImageGridTHW)
	}
	if len(golden.PixelValues.Shape) != 2 || len(processed.PixelValues) != golden.PixelValues.Shape[0]*golden.PixelValues.Shape[1] {
		t.Fatalf("pixel values = %d, want shape %v", len(processed.PixelValues), golden.PixelValues.Shape)
	}
	compareProbes(t, "pixel values", processed.PixelValues, golden.PixelValues, 0.15)
	output := testcheck.Must(runner.EncodeImage(t.Context(), input, fixtureMediaPreprocessProfile(t).Image))(t)
	if !output.Embeddings.Shape.Equal(mustShape(uint64(runner.Spec().OutputHidden), uint64(golden.NumImageTokens))) {
		t.Fatalf("merger shape = %v, want [%d %d]", output.Embeddings.Shape, runner.Spec().OutputHidden, golden.NumImageTokens)
	}
	compareProbes(t, "merger", output.Embeddings.Data, golden.Intermediates.Merger, 0.35)
	var sumSquares float64
	for _, value := range output.Embeddings.Data {
		sumSquares += float64(value) * float64(value)
	}
	gotL2 := math.Sqrt(sumSquares)
	if relative := math.Abs(gotL2-golden.Intermediates.Merger.L2) / golden.Intermediates.Merger.L2; relative > 0.03 {
		t.Fatalf("merger L2 = %g, want %g (relative %g)", gotL2, golden.Intermediates.Merger.L2, relative)
	}
}

func TestQwen3VLRealVideoFixture(t *testing.T) {
	projectorPath, goldenPath := realProjectorFile(t, qwen35Projector), realProjectorFile(t, "qwen35_video_golden.json")
	type probeRecord struct {
		Shape      []int     `json:"shape"`
		ProbeIndex []int     `json:"probe_index"`
		ProbeValue []float32 `json:"probe_value"`
		L2         float64   `json:"l2"`
	}
	var golden struct {
		VideoGridTHW   []int       `json:"video_grid_thw"`
		NumVideoTokens int         `json:"num_video_tokens"`
		PromptText     string      `json:"prompt_text"`
		Question       string      `json:"question"`
		PixelValues    probeRecord `json:"pixel_values_videos"`
		Intermediates  struct {
			Merger probeRecord `json:"merger"`
		} `json:"vit_intermediates"`
	}
	testcheck.NoError(t, jsonfile.Decode(goldenPath, &golden))
	frames := make([]image.Image, 16)
	for temporal := range frames {
		frame := image.NewRGBA(image.Rect(0, 0, 224, 224))
		for y := range 224 {
			for x := range 224 {
				frame.SetRGBA(x, y, color.RGBA{
					R: uint8((x*4 + temporal*8) % fixtureChannelModulus),
					G: uint8((y*5 + temporal*4) % fixtureChannelModulus),
					B: uint8(((x+y)*3 + temporal*16) % fixtureChannelModulus), A: fixtureOpaqueAlpha,
				})
			}
		}
		frames[temporal] = frame
	}
	runner := testcheck.Must(openQwen3VLFixture(projectorPath))(t)
	defer runner.Close()
	processed := testcheck.Must(PreprocessQwen3VLFrames(frames, runner.Spec(), fixtureMediaPreprocessProfile(t).Video))(t)
	if len(golden.VideoGridTHW) != 3 || processed.GridT != golden.VideoGridTHW[0] ||
		processed.GridH != golden.VideoGridTHW[1] || processed.GridW != golden.VideoGridTHW[2] {
		t.Fatalf("grid = %d,%d,%d, want %v", processed.GridT, processed.GridH, processed.GridW, golden.VideoGridTHW)
	}
	if prompt := Qwen35VideoPromptText("", golden.Question, processed.GridT,
		(processed.GridH/runner.Spec().MergeSize)*(processed.GridW/runner.Spec().MergeSize), 24, true); prompt != golden.PromptText {
		t.Fatal("video prompt differs from golden")
	}
	compareProbes(t, "video pixel values", processed.PixelValues, golden.PixelValues, 0.15)
	output := testcheck.Must(runner.EncodeFrames(t.Context(), frames, fixtureMediaPreprocessProfile(t).Video))(t)
	if !output.Embeddings.Shape.Equal(mustShape(uint64(runner.Spec().OutputHidden), uint64(golden.NumVideoTokens))) {
		t.Fatalf("merger shape = %v", output.Embeddings.Shape)
	}
	compareProbes(t, "video merger", output.Embeddings.Data, golden.Intermediates.Merger, 0.35)
	var sumSquares float64
	for _, value := range output.Embeddings.Data {
		sumSquares += float64(value) * float64(value)
	}
	if relative := math.Abs(math.Sqrt(sumSquares)-golden.Intermediates.Merger.L2) / golden.Intermediates.Merger.L2; relative > 0.03 {
		t.Fatalf("video merger L2 relative = %g", relative)
	}
}
