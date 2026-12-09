//go:build modeltest

package projector

import (
	"encoding/binary"
	"encoding/json"
	"image/png"
	"math"
	"os"
	"overgo/internal/testcheck"
	"testing"
)

func TestGemma4RealFixture(t *testing.T) {
	projectorPath, imagePath := realProjectorFile(t, gemma4Projector), realProjectorFile(t, "gemma4_mm_image.png")
	goldenPath := realProjectorFile(t, "gemma4_mm_golden.json")
	type probeRecord struct {
		Shape      []int     `json:"shape"`
		ProbeIndex []int     `json:"probe_index"`
		ProbeValue []float32 `json:"probe_value"`
		L2         float64   `json:"l2"`
	}
	var golden struct {
		ImageHW                   []int `json:"image_hw"`
		NumImagePlaceholderTokens int   `json:"num_image_placeholder_tokens"`
		Preprocess                struct {
			PixelValues probeRecord `json:"pixel_values"`
			Positions   [][]int     `json:"image_position_ids"`
		} `json:"preprocess"`
		ProjectorIntermediates struct {
			PatchLN1            probeRecord `json:"patch_ln1"`
			PatchDense          probeRecord `json:"patch_dense"`
			PatchLN2            probeRecord `json:"patch_ln2"`
			PosNorm             probeRecord `json:"pos_norm"`
			PreProjectionNorm   probeRecord `json:"pre_projection_norm"`
			EmbeddingProjection probeRecord `json:"embedding_projection"`
		} `json:"projector_intermediates"`
	}
	data := testcheck.Must(os.ReadFile(goldenPath))(t)
	testcheck.NoError(t, json.Unmarshal(data, &golden))
	file := testcheck.Must(os.Open(imagePath))(t)
	input, err := png.Decode(file)
	_ = file.Close()
	testcheck.NoError(t, err)
	runner := testcheck.Must(openGemma4Fixture(projectorPath))(t)
	defer runner.Close()
	processed := testcheck.Must(preprocessGemma4Image(input, runner.Spec))(t)
	if len(golden.ImageHW) != 2 || processed.GridH != golden.ImageHW[0]/runner.Spec.ModelPatch ||
		processed.GridW != golden.ImageHW[1]/runner.Spec.ModelPatch {
		t.Fatalf("grid = %dx%d for image %v", processed.GridH, processed.GridW, golden.ImageHW)
	}
	if len(processed.PixelValues) != golden.Preprocess.PixelValues.Shape[1]*golden.Preprocess.PixelValues.Shape[2] {
		t.Fatalf("pixel values = %d, want shape %v", len(processed.PixelValues), golden.Preprocess.PixelValues.Shape)
	}
	compareProbes(t, "Gemma 4 pixel values", processed.PixelValues, golden.Preprocess.PixelValues, 1e-6)
	if len(golden.Preprocess.Positions) != len(processed.Positions)/2 {
		t.Fatalf("positions = %d, want %d", len(processed.Positions)/2, len(golden.Preprocess.Positions))
	}
	for row, position := range golden.Preprocess.Positions {
		if len(position) != 2 || processed.Positions[row*2] != position[0] || processed.Positions[row*2+1] != position[1] {
			t.Fatalf("position %d = %v, want %v", row, processed.Positions[row*2:row*2+2], position)
		}
	}
	stages := map[string]probeRecord{
		"patch_ln1":            golden.ProjectorIntermediates.PatchLN1,
		"patch_dense":          golden.ProjectorIntermediates.PatchDense,
		"patch_ln2":            golden.ProjectorIntermediates.PatchLN2,
		"pos_norm":             golden.ProjectorIntermediates.PosNorm,
		"pre_projection_norm":  golden.ProjectorIntermediates.PreProjectionNorm,
		"embedding_projection": golden.ProjectorIntermediates.EmbeddingProjection,
	}
	output := testcheck.Must(runner.encodeWithTrace(t.Context(), processed, func(name string, values []float32) {
		if name == "patch_ln1" {
			values = gemma4InterleavePatchRows(values, runner.Spec.PatchWidth)
		}
		compareGemma4StageProbes(t, "Gemma 4 "+name, values, stages[name])
	}))(t)
	if !output.Embeddings.Shape.Equal(mustShape(uint64(runner.Spec.Hidden), uint64(golden.NumImagePlaceholderTokens))) {
		t.Fatalf("embedding shape = %v", output.Embeddings.Shape)
	}
	compareProbes(t, "Gemma 4 embeddings", output.Embeddings.Data, golden.ProjectorIntermediates.EmbeddingProjection, 0.08)
	var sumSquares float64
	for _, value := range output.Embeddings.Data {
		sumSquares += float64(value) * float64(value)
	}
	l2 := math.Sqrt(sumSquares)
	if relative := math.Abs(l2-golden.ProjectorIntermediates.EmbeddingProjection.L2) / golden.ProjectorIntermediates.EmbeddingProjection.L2; relative > 0.02 {
		t.Fatalf("embedding L2 = %g, want %g (relative %g)", l2, golden.ProjectorIntermediates.EmbeddingProjection.L2, relative)
	}
}

func TestGemma4RealAudioFixture(t *testing.T) {
	projectorPath, wavePath := realProjectorFile(t, gemma4Projector), realProjectorFile(t, "gemma4_audio_wave.f32")
	goldenPath := realProjectorFile(t, "gemma4_audio_golden.json")
	type probeRecord struct {
		Shape      []int     `json:"shape"`
		ProbeIndex []int     `json:"probe_index"`
		ProbeValue []float32 `json:"probe_value"`
		L2         float64   `json:"l2"`
	}
	var golden struct {
		SamplesPerToken    int                    `json:"samples_per_token"`
		NumAudioTokens     int                    `json:"num_audio_placeholder_tokens"`
		InputFeatures      probeRecord            `json:"input_features"`
		AudioIntermediates map[string]probeRecord `json:"audio_intermediates"`
	}
	data := testcheck.Must(os.ReadFile(goldenPath))(t)
	testcheck.NoError(t, json.Unmarshal(data, &golden))
	raw := testcheck.Must(os.ReadFile(wavePath))(t)
	if len(raw)%4 != 0 {
		t.Fatalf("wave byte count = %d", len(raw))
	}
	samples := make([]float32, len(raw)/4)
	for index := range samples {
		samples[index] = math.Float32frombits(binary.LittleEndian.Uint32(raw[index*4:]))
	}
	runner := testcheck.Must(openGemma4Fixture(projectorPath))(t)
	defer runner.Close()
	spec := testcheck.Must(runner.AudioSpec())(t)
	frames, rows, err := preprocessGemma4Audio(samples, spec)
	testcheck.NoError(t, err)
	if spec.SamplesPerToken != golden.SamplesPerToken || rows != golden.NumAudioTokens {
		t.Fatalf("audio spec=%+v rows=%d, want width=%d rows=%d", spec, rows, golden.SamplesPerToken, golden.NumAudioTokens)
	}
	compareProbes(t, "Gemma 4 audio frames", frames, golden.InputFeatures, 1e-6)
	output := testcheck.Must(runner.EncodeAudio(t.Context(), samples))(t)
	if !output.Embeddings.Shape.Equal(mustShape(uint64(spec.Hidden), uint64(rows))) {
		t.Fatalf("audio embedding shape = %v", output.Embeddings.Shape)
	}
	soft := golden.AudioIntermediates["audio_soft_tokens"]
	compareProbes(t, "Gemma 4 audio embeddings", output.Embeddings.Data, soft, 0.03)
	var sumSquares float64
	for _, value := range output.Embeddings.Data {
		sumSquares += float64(value) * float64(value)
	}
	if relative := math.Abs(math.Sqrt(sumSquares)-soft.L2) / soft.L2; relative > 0.02 {
		t.Fatalf("audio embedding L2 relative = %g", relative)
	}
}

func TestGemma4RealResizeFixture(t *testing.T) {
	projectorPath, imagePath := realProjectorFile(t, gemma4Projector), realProjectorFile(t, "gemma4_mm_resize_image.png")
	goldenPath := realProjectorFile(t, "gemma4_mm_resize_golden.json")
	type probeRecord struct {
		ProbeIndex []int     `json:"probe_index"`
		ProbeValue []float32 `json:"probe_value"`
	}
	var golden struct {
		ResizeOutHW []int       `json:"resize_out_hw"`
		NumSoft     int         `json:"num_soft_tokens"`
		PixelValues probeRecord `json:"pixel_values"`
		Positions   [][]int     `json:"image_position_ids"`
	}
	data := testcheck.Must(os.ReadFile(goldenPath))(t)
	testcheck.NoError(t, json.Unmarshal(data, &golden))
	file := testcheck.Must(os.Open(imagePath))(t)
	input, err := png.Decode(file)
	_ = file.Close()
	testcheck.NoError(t, err)
	runner := testcheck.Must(openGemma4Fixture(projectorPath))(t)
	defer runner.Close()
	processed := testcheck.Must(preprocessGemma4Image(input, runner.Spec))(t)
	if len(golden.ResizeOutHW) != 2 || processed.GridH*runner.Spec.ModelPatch != golden.ResizeOutHW[0] ||
		processed.GridW*runner.Spec.ModelPatch != golden.ResizeOutHW[1] || processed.GridH*processed.GridW != golden.NumSoft {
		t.Fatalf("resize = %dx%d grid %dx%d, want %v and %d tokens",
			processed.GridW*runner.Spec.ModelPatch, processed.GridH*runner.Spec.ModelPatch,
			processed.GridW, processed.GridH, golden.ResizeOutHW, golden.NumSoft)
	}
	for probe, offset := range golden.PixelValues.ProbeIndex {
		if offset >= len(processed.PixelValues) {
			continue
		}
		if delta := float32(math.Abs(float64(processed.PixelValues[offset] - golden.PixelValues.ProbeValue[probe]))); delta > 2.0/255 {
			t.Fatalf("resized pixel[%d] = %g, want %g", offset, processed.PixelValues[offset], golden.PixelValues.ProbeValue[probe])
		}
	}
	for row := 0; row < golden.NumSoft; row++ {
		position := golden.Positions[row]
		if len(position) != 2 || processed.Positions[row*2] != position[0] || processed.Positions[row*2+1] != position[1] {
			t.Fatalf("resized position %d = %v, want %v", row, processed.Positions[row*2:row*2+2], position)
		}
	}
}
