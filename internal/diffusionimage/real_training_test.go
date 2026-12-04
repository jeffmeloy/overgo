//go:build modeltest

package diffusionimage

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/optimizer"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

func TestRealCheckpointStructuredImageTraining(t *testing.T) {
	directory := artifactDir(t)
	paths, err := filepath.Glob(filepath.Join(directory, "epoch_*.png"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("UNAVAILABLE: structured image grids in %s", directory)
	}
	sources := make([]trainingdata.RawRecord, len(paths))
	for index, path := range paths {
		data := testcheck.Must(os.ReadFile(path))(t)
		sources[index] = trainingdata.RawRecord{ID: filepath.Base(path), Group: filepath.Base(path), Data: data}
	}
	records := testcheck.Must(selectStructuredImageCrops(sources, 32, 8))(t)
	train := materializeImageBatch(t, records[:6], "train", 1)
	heldout := materializeImageBatch(t, records[6:], "heldout", 1)

	model := testcheck.Must(Load(directory))(t)
	parameters := 0
	for _, values := range model.raw {
		parameters += len(values)
	}
	baseLR := trainingprogram.BuiltinOptimizerPolicy().BaseLearningRate(parameters)
	trainer := testcheck.Must(NewTrainer(model, optimizer.Config{BaseLearningRate: baseLR, Momentum: 0.9, Schedule: optimizer.ScheduleConstant}))(t)
	defer func() {
		testcheck.NoError(t, trainer.Close())
	}()

	const sigmaMin = 0.001
	trainLosses, trainErr := trainer.OTLoss(train, sigmaMin, 11)
	trainBefore := oneLoss(t, trainLosses, trainErr)
	heldoutLosses, heldoutErr := trainer.OTLoss(heldout, sigmaMin, 29)
	heldoutBefore := oneLoss(t, heldoutLosses, heldoutErr)
	projection := append([]float32(nil), model.raw["final_proj.weight"]...)
	stepLosses, stepErr := trainer.TrainOTBatch(train, sigmaMin, 11)
	stepLoss := oneLoss(t, stepLosses, stepErr)
	trainLosses, trainErr = trainer.OTLoss(train, sigmaMin, 11)
	trainAfter := oneLoss(t, trainLosses, trainErr)
	heldoutLosses, heldoutErr = trainer.OTLoss(heldout, sigmaMin, 29)
	heldoutAfter := oneLoss(t, heldoutLosses, heldoutErr)
	if math.Abs(stepLoss-trainBefore) > 1e-6 || !(trainAfter < trainBefore) {
		t.Fatalf("real train loss %.6f/%.6f -> %.6f", trainBefore, stepLoss, trainAfter)
	}
	if !finiteLoss(heldoutBefore) || !finiteLoss(heldoutAfter) || heldoutAfter > heldoutBefore*1.05 {
		t.Fatalf("held-out loss %.6f -> %.6f", heldoutBefore, heldoutAfter)
	}
	changed := 0
	for index, value := range model.raw["final_proj.weight"] {
		if value != projection[index] {
			changed++
		}
	}
	if changed == 0 {
		t.Fatal("real final projection did not update")
	}
	t.Logf("real SimpleDiffusion structured stream: records=6+2 params=%d lr=%.8g train=%.6f->%.6f heldout=%.6f->%.6f final_projection_changed=%d",
		parameters, baseLR, trainBefore, trainAfter, heldoutBefore, heldoutAfter, changed)
}

func materializeImageBatch(t *testing.T, records []trainingdata.RawRecord, split string, examples int) trainingdata.Batch {
	t.Helper()
	datasetID := testutil.ArtifactID(t, artifact.KindDataset, "simplediffusion-images")
	splitID := testutil.ArtifactID(t, artifact.KindDatasetShard, "simplediffusion-"+split)
	processorID := testutil.ArtifactID(t, artifact.KindProfile, "normalized-rgb")
	authority := trainingdata.Authority{
		Dataset: datasetID, Split: splitID, Processors: []artifact.ID{processorID}, Shuffle: false,
		Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityImage}, Outputs: []recipecontract.Modality{recipecontract.ModalityImage}},
	}
	dataset := testcheck.Must(trainingdata.MaterializeRecords(authority, processorID, records, trainingdata.ProcessorBinding{
		Artifact: processorID, Modalities: []recipecontract.Modality{recipecontract.ModalityImage},
		Process: trainingdata.ImageProcessor(trainingdata.RoleTarget),
	}))(t)
	t.Cleanup(func() {
		testcheck.NoError(t, dataset.Close())
	})
	stream := testcheck.Must(trainingdata.NewStream(dataset, nil))(t)
	batcher := testcheck.Must(trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: examples, MicrobatchExamples: examples, DecodeWorkers: 1}))(t)
	batch := testcheck.Must(batcher.Next(context.Background()))(t)
	return batch
}

func oneLoss(t *testing.T, losses []float64, err error) float64 {
	t.Helper()
	testcheck.NoError(t, err)
	if len(losses) != 1 || !finiteLoss(losses[0]) {
		t.Fatalf("losses = %v", losses)
	}
	return losses[0]
}

func finiteLoss(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }

type structuredCrop struct {
	record trainingdata.RawRecord
	mad    float64
	ratio  float64
}

func selectStructuredImageCrops(sources []trainingdata.RawRecord, size, samples int) ([]trainingdata.RawRecord, error) {
	if len(sources) == 0 || size < 2 || samples <= 0 {
		return nil, errors.New("training data: invalid structured image selection")
	}
	var candidates []structuredCrop
	for _, source := range sources {
		decoded, _, err := image.Decode(bytes.NewReader(source.Data))
		if err != nil {
			return nil, fmt.Errorf("training data: decode image %q: %w", source.ID, err)
		}
		bounds := decoded.Bounds()
		if bounds.Dx() < size || bounds.Dy() < size {
			return nil, fmt.Errorf("training data: image %q is smaller than crop %d", source.ID, size)
		}
		for tileY := 0; (tileY+1)*size <= bounds.Dy(); tileY++ {
			for tileX := 0; (tileX+1)*size <= bounds.Dx(); tileX++ {
				crop := image.NewNRGBA(image.Rect(0, 0, size, size))
				draw.Draw(crop, crop.Bounds(), decoded, image.Pt(bounds.Min.X+tileX*size, bounds.Min.Y+tileY*size), draw.Src)
				values := normalizedCHW(crop)
				var encoded bytes.Buffer
				if err := png.Encode(&encoded, crop); err != nil {
					return nil, err
				}
				id := fmt.Sprintf("%s/crop/%d/%d", source.ID, tileY, tileX)
				candidates = append(candidates, structuredCrop{
					record: trainingdata.RawRecord{ID: id, Group: source.Group, Data: encoded.Bytes()},
					mad:    medianAbsoluteDeviation(values), ratio: medianNeighbourRatio(values, 3, size),
				})
			}
		}
	}
	structured := candidates[:0]
	for _, candidate := range candidates {
		if candidate.ratio < 1 {
			structured = append(structured, candidate)
		}
	}
	if len(structured) < samples {
		return nil, fmt.Errorf("training data: only %d structured crops, want %d", len(structured), samples)
	}
	slices.SortStableFunc(structured, func(left, right structuredCrop) int { return cmp.Compare(right.mad, left.mad) })
	population := structured[:len(structured)/2]
	if len(population) < samples {
		population = structured
	}
	selected := make([]trainingdata.RawRecord, samples)
	for index := range selected {
		selected[index] = population[index*len(population)/samples].record
	}
	return selected, nil
}

func normalizedCHW(source image.Image) []float32 {
	bounds := source.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	values := make([]float32, 3*width*height)
	plane := width * height
	for y := range height {
		for x := range width {
			r, g, b, _ := source.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			index := y*width + x
			values[index] = float32(r)/32767.5 - 1
			values[plane+index] = float32(g)/32767.5 - 1
			values[2*plane+index] = float32(b)/32767.5 - 1
		}
	}
	return values
}

func medianAbsoluteDeviation(values []float32) float64 {
	center := medianFloat32(values)
	deviations := make([]float32, len(values))
	for index, value := range values {
		deviations[index] = float32(math.Abs(float64(value - center)))
	}
	return float64(medianFloat32(deviations))
}

func medianNeighbourRatio(values []float32, channels, size int) float64 {
	near := make([]float32, 0, channels*size*(size-1))
	far := make([]float32, 0, channels*size*(size-size/2))
	for channel := range channels {
		for y := range size {
			row := channel*size*size + y*size
			for x := 0; x+1 < size; x++ {
				near = append(near, float32(math.Abs(float64(values[row+x]-values[row+x+1]))))
			}
			for x := 0; x+size/2 < size; x++ {
				far = append(far, float32(math.Abs(float64(values[row+x]-values[row+x+size/2]))))
			}
		}
	}
	denominator := medianFloat32(far)
	if denominator == 0 {
		return 1
	}
	return float64(medianFloat32(near) / denominator)
}

func medianFloat32(values []float32) float32 {
	sorted := slices.Clone(values)
	slices.Sort(sorted)
	middle := len(sorted) / 2
	if len(sorted)%2 == 0 {
		return (sorted[middle-1] + sorted[middle]) / 2
	}
	return sorted[middle]
}
