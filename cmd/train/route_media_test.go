//go:build cudatest

package main

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

type routeDataRoot struct {
	base, store, models, checkpoints, datasets string
}

func newRouteDataRoot(t *testing.T) routeDataRoot {
	t.Helper()
	base := t.TempDir()
	r := routeDataRoot{
		base:        base,
		store:       filepath.Join(base, "overgodb-store"),
		models:      filepath.Join(base, "models"),
		checkpoints: filepath.Join(base, "checkpoints"),
		datasets:    filepath.Join(base, "datasets"),
	}
	for _, dir := range []string{r.models, r.checkpoints, r.datasets} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	testcheck.NoError(t, testcheck.Must(overgodb.Create(r.store))(t).Close())
	return r
}

// TestTrainRoutesReachTheMediaTrainers publishes diffusion training through the command route.
func TestTrainRoutesReachTheMediaTrainers(t *testing.T) {
	// Serial: requireRoutePublishesIn sets the data root for the device run.
	t.Run("diffusionimage", func(t *testing.T) {
		roots := newRouteDataRoot(t)
		model := writeTinyDiffusionImage(t, filepath.Join(roots.models, "model"))
		picture := image.NewRGBA(image.Rect(0, 0, tinyImageSide, tinyImageSide))
		for x := range tinyImageSide {
			for y := range tinyImageSide {
				picture.Set(x, y, color.RGBA{R: uint8(x * tinyImageStride), G: uint8(y * tinyImageStride), B: uint8((x + y) * tinyImageStride), A: math.MaxUint8})
			}
		}
		file := testcheck.Must(os.Create(filepath.Join(roots.datasets, "gradient.png")))(t)
		testcheck.NoError(t, png.Encode(file, picture))
		testcheck.NoError(t, file.Close())
		manifest := filepath.Join(roots.datasets, "manifest.txt")
		testcheck.NoError(t, os.WriteFile(manifest, []byte("gradient.png\n"), 0o600))
		requireRoutePublishesIn(t, roots, "diffusionimage", "-model", model, "-images", manifest)
	})

}

// routeTestSteps is how many updates a route test trains.
const routeTestSteps = 2

// requireRoutePublishes trains route with args for routeTestSteps updates
// into a fresh store and holds it to publishing a checkpoint recorded there
// at its last step, which it returns.
func requireRoutePublishes(t *testing.T, route string, args ...string) (trainingprogram.Checkpoint, string) {
	t.Helper()
	return requireRoutePublishesIn(t, newRouteDataRoot(t), route, args...)
}

// requireRoutePublishesIn trains route inside roots and verifies the published checkpoint.
func requireRoutePublishesIn(t *testing.T, roots routeDataRoot, route string, args ...string) (trainingprogram.Checkpoint, string) {
	t.Helper()
	t.Setenv(dataroot.Env, roots.base)
	storePath, out := roots.store, filepath.Join(roots.checkpoints, "checkpoint")
	args = append([]string{route, "-steps", fmt.Sprint(routeTestSteps), "-out", out}, args...)
	if err := runRoute(t.Context(), args); err != nil {
		t.Fatalf("%s route: %v", route, err)
	}
	checkpoint := testcheck.Must(trainingprogram.LoadCheckpoint(out))(t)
	store := testcheck.Must(overgodb.OpenReadOnly(storePath))(t)
	defer store.Close()
	if _, recorded, err := store.Artifact(t.Context(), checkpoint.ID()); err != nil || !recorded || checkpoint.Optimizer.Step != routeTestSteps {
		t.Fatalf("checkpoint %s at step %d recorded %t (%v), want the route's %d steps recorded", checkpoint.ID(), checkpoint.Optimizer.Step, recorded, err, routeTestSteps)
	}
	return checkpoint, out
}

// The generated training image is an 8x8 colour gradient.
const tinyImageSide, tinyImageStride = 8, 32

// writeTinyDiffusionImage writes the committed tiny u-vit golden model, its
// weights generated as the golden's generator does, as a checkpoint
// directory the diffusionimage loader reads, and returns the directory.
func writeTinyDiffusionImage(t *testing.T, directory string) string {
	t.Helper()
	var fixture struct {
		WeightKeys   []string
		WeightShapes map[string][]int
	}
	testcheck.NoError(t, jsonfile.Decode(testcheck.FixturePath(t, "fixtures/simplediffusion/udit_tiny.json"), &fixture))
	// The golden generator's pattern: value i of key k is
	// ((i+(k+1)*7)%29-14)/128.
	const offsetStride, period, center, scale = 7, 29, 14, 128
	tensors := make(map[string][]float32, len(fixture.WeightKeys))
	for index, key := range fixture.WeightKeys {
		values := make([]float32, elementCount(fixture.WeightShapes[key]))
		for element := range values {
			values[element] = float32((element+(index+1)*offsetStride)%period-center) / scale
		}
		tensors[key] = values
	}
	writeModelDirectory(t, directory, "config.json", `{"model_type":"uvit"}`, tensors, fixture.WeightShapes)
	return directory
}

// writeModelDirectory writes a model directory: its declaration and its
// float32 weights.
func writeModelDirectory(t *testing.T, directory, declaration, content string, tensors map[string][]float32, shapes map[string][]int) {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, declaration), []byte(content), 0o600))
	testcheck.NoError(t, safetensors.Save(filepath.Join(directory, trainingprogram.CheckpointWeights), tensors, shapes, nil))
}

// elementCount is how many values a tensor of shape holds.
func elementCount(shape []int) int {
	count := 1
	for _, extent := range shape {
		count *= extent
	}
	return count
}
