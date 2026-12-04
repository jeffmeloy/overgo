package seriesforecast

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/modeltest"
	"overgo/internal/optimizer"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

func testOptimizerConfig(t *testing.T, model *Model) optimizer.Config {
	t.Helper()
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(model.TrainableParameterCount()))(t)
	return config
}

// artifactDir resolves the real timesfm artifact through the data-root
// contract; absent artifact skips LOUDLY (UNAVAILABLE is never green — the
// skip names what was not tested).
func artifactDir(t *testing.T) string {
	t.Helper()
	dir := modeltest.Directory(t, "timesfm-2.5-200m-transformers")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatalf("UNAVAILABLE: timesfm artifact absent at %s; dims-vs-artifact NOT verified", dir)
	}
	return dir
}

func (t *Trainer) ParameterCount() int { return t.pack.ParameterCount() }

func (t *Trainer) Loss(input, target []float32) (float64, error) {
	forward, err := t.forward(input)
	if err != nil {
		return 0, err
	}
	_, _, total, _, err := t.loss(forward.forecast, target)
	return total, err
}
