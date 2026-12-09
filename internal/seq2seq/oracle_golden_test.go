package seq2seq

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// oracleFile mirrors fixtures/needle_forward_oracle.json: a JAX 0.11.0
// reference forward over one (src, tgt) pair. The *_f32 variants ran the
// reference in f32 params — the cleaner target for this f32-host port; the
// unsuffixed variants are the bf16 native path and pin argmax.
type oracleFile struct {
	Src           []int     `json:"src"`
	Tgt           []int     `json:"tgt"`
	Logits        []float32 `json:"logits"`
	EncoderOut    []float32 `json:"encoder_out"`
	LogitsF32     []float32 `json:"logits_f32"`
	EncoderOutF32 []float32 `json:"encoder_out_f32"`
	JaxVersion    string    `json:"jax_version"`
}

// Tolerances bound the compute path against the f32 JAX oracle in relRMS,
// the reference implementation's parity metric. The gap is oracle-side
// activation rounding, not port noise: this port measures encoder relRMS
// 0.0040101128 / logits 0.0024195983, and the reference host
// implementation (an independent f64-accumulating port) measures
// 0.0040101069 / 0.0024196066 against the same fixture — agreement to 7
// significant digits pins the residual on the JAX side. Thresholds sit at
// ~2x the measured floor; the hard behavioral assertion is argmax equality
// against the bf16 native oracle (the reference test's contract).
const (
	encoderRelRMSTolerance = 8e-3
	logitsRelRMSTolerance  = 5e-3
)

func readOracle(t *testing.T) *oracleFile {
	t.Helper()
	path := testcheck.FixturePath(t, "fixtures/needle_forward_oracle.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("UNAVAILABLE: forward oracle absent at %s; parity NOT verified", path)
	}
	var oracle oracleFile
	testcheck.NoError(t, json.Unmarshal(raw, &oracle))
	if len(oracle.Src) == 0 || len(oracle.Tgt) == 0 {
		t.Fatalf("oracle has empty src/tgt")
	}
	return &oracle
}

// loadArtifactModel resolves the artifact through the data-root contract;
// absent artifact skips LOUDLY (UNAVAILABLE is never green).
func loadArtifactModel(t *testing.T) *Model {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.ResolveModelPath("needle")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatalf("UNAVAILABLE: artifact absent at %s; parity NOT verified", dir)
	}
	model := testcheck.Must(Load(dir))(t)
	return model
}

func relRMS(got, want []float32) float64 {
	if len(got) == 0 || len(got) != len(want) {
		return math.Inf(1)
	}
	var num, den float64
	for i := range got {
		delta := float64(got[i]) - float64(want[i])
		if math.IsNaN(delta) || math.IsInf(delta, 0) {
			return math.Inf(1)
		}
		num += delta * delta
		den += float64(want[i]) * float64(want[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

func TestOracleRejectsNonFinite(t *testing.T) {
	finite := []float32{1}
	for _, value := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		invalid := []float32{value}
		for _, pair := range [][2][]float32{{invalid, finite}, {finite, invalid}, {invalid, invalid}} {
			if difference := relRMS(pair[0], pair[1]); !(difference > encoderRelRMSTolerance) || !(difference > logitsRelRMSTolerance) {
				t.Fatalf("non-finite comparison can pass native bounds: %v vs %v: %g", pair[0], pair[1], difference)
			}
		}
	}
	for _, pair := range [][2][]float32{{nil, nil}, {finite, nil}, {nil, finite}} {
		if difference := relRMS(pair[0], pair[1]); !math.IsInf(difference, 1) {
			t.Fatalf("absent or mismatched vectors received credit: %g", difference)
		}
	}
	if difference := relRMS(finite, finite); difference != 0 {
		t.Fatalf("equal finite vectors changed: %g", difference)
	}
}

func rowArgmax(values []float32, rows, cols int) []int {
	out := make([]int, rows)
	for row := range out {
		out[row] = argmax(values[row*cols : (row+1)*cols])
	}
	return out
}

// TestGreedyGenerationStable: parity leg (d) — a short greedy generation
// from the oracle source terminates, stays in-vocab, and is deterministic.
func executeGenerationStages(model *Model, source []int, limit int) ([]int, error) {
	encoded, err := model.encodeTokens(source, limit)
	if err != nil {
		return nil, err
	}
	selector, err := model.prepareTokens(encoded)
	if err != nil {
		return nil, err
	}
	return selector.selectTokens()
}
