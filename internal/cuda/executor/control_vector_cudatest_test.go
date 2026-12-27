//go:build cudatest

package executor

import (
	"testing"

	"overgo/internal/controlvector"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// Integer activations and signed axis directions keep both products exact.
// Include a single decode row and a multi-token prefill in the same graph.
func TestResidualControlVectorProjection(t *testing.T) {
	b := tensor.NewBuilder()
	feeds := make(map[*tensor.Tensor]reference.Value)
	var checks []graphOutputCheck
	for i, mode := range []string{"add", "project", "project-pos"} {
		cfg := controlvector.Config{Mode: mode, First: 2, Last: 2, Strength: 0.5}
		for j := range 1 + min(i, 1) {
			row := make([]float32, 8)
			row[j] = float32(1 - 2*j)
			cfg.Maps = append(cfg.Maps, controlvector.Map{Model: "fixture", Mode: mode, Width: 8, Layers: 2, Directions: map[int][]float32{2: row}})
		}
		p := testcheck.Must(controlvector.Compile(cfg, "fixture", 2, 8))(t)
		for _, name := range []string{"decode", "prefill"} {
			values := []float32{2, -4, 1, 2, 3, 4, 5, 6}
			if name == "prefill" {
				values = append(values, -2, 4, 1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 3, 4, 5, 6)
			}
			prefix := mode + "." + name + "."
			x := floatInput(b, prefix+"x", 8, uint64(len(values)/8))
			feeds[x] = reference.Value{Shape: x.Shape, Data: values}
			y := p.Apply(b, feeds, prefix, 2, x)
			testcheck.NoError(t, b.Err())
			checks = append(checks, bitExactGraphCheck(y))
		}
	}
	checkCUDAGraph(t, feeds, checks...)
}
