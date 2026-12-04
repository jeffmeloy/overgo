//go:build cudatest

package latentimage

import (
	"context"
	"math"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// The fusion graph must execute on the CUDA generic executor and agree with the
// reference backend at synthetic scale. This proves the device path: every op the
// text-fusion stream needs (zero-centered RMSNorm, gated bidirectional GQA
// Attention -- rank-4 batched for the layerwise blocks, rank-3 for the refiner --
// the transpose-free layer projector, SwiGLU, and the gelu-tanh txt_in) runs on
// the 4090D and matches the host golden. Model-free (synthetic weights); the real
// fusion rides resident BF16 weights (TestFusionResidentRealCheckpoint).
func TestFusionProgramCUDAMatchesReference(t *testing.T) {
	const textSeq = 4
	spec := syntheticSpec()
	store := syntheticStore(spec)
	enc := f32slice(syntheticFusionInput(spec, textSeq))
	weightAt := func(name string) ([]float32, error) { return store[name], nil }

	prog, err := CompileFusionProgram(spec, 1e-5, attendedTextMask(textSeq), dtype.F32)
	if err != nil {
		t.Fatalf("CompileFusionProgram: %v", err)
	}
	want, err := prog.RunHostFeed(reference.Execute, weightAt, enc)
	if err != nil {
		t.Fatalf("reference RunHostFeed: %v", err)
	}

	exec, err := executor.New(0)
	if err != nil {
		t.Fatalf("executor.New: %v", err)
	}
	defer exec.Close()
	cudaRun := func(outputs []*tensor.Tensor, feeds map[*tensor.Tensor]reference.Value) (map[*tensor.Tensor]reference.Value, error) {
		return executeCUDA(context.WithoutCancel(t.Context()), exec, outputs, feeds)
	}
	got, err := prog.RunHostFeed(cudaRun, weightAt, enc)
	if err != nil {
		t.Fatalf("CUDA RunHostFeed: %v", err)
	}

	maxAbs := 0.0
	for i := range want {
		g := got[i]
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
			t.Fatalf("CUDA fused[%d] non-finite", i)
		}
		if abs := math.Abs(float64(want[i] - g)); abs > maxAbs {
			maxAbs = abs
		}
	}
	t.Logf("fusion CUDA vs reference: max_abs=%.3e (%d fused values)", maxAbs, len(want))
	if maxAbs > 5e-3 {
		t.Fatalf("fusion CUDA/reference divergence max_abs=%.3e exceeds 5e-3", maxAbs)
	}
}
