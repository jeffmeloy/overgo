//go:build cudatest

package latentimage

import (
	"math"
	"testing"

	"overgo/internal/media"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// TestVAEProgramCUDAMatchesReference proves the QwenImage spatial decode graph
// runs on the CUDA generic executor and agrees with the reference backend at
// synthetic scale: every op the decode needs (post_quant pointwise, causal
// Conv2D, channel L2 norm, SiLU, global spatial Attention, nearest-2x RepeatHeads
// upsample, head) executes on the 4090D and matches the host golden. Model-free.
func TestVAEProgramCUDAMatchesReference(t *testing.T) {
	d := syntheticVAEDecoder(t)
	const lh, lw = 8, 8
	z := make([]float32, d.ZDim*lh*lw)
	state := uint64(0x77aa33)
	for i := range z {
		state = state*6364136223846793005 + 1442695040888963407
		z[i] = float32((float64(state>>11)/float64(1<<53) - 0.5) * 2)
	}
	prog, err := CompileVAEProgram(d, lh, lw, dtype.F32)
	if err != nil {
		t.Fatalf("CompileVAEProgram: %v", err)
	}
	want, _, _, err := prog.DecodeGraph(reference.Execute, d.LatentsMean, d.LatentsStd, z)
	if err != nil {
		t.Fatalf("reference DecodeGraph: %v", err)
	}
	run, peak, closeFn := cudaVAERunner(t)
	defer closeFn()
	got, _, _, err := prog.DecodeGraph(run, d.LatentsMean, d.LatentsStd, z)
	if err != nil {
		t.Fatalf("CUDA DecodeGraph: %v", err)
	}
	maxAbs := 0.0
	u8Diff := 0
	for i := range want {
		g := float64(got[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			t.Fatalf("CUDA pixel[%d] non-finite", i)
		}
		if a := math.Abs(float64(want[i]) - g); a > maxAbs {
			maxAbs = a
		}
		if media.SignedUnitF32ToU8(want[i]) != media.SignedUnitF32ToU8(got[i]) {
			u8Diff++
		}
	}
	t.Logf("CUDA vs reference: max_abs=%.3e u8_diff=%d/%d peak_device=%.1fMB", maxAbs, u8Diff, len(want), float64(peak())/(1<<20))
	if maxAbs > 2e-3 {
		t.Fatalf("CUDA/reference divergence max_abs=%.3e exceeds 2e-3", maxAbs)
	}
}
