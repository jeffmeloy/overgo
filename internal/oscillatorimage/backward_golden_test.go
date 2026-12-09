package oscillatorimage

import (
	"testing"
)

// TestDynamicsBackwardFiniteDiff: coupled state/parameter VJPs vs central
// differences (the reference gates these VJPs by finite difference, not
// goldens).
func TestDynamicsBackwardFiniteDiff(t *testing.T) {
	b, n, nc := 2, 5, 2
	tot := n + nc
	state := randF32(b*tot, 31)
	omega := randF32(n, 32)
	omegaC := randF32(nc, 33)
	K := randF32(n*n, 34)
	Kc := randF32(nc*nc, 35)
	drive := randF32(b*n*nc, 36)
	dOut := randF32(b*tot, 37)
	dState := make([]float32, len(state))
	dOmega, dK := make([]float32, len(omega)), make([]float32, len(K))
	dOmegaC, dKc, dDrive := make([]float32, len(omegaC)), make([]float32, len(Kc)), make([]float32, len(drive))
	conditionalKuramotoBackwardAccumulate(dState, dOmega, dK, dOmegaC, dKc, dDrive, state, K, Kc, drive, dOut, b, n, nc, 1, 1, 1)
	loss := func() float64 {
		v := make([]float32, len(state))
		trig := make([]float64, 2*tot)
		conditionalKuramotoForwardInto(v, state, omega, omegaC, K, Kc, drive, b, n, nc, 1, 1, 1, trig[:tot], trig[tot:])
		var s float64
		for i := range v {
			s += float64(dOut[i]) * float64(v[i])
		}
		return s
	}
	idx := func(a []float32) []int { return []int{0, len(a) / 2, len(a) - 1} }
	finiteDiffGradCheck(t, "dState", state, dState, idx(state), 1e-4, 1e-2, loss)
	finiteDiffGradCheck(t, "dOmega", omega, dOmega, idx(omega), 1e-4, 1e-2, loss)
	finiteDiffGradCheck(t, "dK", K, dK, idx(K), 1e-4, 1e-2, loss)
	finiteDiffGradCheck(t, "dOmegaC", omegaC, dOmegaC, idx(omegaC), 1e-4, 1e-2, loss)
	finiteDiffGradCheck(t, "dKc", Kc, dKc, idx(Kc), 1e-4, 1e-2, loss)
	finiteDiffGradCheck(t, "dDrive", drive, dDrive, idx(drive), 1e-4, 1e-2, loss)
}

// TestReadoutBackwardFiniteDiff: ref-oscillator sin/cos readout VJP vs
// central differences.
func TestReadoutBackwardFiniteDiff(t *testing.T) {
	b, n := 2, 6
	phases := randF32(b*n, 21)
	dFeat := randF32(b*2*n, 22)
	dPhases := make([]float32, len(phases))
	readoutTransformBackwardInto(dPhases, n, 0, dFeat, phases, b, n, n, 0, "ref_oscillator", "sin_cos")
	loss := func() float64 {
		f := readoutTransform(phases, b, n, n, 0, "ref_oscillator", "sin_cos")
		var s float64
		for i := range f {
			s += float64(dFeat[i]) * float64(f[i])
		}
		return s
	}
	finiteDiffGradCheck(t, "dPhases", phases, dPhases, []int{0, 1, n, b*n - 1}, 1e-4, 1e-2, loss)
}
