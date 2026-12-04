//go:build cudatest

package devicemath

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/testcheck"
)

func rmsNormBackwardTest(worker *device.Worker, x, weight, dY []float32, rows, d int, eps float64) (dx, dscale []float32, err error) {
	if rows <= 0 || d <= 0 || len(x) != rows*d || len(dY) != rows*d || len(weight) != d {
		return nil, nil, fmt.Errorf("rmsNormBackwardTest: shape mismatch (rows=%d d=%d x=%d dY=%d w=%d)", rows, d, len(x), len(dY), len(weight))
	}
	dx = make([]float32, rows*d)
	dscale = make([]float32, d)
	err = withCUDA(worker, func(scope *cudaScope) error {
		var dyPtr, xPtr, wPtr, dxPtr, dsPtr, inversePtr driver.DevicePtr
		if err := scope.fill([]deviceSlot{{&dyPtr, dY, 0}, {&xPtr, x, 0}, {&wPtr, weight, 0}, {&dxPtr, nil, rows * d}, {&dsPtr, dscale, 0}, {&inversePtr, nil, rows}}); err != nil {
			return err
		}
		if err := scope.rmsNormBackward(dyPtr, xPtr, wPtr, dxPtr, dsPtr, inversePtr, rows, d, eps); err != nil {
			return err
		}
		return scope.finish(cudaDownload{dx, dxPtr}, cudaDownload{dscale, dsPtr})
	})
	if err != nil {
		return nil, nil, err
	}
	return dx, dscale, nil
}

// rmsNormLossF64 returns L = sum(dy ⊙ y) for affine RMSNorm in float64.
func rmsNormLossF64(x, weight, dy []float32, rows, d int, eps float64) float64 {
	var loss float64
	for r := range rows {
		var ss float64
		for i := range d {
			v := float64(x[r*d+i])
			ss += v * v
		}
		inv := 1.0 / math.Sqrt(ss/float64(d)+eps)
		for i := range d {
			y := float64(x[r*d+i]) * inv * float64(weight[i])
			loss += float64(dy[r*d+i]) * y
		}
	}
	return loss
}

// TestRMSNormBackwardGradCheck verifies device rmsNormBackward (dx and the weight
// gradient dscale) against float64 central finite differences of L = sum(dy ⊙ y).
func TestRMSNormBackwardGradCheck(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()

	const rows, d = 8, 16
	const eps = 1e-6
	rng := rand.New(rand.NewSource(7))
	x := randSlice(rng, rows*d)
	weight := randSlice(rng, d)
	dy := randSlice(rng, rows*d)

	dx, dscale, err := rmsNormBackwardTest(worker, x, weight, dy, rows, d, eps)
	testcheck.NoError(t, err)

	const feps = 1e-3
	gradCheck := func(name string, param, analytic []float32) float64 {
		var maxDiff float64
		for i := range param {
			orig := param[i]
			param[i] = orig + float32(feps)
			lp := rmsNormLossF64(x, weight, dy, rows, d, eps)
			param[i] = orig - float32(feps)
			lm := rmsNormLossF64(x, weight, dy, rows, d, eps)
			param[i] = orig
			if diff := math.Abs((lp-lm)/(2*feps) - float64(analytic[i])); diff > maxDiff {
				maxDiff = diff
			}
		}
		t.Logf("%s: max |grad-fd| %.3e", name, maxDiff)
		return maxDiff
	}
	const tolerance = 2e-3
	worst := gradCheck("dx", x, dx)
	worst = max(worst, gradCheck("dscale", weight, dscale))
	if worst > tolerance {
		t.Fatalf("worst grad-check %.3e > %.1e", worst, tolerance)
	}
}
