package ksampler

import (
	"math"
	"testing"
)

// TestFullDenoiseIsTheFloatKSamplerCompares holds the cutoff to the float Python reads the pinned source's 0.9999 as,
// its bits printed by struct.pack: a schedule is cut by a float64 comparison with it, strict above.
func TestFullDenoiseIsTheFloatKSamplerCompares(t *testing.T) {
	t.Parallel()
	if math.Float64bits(FullDenoise) != 0x3fefff2e48e8a71e {
		t.Errorf("FullDenoise is the float64 %#016x, and KSampler's 0.9999 is 0x3fefff2e48e8a71e", math.Float64bits(FullDenoise))
	}
}
