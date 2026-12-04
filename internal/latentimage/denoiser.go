package latentimage

import "overgo/internal/media"

// ModFieldsOr6 returns the modulation field count, defaulting to the reference 6
// when the spec has not been checkpoint-verified yet.
func (t TransformerSpec) ModFieldsOr6() int {
	return media.PairedShiftScaleGateFields(t.ModFields)
}

// DenoiserWitness: the structural oracle for the denoiser port -- every derived
// tensor shape vs the real checkpoint, plus the consumed/present tallies.
type DenoiserWitness struct {
	Checks    []Check
	Tensors   int // manifest size (tensors the forward consumes)
	NormEps   float64
	ModFields int
}
