// Package roundoff is the one home of the float formats' unit roundoffs and epsilons: production's derived bounds (the
// composition fits, the spectral rank) and the tests' (testcheck.MixedRoundingBound) read them here, so no other file
// writes a format's epsilon. It declares constants alone, the formats' definitions.
package roundoff

// The unit roundoffs of the float formats: half the gap between one and the next value of the format, the largest
// relative error one round-to-nearest into it makes; the gap itself, a format's machine epsilon, is twice it.
const (
	// F32 is float32's unit roundoff, 2^-24 (float32 keeps 23 fraction bits).
	F32 = 0x1p-24
	// F64 is float64's unit roundoff, 2^-53 (float64 keeps 52 fraction bits).
	F64 = 0x1p-53
	// F32Epsilon is float32's machine epsilon, the gap between one and the next float32: one unit in the last place
	// at one, the most a faithfully rounded operation errs relative to its result.
	F32Epsilon = 2 * F32
	// F64Epsilon is float64's machine epsilon, the gap between one and the next float64.
	F64Epsilon = 2 * F64
	// BF16 is bfloat16's unit roundoff, 2^-8 (a float32's upper sixteen bits keep 7 fraction bits).
	BF16 = 0x1p-8
	// BF16Epsilon is bfloat16's machine epsilon, the gap between one and the next bfloat16.
	BF16Epsilon = 2 * BF16
)
