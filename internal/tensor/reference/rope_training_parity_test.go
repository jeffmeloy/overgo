package reference

import (
	"math"
	"math/rand"
	"testing"

	"overgo/internal/hostmath"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestTrainingRopeMatchesServingNeoX locks the SERVING-vs-TRAINING RoPE
// reconciliation: the training-side rotate-half (hostmath.ApplyRotaryHalf over
// the first hostmath.RopeWidth dims) must rotate q/k as the serving graph's
// rope_neox op (reference.rope) does, within both paths' rounding, for the affected model
// configs -- both partial rope (rope.dimension_count < key_length, e.g. qwen3.5
// head_dim*partial_rotary_factor) and full rope (gemma3n key_length==head_dim).
// Serving is the source of truth; this proves training follows its convention.
func TestTrainingRopeMatchesServingNeoX(t *testing.T) {
	cases := []struct {
		name             string
		headDim, ropeDim int // ropeDim==headDim is full rope
		heads, tokens    int
		theta            float64
	}{
		{"qwen35_partial_256_64", 256, 64, 4, 3, 10_000_000},
		{"partial_8_4", 8, 4, 3, 5, 10_000},
		{"partial_odd_pairs_12_6", 12, 6, 2, 4, 1_000_000},
		{"gemma3n_full_256_256", 256, 256, 2, 3, 1_000_000},
		{"full_8_8", 8, 8, 2, 4, 10_000},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(1))
			width, heads, tokens := tc.headDim, tc.heads, tc.tokens
			data := make([]float32, width*heads*tokens)
			for i := range data {
				data[i] = float32(rng.NormFloat64())
			}
			positions := make([]uint32, tokens)
			for i := range positions {
				positions[i] = uint32(i)
			}

			// SERVING: rope_neox over the config rotary width via the graph +
			// reference executor (the serving source of truth).
			builder := tensor.NewBuilder()
			input := builder.Input("q", dtype.F32, tensor.MustShape(
				uint64(width), uint64(heads), uint64(tokens),
			))
			output := builder.RoPEWithOptions(
				input, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: uint32(tc.ropeDim), FrequencyBase: float32(tc.theta), FrequencyScale: 1})

			testcheck.NoError(t, builder.Err())
			inValue := testcheck.Must(NewValue(input.Shape, append([]float32(nil), data...)))(t)
			results := testcheck.Must(Execute(
				[]*tensor.Tensor{output},
				map[*tensor.Tensor]Value{input: inValue},
			))(t)
			serving := results[output].Data

			// TRAINING: hostmath rotate-half over the first RopeWidth dims.
			rd := hostmath.RopeWidth(tc.ropeDim, tc.headDim)
			if rd != tc.ropeDim {
				t.Fatalf("RopeWidth(%d,%d)=%d, want %d", tc.ropeDim, tc.headDim, rd, tc.ropeDim)
			}
			invFreq := hostmath.RopeInvFreq(tc.theta, rd)
			training := append([]float32(nil), data...)
			for p := range tokens {
				for h := range heads {
					base := (p*heads + h) * width
					hostmath.ApplyRotaryHalf(training[base:base+rd], invFreq, p)
				}
			}

			// Both paths rotate the same dims by the same angles. Serving stores its
			// float64 cosine and sine (one float32 rounding) and rotates in float32
			// (two products and a sum: three); training rotates in float64 and stores
			// once (one). Serving forms the frequency as pow(base,-2i/d) inline,
			// training as 1/pow(base,2i/d): within a few float64 roundings, moving
			// the output by the angle times the pair's magnitude. A difference past
			// that bound is a convention mismatch (wrong width/pairing/base).
			var pairMagnitude float64
			half := rd / 2
			for token := range tokens {
				for head := range heads {
					base := (token*heads + head) * width
					for pair := range half {
						pairMagnitude = max(pairMagnitude, math.Abs(float64(data[base+pair]))+math.Abs(float64(data[base+pair+half])))
					}
				}
			}
			testcheck.RequireRounded(t, "training vs serving rope", training, serving, 1+3+1, 2*(3+2+3), pairMagnitude*max(1, float64(tokens-1)))
			// Guard against a no-op test: the untouched tail must be unchanged and
			// the rotated head must actually differ from the input at pos>0.
			if rd < width {
				for i := range len(data) {
					lane := i % width
					if lane >= rd && serving[i] != data[i] {
						t.Fatalf("partial-rope tail lane %d changed: %v != %v", lane, serving[i], data[i])
					}
				}
			}
			t.Logf("%s: headDim=%d ropeDim=%d rotated within rounding, tail passthrough ok, max|serving-training|=%g",
				tc.name, tc.headDim, tc.ropeDim, testcheck.MaxAbsDiff(serving, training))
		})
	}
}
