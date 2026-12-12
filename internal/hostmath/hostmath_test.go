package hostmath

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestTranspose2D(t *testing.T) {
	input := []float32{1, 2, 3, 4, 5, 6}
	transposed := Transpose2D(input, 2, 3)
	if want := []float32{1, 4, 2, 5, 3, 6}; !slices.Equal(transposed, want) {
		t.Fatalf("transpose = %v, want %v", transposed, want)
	}
	if roundTrip := Transpose2D(transposed, 3, 2); !slices.Equal(roundTrip, input) {
		t.Fatalf("round trip = %v, want %v", roundTrip, input)
	}
}

func TestGradientSlot(t *testing.T) {
	gradients := map[string][]float32{}
	slot := GradientSlot(gradients, "weight", 3)
	slot[1] = 2
	if reused := GradientSlot(gradients, "weight", 3); !slices.Equal(reused, []float32{0, 2, 0}) {
		t.Fatalf("reused slot = %v", reused)
	}
}

func TestChannelMixF64Into(t *testing.T) {
	const channels, positions = 2, 2
	input := []float32{1, 2, 3, 4}
	identity := []float32{1, 0, 0, 1}
	bias := []float32{5, 6}
	output := make([]float32, channels*positions)
	testcheck.NoError(t, ChannelMixF64Into(output, input, identity, bias, channels, channels, positions))
	if want := []float32{6, 7, 9, 10}; !slices.Equal(output, want) {
		t.Fatalf("channel mix = %v, want %v", output, want)
	}
	if err := ChannelMixF64Into(output[:len(output)-1], input, identity, bias, channels, channels, positions); err == nil {
		t.Fatal("channel mix accepted a short destination")
	}
}

func TestLinearBF16MatchesPromotedLinear(t *testing.T) {
	x := []float32{0.25, -2, 3.5, 1}
	words := []uint16{0x3f80, 0xc000, 0x3f00, 0x4040}
	weights := make([]float32, len(words))
	for index, word := range words {
		weights[index] = math.Float32frombits(uint32(word) << 16)
	}
	want, got := make([]float32, 4), make([]float32, 4)
	Linear(want, x, weights, 2, 2, 2)
	LinearBF16(got, x, words, 2, 2, 2)
	if !slices.Equal(got, want) {
		t.Fatalf("native BF16 linear = %v, promoted = %v", got, want)
	}
	// Six input rows: a block of four taken together and two taken singly, of
	// sums long enough for their order to show in the last place.
	const rows, in, out = 6, 37, 5
	state := uint32(7)
	next := func() uint32 {
		state = state*1664525 + 1013904223
		return state
	}
	wide, stored := make([]float32, rows*in), make([]uint16, out*in)
	for index := range wide {
		wide[index] = float32(next()>>8)/float32(1<<24) - 0.5
	}
	promoted := make([]float32, len(stored))
	for index := range stored {
		// Sign and seven mantissa bits vary; the exponent stays near one.
		stored[index] = uint16(next()>>16)&0x807f | 0x3f00
		promoted[index] = math.Float32frombits(uint32(stored[index]) << 16)
	}
	want, got = make([]float32, rows*out), make([]float32, rows*out)
	Linear(want, wide, promoted, rows, in, out)
	LinearBF16(got, wide, stored, rows, in, out)
	if !slices.Equal(got, want) {
		t.Fatalf("native BF16 linear of %d rows = %v, promoted = %v", rows, got, want)
	}
}

func TestLinearBF16BackwardInput(t *testing.T) {
	words := []uint16{0x3f80, 0xc000, 0x3f00, 0x4040}
	dy := []float32{2, -1}
	dx := make([]float32, 2)
	LinearBF16BackwardInput(dx, dy, words, 1, 2, 2)
	if want := []float32{1.5, -7}; !slices.Equal(dx, want) {
		t.Fatalf("input gradient = %v, want %v", dx, want)
	}
}

func TestLinearBackwardWeightOnly(t *testing.T) {
	x := []float32{1, 2, -1, 3}
	dy := []float32{2, -1, 4, 0.5}
	dW := make([]float32, 4)
	LinearBackward(nil, dW, nil, x, nil, dy, 2, 2, 2, false)
	if want := []float32{-2, 16, -1.5, -0.5}; !slices.Equal(dW, want) {
		t.Fatalf("weight-only gradient = %v, want %v", dW, want)
	}
}

// TestGELUTanh pins the tanh approximation against PyTorch gelu(approximate="tanh").
func TestGELUTanh(t *testing.T) {
	v := []float32{0, 1, -1, 2, -2, 0.5}
	want := []float64{0, 0.8411919906082768, -0.15880801, 1.9545976, -0.04540229, 0.34571400982514394}
	GELUTanhInPlace(v)
	// Here: float64 stored once. PyTorch's float32 values (eight digits printed: one rounding) come from its
	// float32 chain: the cube (two), its coefficient's product and sum (two), the scale (one), tanh within an ulp
	// (two), the sum with one and the products by x and a half (two). A relative error in tanh's argument moves the
	// output by up to x times that argument: at x = 2, 2*0.8*(2 + 0.045*8).
	const x = 2
	testcheck.RequireRounded(t, "gelu", v, want, 1+1+2+2+1+2+2, 2*8, x*math.Sqrt(2/math.Pi)*(x+GELUTanhCubicCoefficient*x*x*x))
}

// TestLayerNormInto checks mean/biased-variance normalization, the affine
// path, the no-affine path, aliasing, and the affine width panic.
func TestLayerNormInto(t *testing.T) {
	const d, eps = 4, 1e-6
	x := []float32{1, 2, 3, 4, -2, 0, 2, 8}
	weight := []float32{1.5, -0.5, 2, 1}
	bias := []float32{0.1, -0.2, 0.3, 0}
	out := make([]float32, len(x))
	LayerNormInto(out, x, weight, bias, 2, d, eps)
	for r := range 2 {
		row := x[r*d : (r+1)*d]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= d
		var variance float64
		for _, v := range row {
			dv := float64(v) - mean
			variance += dv * dv
		}
		variance /= d
		inv := 1 / math.Sqrt(variance+eps)
		for j := range d {
			// The host's float64 operations, in its order, stored once: bit for bit.
			want := float32((float64(row[j])-mean)*inv*float64(weight[j]) + float64(bias[j]))
			if math.Float32bits(out[r*d+j]) != math.Float32bits(want) {
				t.Fatalf("ln[%d][%d] = %g, want %g", r, j, out[r*d+j], want)
			}
		}
	}
	plain := make([]float32, d)
	LayerNormInto(plain, x[:d], nil, nil, 1, d, eps)
	var sum, ss, magnitude float64
	for _, v := range plain {
		sum += float64(v)
		ss += float64(v) * float64(v)
		magnitude += math.Abs(float64(v))
	}
	// Each output is its float64 normalization (mean, variance of four, the root and division: eleven roundings)
	// stored once; the test's float64 sum of four adds three. The standardized row sums to zero, and its mean square
	// is variance/(variance+eps) for variance 1.25: squaring doubles each output's relative error.
	const variance = 1.25
	testcheck.RequireRounded(t, "no-affine row sum", []float64{sum}, []float64{0}, 1, 11+3, magnitude)
	testcheck.RequireRounded(t, "no-affine row mean square", []float64{ss / d}, []float64{variance / (variance + eps)}, 2, 2*11+3+1, 1)
	aliased := append([]float32(nil), x[:d]...)
	LayerNormInto(aliased, aliased, nil, nil, 1, d, eps)
	for j := range plain {
		if aliased[j] != plain[j] {
			t.Fatalf("aliased LayerNorm differs at %d", j)
		}
	}
	defer func() {
		if recover() == nil {
			t.Fatal("want panic on mismatched affine width")
		}
	}()
	LayerNormInto(out, x, weight[:2], bias, 2, d, eps)
}

// TestGELUErf pins the exact-erf GELU against closed-form Phi values.
func TestGELUErf(t *testing.T) {
	v := []float32{0, 1, -1, 2, 0.5}
	want := []float64{0, 0.8413447460685429, -0.15865525393145707, 1.9544997361036416, 0.34573123063700656}
	GELUErfInPlace(v)
	// float64 erf (within an ulp: two roundings), a division, a sum and two products, stored once; the closed form
	// as many in float64. The largest term: x = 2.
	testcheck.RequireRounded(t, "geluErf", v, want, 1, 2*(2+4), 2)
	// At 10 GELU falls short of 10 by 5*erfc(10/sqrt 2), far below float64's rounding of 10.
	testcheck.RequireRounded(t, "geluErf(10)", []float64{GELUErf(10)}, []float64{10 - 5*math.Erfc(10/math.Sqrt2)}, 0, 2*(2+4), 10)
}

// bruteBidirectional: direct per-query softmax over an explicit key subset.
func bruteBidirectional(q, k, v []float32, querySeq, keySeq, heads, headDim int, allowed func(int) bool) []float32 {
	out := make([]float32, querySeq*heads*headDim)
	for h := range heads {
		for qi := range querySeq {
			var keys []int
			var scores []float64
			for ki := range keySeq {
				if !allowed(ki) {
					continue
				}
				var dot float64
				for d := range headDim {
					dot += float64(q[(qi*heads+h)*headDim+d]) * float64(k[(ki*heads+h)*headDim+d])
				}
				keys = append(keys, ki)
				scores = append(scores, dot)
			}
			mx := math.Inf(-1)
			for _, s := range scores {
				mx = max(mx, s)
			}
			var sum float64
			for i, s := range scores {
				scores[i] = math.Exp(s - mx)
				sum += scores[i]
			}
			for i, ki := range keys {
				w := scores[i] / sum
				for d := range headDim {
					out[(qi*heads+h)*headDim+d] += float32(w * float64(v[(ki*heads+h)*headDim+d]))
				}
			}
		}
	}
	return out
}

func TestMaskedBidirectionalAttention(t *testing.T) {
	const querySeq, keySeq, heads, headDim = 3, 5, 2, 4
	fill := func(n int, seed float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(seed + float64(i)*0.7))
		}
		return out
	}
	q := fill(querySeq*heads*headDim, 0.1)
	k := fill(keySeq*heads*headDim, 0.5)
	v := fill(keySeq*heads*headDim, 0.9)

	got := make([]float32, querySeq*heads*headDim)
	MaskedBidirectionalAttention(got, q, k, v, querySeq, keySeq, heads, heads, headDim, nil)
	// The brute force makes the host's float64 scores, exponentials, sum and weights and its float32 accumulation in
	// the same order: bit for bit.
	want := bruteBidirectional(q, k, v, querySeq, keySeq, heads, headDim, func(int) bool { return true })
	if !slices.Equal(got, want) {
		t.Fatalf("unmasked = %v, want %v", got, want)
	}

	mask := []bool{true, true, false, true, false}
	MaskedBidirectionalAttention(got, q, k, v, querySeq, keySeq, heads, heads, headDim, mask)
	want = bruteBidirectional(q, k, v, querySeq, keySeq, heads, headDim, func(ki int) bool { return mask[ki] })
	if !slices.Equal(got, want) {
		t.Fatalf("masked = %v, want %v", got, want)
	}
}

// TestCausalAttentionStepMatchesFull: stepping a query at each position over
// the accumulated cache must be BIT-identical to the full-sequence core's
// row — the contract incremental decode relies on.
func TestCausalAttentionStepMatchesFull(t *testing.T) {
	// Equal scores make the value reduction an arithmetic mean despite cancellation.
	values := []float32{1e8, 1, -1e8}
	mean := make([]float32, 1)
	CausalAttentionStep(mean, []float32{0}, make([]float32, len(values)), values, len(values), 1, 1, 1)
	// Each weight is the stored float32 of 1/3; its float64 products with 1e8 and -1e8 are exact and cancel, leaving
	// the weight itself: bit for bit.
	if want := float32(1.0 / 3.0); math.Float32bits(mean[0]) != math.Float32bits(want) {
		t.Fatalf("causal value mean=%g, want %g", mean[0], want)
	}
	const seq, heads, kvHeads, headDim = 6, 4, 2, 8
	fill := func(n int, seed float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(seed + float64(i)*0.7))
		}
		return out
	}
	q := fill(seq*heads*headDim, 0.2)
	k := fill(seq*kvHeads*headDim, 0.6)
	v := fill(seq*kvHeads*headDim, 1.1)

	full := make([]float32, seq*heads*headDim)
	CausalAttention(full, q, k, v, seq, heads, kvHeads, headDim)

	step := make([]float32, heads*headDim)
	for pos := range seq {
		cached := (pos + 1) * kvHeads * headDim
		CausalAttentionStep(step, q[pos*heads*headDim:(pos+1)*heads*headDim], k[:cached], v[:cached], pos+1, heads, kvHeads, headDim)
		for i, value := range step {
			if value != full[pos*heads*headDim+i] {
				t.Fatalf("pos %d element %d: step %g != full %g", pos, i, value, full[pos*heads*headDim+i])
			}
		}
	}
}
