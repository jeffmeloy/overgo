package hostmath

import (
	"math/rand"
	"testing"

	"overgo/internal/testcheck"
)

// TestWindowedCausalAttentionBackwardFiniteDifference holds the windowed VJP to a central difference of WindowedCausalAttention.
func TestWindowedCausalAttentionBackwardFiniteDifference(t *testing.T) {
	t.Parallel()
	const seq, heads, kvHeads, headDim, window = 5, 2, 1, 3, 3
	rng := rand.New(rand.NewSource(7))
	q := testcheck.NormalVectorAbout(rng, seq*heads*headDim, 0, 0.7)
	k := testcheck.NormalVectorAbout(rng, seq*kvHeads*headDim, 0, 0.7)
	v := testcheck.NormalVectorAbout(rng, seq*kvHeads*headDim, 0, 0.7)
	dOut := testcheck.NormalVectorAbout(rng, seq*heads*headDim, 0, 1)

	forward := func() []float32 {
		out := make([]float32, seq*heads*headDim)
		WindowedCausalAttention(out, q, k, v, seq, heads, kvHeads, headDim, window)
		return out
	}

	dq := make([]float32, len(q))
	dk := make([]float32, len(k))
	dv := make([]float32, len(v))
	testcheck.WindowedCausalAttentionBackward(dq, dk, dv, q, k, v, dOut, seq, heads, kvHeads, headDim, window)

	check := attentionGradient(forward, dOut, q, k, v, window, headDim)
	// Its inputs reach twice the masked tests' magnitude, and so does its rounding: a wider step keeps the bound at the
	// hand-set one it replaces, the extrapolation carrying the truncation.
	check.step = 1.0 / 2
	check.require(t, "dq", q, dq)
	check.require(t, "dk", k, dk)
	check.require(t, "dv", v, dv)
}

// TestWindowedCausalAttentionBackwardReducesToFullCausal holds the windowed VJP with window <= 0 to
// CausalAttentionBackward, bit for bit: the same sums in the same order.
func TestWindowedCausalAttentionBackwardReducesToFullCausal(t *testing.T) {
	t.Parallel()
	const seq, heads, kvHeads, headDim = 4, 4, 2, 3
	rng := rand.New(rand.NewSource(13))
	q := testcheck.NormalVectorAbout(rng, seq*heads*headDim, 0, 0.8)
	k := testcheck.NormalVectorAbout(rng, seq*kvHeads*headDim, 0, 0.8)
	v := testcheck.NormalVectorAbout(rng, seq*kvHeads*headDim, 0, 0.8)
	dOut := testcheck.NormalVectorAbout(rng, seq*heads*headDim, 0, 1)

	dqW := make([]float32, len(q))
	dkW := make([]float32, len(k))
	dvW := make([]float32, len(v))
	testcheck.WindowedCausalAttentionBackward(dqW, dkW, dvW, q, k, v, dOut, seq, heads, kvHeads, headDim, 0)

	dqF := make([]float32, len(q))
	dkF := make([]float32, len(k))
	dvF := make([]float32, len(v))
	CausalAttentionBackward(dqF, dkF, dvF, q, k, v, dOut, seq, heads, kvHeads, headDim)

	eq := func(name string, a, b []float32) {
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("%s[%d]: windowed %.9g vs full-causal %.9g", name, i, a[i], b[i])
			}
		}
	}
	eq("dq", dqW, dqF)
	eq("dk", dkW, dkF)
	eq("dv", dvW, dvF)
}
