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

	loss := func() float64 {
		out := make([]float32, seq*heads*headDim)
		WindowedCausalAttention(out, q, k, v, seq, heads, kvHeads, headDim, window)
		var s float64
		for i := range out {
			s += float64(out[i]) * float64(dOut[i])
		}
		return s
	}

	dq := make([]float32, len(q))
	dk := make([]float32, len(k))
	dv := make([]float32, len(v))
	testcheck.WindowedCausalAttentionBackward(dq, dk, dv, q, k, v, dOut, seq, heads, kvHeads, headDim, window)

	tol := fdTol(fdStep, seq*headDim)

	checkVectorBackwardFD(t, "dq", q, dq, loss, tol)
	checkVectorBackwardFD(t, "dk", k, dk, loss, tol)
	checkVectorBackwardFD(t, "dv", v, dv, loss, tol)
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
