//go:build cudatest

package devicemath

import (
	"math/rand"
	"reflect"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/hostmath"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestHybridDecoderLayerForwardDeviceMatchesHost proves the device forward
// (HybridDecoderLayerForwardDevice) reproduces hostmath.HybridDecoderLayerForward's
// layer output for BOTH hybrid mix variants on random weights/input:
// full_attention with a PARTIAL-rope config (RopeDim < HeadDim, exercising the
// serving partial-rope path) and linear_attention (the GDN mix). The device
// output is compared to the host golden `out` to the kernel-parity class.
func TestHybridDecoderLayerForwardDeviceMatchesHost(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()

	// Parity class of the sibling backward test (same configs, same fp32 attention
	// softmax path). The logged per-variant magnitudes show the true tightness:
	// the GDN mix lands ~2e-6; full_attention ~1.5e-4 (dominated by the fp32
	// causal-softmax accumulation, exactly as HybridDecoderLayerBackwardDevice).
	const tol = 1e-3

	t.Run("full_attention", func(t *testing.T) {
		const (
			T     = 7
			H     = 32
			inter = 48
			heads = 4
			kv    = 2
			hd    = 8
			// PARTIAL rope: rotate only the first 4 of 8 head dims.
			ropeDim = 4
			theta   = 10000.0
			eps     = 1e-6
		)
		rng := rand.New(rand.NewSource(7))
		sc := func(n int) []float32 { return randSlice(rng, n) }

		w := hostmath.HybridLayerWeights{
			InputNorm: sc(H), PostNorm: sc(H), IsLinear: false,
			MLP: hostmath.QwenMLPWeights{Gate: sc(inter * H), Up: sc(inter * H), Down: sc(H * inter)},
			Attn: hostmath.AttentionMixWeights{
				Wq: sc(heads * hd * H), Wk: sc(kv * hd * H), Wv: sc(kv * hd * H), Wo: sc(H * heads * hd),
				QNorm: sc(hd), KNorm: sc(hd),
			},
		}
		d := hostmath.HybridLayerDims{Tokens: T, Hidden: H, Inter: inter, Eps: eps,
			Attn: hostmath.AttentionMixDims{Tokens: T, Hidden: H, Heads: heads, KVHeads: kv, HeadDim: hd, RopeDim: ropeDim, RopeTheta: theta, Eps: eps}}
		x := sc(T * H)

		want, _ := hostmath.HybridDecoderLayerForward(x, w, d, nil)
		got, cache, err := HybridDecoderLayerForwardDevice(worker, x, w, d, nil)
		testcheck.NoError(t, err)
		if cache.IsLinear {
			t.Fatal("device cache flagged IsLinear for the attention mix")
		}
		diff := testutil.MaxAbsDiff(got, want)
		if diff > tol {
			t.Errorf("out          max|device-host| %.3e > %.1e", diff, tol)
		} else {
			t.Logf("out          max|device-host| %.3e", diff)
		}
	})

	t.Run("linear_attention", func(t *testing.T) {
		const (
			T     = 7
			H     = 32
			inter = 48
			hk    = 2
			hv    = 2
			hd    = 8
			convK = 3
			eps   = 1e-6
		)
		keyDim, valDim := hk*hd, hv*hd
		rng := rand.New(rand.NewSource(31))
		// small scale keeps the GDN recurrence well-conditioned for parity.
		sc := func(n int) []float32 { return testutil.NormalVector(rng, n, 0.4) }

		gdn := hostmath.GatedDeltaMixWeights{
			Wq: sc(keyDim * H), Wk: sc(keyDim * H), Wv: sc(valDim * H),
			ConvQ: sc(keyDim * convK), ConvK: sc(keyDim * convK), ConvV: sc(valDim * convK),
			ConvBiasQ: sc(keyDim), ConvBiasK: sc(keyDim), ConvBiasV: sc(valDim),
			Wbeta: sc(hv * H), Walpha: sc(hv * H), TimeStep: sc(hv), A: sc(hv),
			Wz: sc(valDim * H), Norm: sc(hd), Wout: sc(H * valDim),
		}
		w := hostmath.HybridLayerWeights{
			InputNorm: sc(H), PostNorm: sc(H), IsLinear: true,
			GDN: gdn,
			MLP: hostmath.QwenMLPWeights{Gate: sc(inter * H), Up: sc(inter * H), Down: sc(H * inter)},
		}
		d := hostmath.HybridLayerDims{Tokens: T, Hidden: H, Inter: inter, Eps: eps,
			GDN: hostmath.GatedDeltaMixDims{Tokens: T, Hidden: H, KeyHeads: hk, ValueHeads: hv, HeadDim: hd, ConvK: convK, OutDim: H, Eps: eps}}
		x := sc(T * H)
		state := sc(hv * hd * hd)

		want, _ := hostmath.HybridDecoderLayerForward(x, w, d, state)
		got, cache, err := HybridDecoderLayerForwardDevice(worker, x, w, d, state)
		testcheck.NoError(t, err)
		if !cache.IsLinear {
			t.Fatal("device cache not flagged IsLinear for the GDN mix")
		}
		diff := testutil.MaxAbsDiff(got, want)
		if diff > tol {
			t.Errorf("out          max|device-host| %.3e > %.1e", diff, tol)
		} else {
			t.Logf("out          max|device-host| %.3e", diff)
		}
	})
}

// HybridDecoderLayerForwardDevice is the device forward of hostmath's qwen3.5
// hybrid decoder layer (hostmath.HybridDecoderLayerForward). It composes the
// same individually parity-verified device ops the backward already uses --
// RMSNormForward, LinearForwardT, SiLUGateForward for the two pre-norms/residuals
// and the SwiGLU MLP, and the mix forward (attentionMixForwardDevice for
// full_attention incl. partial rope, gatedDeltaMixForwardDevice for the GDN
// linear_attention mix) -- wired exactly as the host golden:
//
//	h   = x + Mix(RMSNorm(x, InputNorm))
//	out = h + MLP(RMSNorm(h, PostNorm))
//
// It returns the layer output and the forward cache (HybridLayerDeviceCache) the
// resident-loop backward consumes. state is the GDN input state (nil/ignored for
// attention layers). The recomputed activations match the host cache within the
// ops' fp32 parity, so `out` matches hostmath.HybridDecoderLayerForward to the
// ~1e-4 kernel-parity class.
func HybridDecoderLayerForwardDevice(worker *device.Worker, x []float32, w hostmath.HybridLayerWeights, d hostmath.HybridLayerDims, state []float32) ([]float32, HybridLayerDeviceCache, error) {
	return hybridLayerForwardW(worker, x, hybridHostMatW(w), w, d, state)
}

func verifyHybridCachedBackward(t *testing.T, worker *device.Worker, x []float32, w hostmath.HybridLayerWeights, d hostmath.HybridLayerDims, state, incoming []float32, want hostmath.HybridDecoderLayerGrads) {
	t.Helper()
	_, cache, err := HybridDecoderLayerForwardDevice(worker, x, w, d, state)
	testcheck.NoError(t, err)
	got := testcheck.Must(hybridLayerBackwardCachedW(worker, x, hybridHostMatW(w), w, d, state, incoming, &cache))(t)
	if !reflect.DeepEqual(got, want) {
		t.Fatal("retained and prepared forward gradients differ")
	}
	if !reflect.DeepEqual(cache, HybridLayerDeviceCache{}) {
		t.Fatal("backward retained its consumed cache")
	}
	if _, err := hybridLayerBackwardCachedW(nil, x, hybridHostMatW(w), w, d, state, incoming, &cache); err == nil {
		t.Fatal("consumed cache reused")
	}
}
