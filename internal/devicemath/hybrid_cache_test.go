package devicemath

import (
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/hostmath"
)

// HybridDecoderLayerBackwardDevice is the device VJP of hostmath's qwen3.5 hybrid
// decoder layer (hostmath.HybridDecoderLayerForward).
func HybridDecoderLayerBackwardDevice(worker *device.Worker, x []float32, w hostmath.HybridLayerWeights, d hostmath.HybridLayerDims, state, dOut []float32) (hostmath.HybridDecoderLayerGrads, error) {
	return hybridLayerBackwardW(worker, x, hybridHostMatW(w), w, d, state, dOut)
}

func TestHybridBackwardCacheRefusals(t *testing.T) {
	d := hostmath.HybridLayerDims{Tokens: 1, Hidden: 1, Inter: 1}
	one := []float32{1}
	for name, cache := range map[string]*HybridLayerDeviceCache{
		"absent":           nil,
		"empty":            {},
		"wrong-geometry":   {ready: true, dims: hostmath.HybridLayerDims{Tokens: 2}},
		"wrong-mix":        {ready: true, dims: d, IsLinear: true},
		"missing-residual": {ready: true, dims: d},
		"missing-mlp":      {ready: true, dims: d, Xn: one, H: one, Hn: one},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := hybridLayerBackwardCachedW(nil, one, hybridMatW{}, hostmath.HybridLayerWeights{}, d, nil, one, cache); err == nil {
				t.Fatal("invalid cache accepted")
			}
		})
	}
	if _, err := HybridDecoderLayerBackwardDevice(nil, one, hostmath.HybridLayerWeights{}, d, nil, nil); err == nil {
		t.Fatal("malformed incoming gradient accepted")
	}
}
