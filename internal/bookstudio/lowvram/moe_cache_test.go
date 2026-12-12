package lowvram

import (
	"math"
	"testing"
)

func TestMoEExpertCacheParityAndEviction(t *testing.T) {
	// Simulate 4 layers x 32 experts = 128 total experts (e.g. scaled-down Drama 3 qwen35moe).
	const layers, expertsPerLayer, dim = 4, 32, 8
	hostWeights := make([][][]float32, layers)
	for l := 0; l < layers; l++ {
		hostWeights[l] = make([][]float32, expertsPerLayer)
		for e := 0; e < expertsPerLayer; e++ {
			w := make([]float32, dim)
			for i := 0; i < dim; i++ {
				w[i] = float32(l+1)*0.1 + float32(e+1)*0.01 + float32(i)*0.001
			}
			hostWeights[l][e] = w
		}
	}

	var evictedCount int
	// Bound VRAM cache to only 24 slots (< 128 total) to force streaming + LRU eviction.
	cache, err := NewMoEExpertCache(24, func(k ExpertKey) ([]float32, int64, error) {
		cp := make([]float32, dim)
		copy(cp, hostWeights[k.Layer][k.Expert])
		return cp, int64(dim * 4), nil
	}, func(_ ExpertKey, _ []float32) {
		evictedCount++
	})
	if err != nil {
		t.Fatalf("NewMoEExpertCache: %v", err)
	}

	// Simulate Zipfian MoE routing (80% of traffic hits 4 hot experts per layer, 20% hits cold experts).
	input := []float32{1, -0.5, 0.25, 2, -1, 0.5, 0.75, -0.25}
	for step := 0; step < 60; step++ {
		for l := 0; l < layers; l++ {
			routed := []int{step % 4, (step + 1) % 4}
			if step%5 == 0 {
				routed = append(routed, 4+(step+l*7)%(expertsPerLayer-4))
			}
			for _, ex := range routed {
				gotW, _, err := cache.Acquire(ExpertKey{Layer: l, Expert: ex})
				if err != nil {
					t.Fatalf("Acquire: %v", err)
				}
				// Verify bit-exact parity against full-resident host weights.
				refW := hostWeights[l][ex]
				var gotDot, refDot float32
				for i := 0; i < dim; i++ {
					gotDot += gotW[i] * input[i]
					refDot += refW[i] * input[i]
				}
				if math.Abs(float64(gotDot-refDot)) > 1e-6 {
					t.Fatalf("parity mismatch L%d E%d: got=%v ref=%v", l, ex, gotDot, refDot)
				}
			}
		}
	}

	st := cache.Stats()
	if st.OccupiedSlots != 24 || st.Evictions == 0 || evictedCount == 0 {
		t.Fatalf("expected active LRU eviction at capacity 24: stats=%+v evicted=%d", st, evictedCount)
	}
	if st.HitRate < 0.70 {
		t.Fatalf("expected Zipfian hit rate >= 0.70, got %.2f (%+v)", st.HitRate, st)
	}
	cache.ReleaseAll()
	if cache.Stats().OccupiedSlots != 0 {
		t.Fatalf("expected empty cache after ReleaseAll")
	}
}

func TestDeriveMoEScalingPlanDrama3Tiers(t *testing.T) {
	// Drama 3 2bpw-k192: 40 layers x 192 experts = 7680 experts, ~1.05 MiB each, ~3.5 GB fixed (shared+attn+mmproj).
	p8 := DeriveMoEScalingPlan(8, 3.5, 40, 192, 1.05, 11.48)
	p16 := DeriveMoEScalingPlan(16, 3.5, 40, 192, 1.05, 11.48)
	p24 := DeriveMoEScalingPlan(24, 3.5, 40, 192, 1.05, 11.48)

	if p8.FullyResident || p8.ResidentExpertSlots < 3000 {
		t.Fatalf("expected 8GB tier to stream with ~3500 cached experts, got %+v", p8)
	}
	if !p16.FullyResident || !p24.FullyResident {
		t.Fatalf("expected 16GB and 24GB tiers to hold all 7680 2bpw experts resident: p16=%+v p24=%+v", p16, p24)
	}
	if p8.EstimatedMissMS <= 0 || p8.EstimatedMissMS > 0.25 {
		t.Fatalf("expected sub-0.25ms per expert transfer at 11.48 GB/s, got %.4f ms", p8.EstimatedMissMS)
	}
}
