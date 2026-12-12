package lowvram

import (
	"context"
	"math"
	"testing"
)

func TestScheduleDiTAcrossModelsAndVRAMTiers(t *testing.T) {
	profs := BuiltinDiTProfiles()
	for _, prof := range profs {
		s8 := ScheduleDiT(prof, 8, 81, 480, 832, 11.48)
		s24 := ScheduleDiT(prof, 24, 81, 720, 1280, 11.48)
		if s8.StreamPlan.TotalBlocks != prof.TotalBlocks || s24.StreamPlan.TotalBlocks != prof.TotalBlocks {
			t.Fatalf("block mismatch for %s", prof.Name)
		}
		if s24.StreamPlan.ResidentBlocks < s8.StreamPlan.ResidentBlocks {
			t.Fatalf("%s: 24GB resident (%d) < 8GB resident (%d)", prof.Name, s24.StreamPlan.ResidentBlocks, s8.StreamPlan.ResidentBlocks)
		}
		if len(s8.VAETiles) == 0 || len(s24.VAETiles) == 0 {
			t.Fatalf("%s: expected non-empty 3D VAE tiles", prof.Name)
		}
	}
}

func TestRunStreamedDiTWithLoRAAndTiledVAEBitExactAcrossBudgets(t *testing.T) {
	const (
		dim      = 8
		nBlks    = 6
		latT     = 4
		latH     = 8
		latW     = 8
		channels = 1
	)
	blocks := make([]*QuantizedBlock, nBlks)
	for b := 0; b < nBlks; b++ {
		w := make([]int8, dim*dim)
		for i := range w {
			w[i] = int8(((b*13 + i*7) % 19) - 9)
		}
		scales := make([]float32, dim)
		for i := range scales {
			scales[i] = 0.015
		}
		var adapters []LowRankAdapter
		if b == 1 || b == 4 {
			a := make([]float32, 2*dim)
			bm := make([]float32, dim*2)
			for i := range a {
				a[i] = 0.05
			}
			for i := range bm {
				bm[i] = 0.04
			}
			adapters = append(adapters, LowRankAdapter{Name: "h3-lora", InDim: dim, OutDim: dim, Rank: 2, Scale: 0.6, A: a, B: bm})
		}
		blocks[b] = &QuantizedBlock{Index: b, Dim: dim, Weights: w, Scales: scales, Adapters: adapters}
	}

	latent := make([]float32, latT*latH*latW*channels)
	for i := range latent {
		latent[i] = float32(math.Sin(float64(i)*0.21)) * 0.5
	}
	vaeOp := func(_ context.Context, tw TileWindow, lat []float32) ([]float32, error) {
		out := make([]float32, tw.TFrames*tw.H*tw.W*channels)
		idx := 0
		for lt := 0; lt < tw.TFrames; lt++ {
			gt := tw.TStart + lt
			for ly := 0; ly < tw.H; ly++ {
				gy := tw.Y + ly
				for lx := 0; lx < tw.W; lx++ {
					gx := tw.X + lx
					v := lat[(gt*latH+gy)*latW+gx]
					out[idx] = v*1.25 + 0.1
					idx++
				}
			}
		}
		return out, nil
	}

	blockBytes := int64(len(blocks[0].Weights) + len(blocks[0].Scales)*4)
	fullOut, fullRep, err := RunStreamedDiTWithLoRAAndTiledVAE(
		context.Background(), blocks, blockBytes*nBlks*2, 2, latent, latT, latH, latW, channels, 2, 4, 4, vaeOp,
	)
	if err != nil {
		t.Fatalf("full resident run: %v", err)
	}
	if fullRep.StreamedBlocks != 0 || fullRep.VAETiles < 4 {
		t.Fatalf("unexpected full resident report: %+v", fullRep)
	}

	streamOut, streamRep, err := RunStreamedDiTWithLoRAAndTiledVAE(
		context.Background(), blocks, blockBytes*2, 2, latent, latT, latH, latW, channels, 2, 4, 4, vaeOp,
	)
	if err != nil {
		t.Fatalf("streamed run: %v", err)
	}
	if streamRep.StreamedBlocks == 0 || streamRep.PeakWeightBytes > blockBytes*2 {
		t.Fatalf("expected active streaming within 2-block budget: %+v", streamRep)
	}
	for i := range fullOut {
		if math.Abs(float64(fullOut[i]-streamOut[i])) > 1e-5 {
			t.Fatalf("bit-exact parity mismatch at %d: full=%v stream=%v", i, fullOut[i], streamOut[i])
		}
	}
}
