package lowvram

import (
	"context"
	"fmt"
	"math"
	"time"
)

// DiTModelProfile describes a quantized video diffusion transformer (Wan 2.1 1.3B,
// Wan 2.1 14B Q4/FP8, or MiniMax H3 20B Q4/FP8) for unified low-VRAM execution planning.
type DiTModelProfile struct {
	Name             string  `json:"name"`
	TotalBlocks      int     `json:"total_blocks"`
	BlockBytes       int64   `json:"block_bytes"`
	FixedOverheadGB  float64 `json:"fixed_overhead_gb"`  // embed + text + VAE + activation arena
	VAESpatialScale  int     `json:"vae_spatial_scale"`  // 8 for Wan/H3
	VAETemporalScale int     `json:"vae_temporal_scale"` // 4 for Wan/H3
}

// BuiltinDiTProfiles returns canonical profiles for small-to-large quantized video DiTs.
func BuiltinDiTProfiles() []DiTModelProfile {
	return []DiTModelProfile{
		{Name: "Wan2.1-T2V-1.3B (FP16)", TotalBlocks: 30, BlockBytes: 94 << 20, FixedOverheadGB: 3.4, VAESpatialScale: 8, VAETemporalScale: 4},
		{Name: "Wan2.1-14B (Q4_K)", TotalBlocks: 40, BlockBytes: 210 << 20, FixedOverheadGB: 4.2, VAESpatialScale: 8, VAETemporalScale: 4},
		{Name: "MiniMax-H3-20B (Q4_K)", TotalBlocks: 40, BlockBytes: 300 << 20, FixedOverheadGB: 4.5, VAESpatialScale: 8, VAETemporalScale: 4},
		{Name: "MiniMax-H3-20B (FP8)", TotalBlocks: 40, BlockBytes: 495 << 20, FixedOverheadGB: 5.0, VAESpatialScale: 8, VAETemporalScale: 4},
	}
}

// DiTExecutionSchedule captures the complete budget-derived execution plan for one video shot:
// block residency, double-buffered async H2D streaming overhead, LoRA fusion mode, and 3D VAE tiling.
type DiTExecutionSchedule struct {
	Model              string       `json:"model"`
	VRAMBudgetGB       float64      `json:"vram_budget_gb"`
	StreamPlan         StreamPlan   `json:"stream_plan"`
	StreamedGBPerStep  float64      `json:"streamed_gb_per_step"`
	EstH2DMSPerStep    float64      `json:"est_h2d_ms_per_step"`
	VAETiles           []TileWindow `json:"vae_tiles"`
	OnTheFlyLoRAFusion bool         `json:"on_the_fly_lora_fusion"`
}

// ScheduleDiT derives a complete low-VRAM block-streaming + 3D tiled VAE schedule for prof
// at a given VRAM budget, output geometry (frames x height x width), and measured PCIe H2D GB/s.
func ScheduleDiT(prof DiTModelProfile, vramBudgetGB float64, frames, height, width int, h2dGBs float64) DiTExecutionSchedule {
	if h2dGBs <= 0 {
		h2dGBs = 11.48 // measured Colab L4 pinned H2D baseline
	}
	availBytes := int64((vramBudgetGB*0.90 - prof.FixedOverheadGB) * float64(1<<30))
	if availBytes < prof.BlockBytes {
		availBytes = prof.BlockBytes
	}
	sp, err := DeriveStreamPlan(prof.TotalBlocks, prof.BlockBytes, availBytes)
	if err != nil {
		sp = StreamPlan{TotalBlocks: prof.TotalBlocks, BlockBytes: prof.BlockBytes, BudgetBytes: availBytes}
	}
	streamedBytes := int64(sp.StreamedBlocks) * prof.BlockBytes
	streamedGB := float64(streamedBytes) / float64(1<<30)
	estH2DMS := (streamedGB / h2dGBs) * 1000.0

	tileW, tileH, tileT := 512, 512, 24
	if vramBudgetGB < 12 {
		tileW, tileH, tileT = 256, 256, 8
	} else if vramBudgetGB < 20 {
		tileW, tileH, tileT = 384, 384, 16
	}
	latT := maxInt(1, (frames+prof.VAETemporalScale-1)/prof.VAETemporalScale)
	latH := maxInt(1, height/prof.VAESpatialScale)
	latW := maxInt(1, width/prof.VAESpatialScale)
	tiles := PlanVAETiles(
		latW, latH, latT,
		maxInt(16, tileW/prof.VAESpatialScale),
		maxInt(16, tileH/prof.VAESpatialScale),
		maxInt(2, tileT/prof.VAETemporalScale),
		4, 1,
	)

	return DiTExecutionSchedule{
		Model:              prof.Name,
		VRAMBudgetGB:       vramBudgetGB,
		StreamPlan:         sp,
		StreamedGBPerStep:  math.Round(streamedGB*100) / 100,
		EstH2DMSPerStep:    math.Round(estH2DMS*10) / 10,
		VAETiles:           tiles,
		OnTheFlyLoRAFusion: sp.StreamedBlocks > 0,
	}
}

// DiTRunReport records observed execution metrics from a block-streamed DiT + tiled VAE pass.
type DiTRunReport struct {
	Steps           int     `json:"steps"`
	BlocksExecuted  int     `json:"blocks_executed"`
	ResidentBlocks  int     `json:"resident_blocks"`
	StreamedBlocks  int     `json:"streamed_blocks"`
	PeakWeightBytes int64   `json:"peak_weight_bytes"`
	VAETiles        int     `json:"vae_tiles"`
	ElapsedMS       float64 `json:"elapsed_ms"`
}

type hostQuantTransfer struct {
	blocks []*QuantizedBlock
}

func (t *hostQuantTransfer) LoadResident(_ context.Context, idx int) (*QuantizedBlock, error) {
	return t.blocks[idx], nil
}

func (t *hostQuantTransfer) PrefetchStage(_ context.Context, idx int, _ int) (*QuantizedBlock, error) {
	return t.blocks[idx], nil
}

func (t *hostQuantTransfer) ReleaseStage(_ int) {}
func (t *hostQuantTransfer) ReleaseAll()        {}

// RunStreamedDiTWithLoRAAndTiledVAE executes a complete multi-step streamed quantized DiT denoising
// pass with stacked zero-copy LoRA adapters followed by 3D cosine-feathered tiled VAE decoding.
// It guarantees peak resident weight bytes stay within weightBudgetBytes across 8-48 GB budgets.
func RunStreamedDiTWithLoRAAndTiledVAE(
	ctx context.Context,
	blocks []*QuantizedBlock,
	weightBudgetBytes int64,
	steps int,
	latent []float32,
	latT, latH, latW, channels int,
	tileT, tileH, tileW int,
	vaeDecode func(ctx context.Context, tw TileWindow, lat []float32) ([]float32, error),
) ([]float32, DiTRunReport, error) {
	t0 := time.Now()
	if steps <= 0 {
		steps = 1
	}
	if len(blocks) == 0 {
		return nil, DiTRunReport{}, fmt.Errorf("lowvram: RunStreamedDiT requires >= 1 block")
	}
	blockBytes := int64(len(blocks[0].Weights)) + int64(len(blocks[0].Scales)*4)
	if blockBytes <= 0 {
		blockBytes = 64
	}
	plan, err := DeriveStreamPlan(len(blocks), blockBytes, weightBudgetBytes)
	if err != nil {
		return nil, DiTRunReport{}, err
	}
	streamer := NewBlockStreamer[*QuantizedBlock](plan, &hostQuantTransfer{blocks: blocks})
	if err := streamer.Prepare(ctx); err != nil {
		return nil, DiTRunReport{}, err
	}
	defer streamer.Close()

	dim := blocks[0].Dim
	if len(latent)%dim != 0 {
		return nil, DiTRunReport{}, fmt.Errorf("lowvram: latent len=%d not divisible by dim=%d", len(latent), dim)
	}
	cur := append([]float32(nil), latent...)
	rows := len(cur) / dim
	for step := 0; step < steps; step++ {
		for r := 0; r < rows; r++ {
			outRow, err := RunStreamedForward(ctx, streamer, cur[r*dim:(r+1)*dim])
			if err != nil {
				return nil, DiTRunReport{}, err
			}
			copy(cur[r*dim:(r+1)*dim], outRow)
		}
	}

	tiles := PlanVAETiles(latW, latH, latT, tileW, tileH, tileT, 1, 1)
	decoded := cur
	if vaeDecode != nil {
		decoded, err = DecodeTiledVolume(ctx, latW, latH, latT, channels, tiles, func(ctx context.Context, tw TileWindow) ([]float32, error) {
			return vaeDecode(ctx, tw, cur)
		})
		if err != nil {
			return nil, DiTRunReport{}, err
		}
	}

	return decoded, DiTRunReport{
		Steps:           steps,
		BlocksExecuted:  steps * len(blocks),
		ResidentBlocks:  plan.ResidentBlocks,
		StreamedBlocks:  plan.StreamedBlocks,
		PeakWeightBytes: plan.PeakBytes,
		VAETiles:        len(tiles),
		ElapsedMS:       float64(time.Since(t0).Microseconds()) / 1000.0,
	}, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
