package bookstudio

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"

	"overgo/internal/bookstudio/drama3"
)

// StageMemoryPlan describes the derived execution strategy for one stage under a VRAM budget.
type StageMemoryPlan struct {
	Stage             Stage   `json:"stage"`
	ModelClass        string  `json:"model_class"`
	Quantization      string  `json:"quantization"`
	EstimatedModelGB  float64 `json:"estimated_model_gb"`
	ActivationArenaGB float64 `json:"activation_arena_gb"`
	LoRAOverheadGB    float64 `json:"lora_overhead_gb"`
	TotalBlocks       int     `json:"total_blocks,omitempty"`
	ResidentBlocks    int     `json:"resident_blocks,omitempty"`
	BlockStreaming    bool    `json:"block_streaming"`
	AsyncPrefetch     bool    `json:"async_prefetch"`
	VAETileWidth      int     `json:"vae_tile_width,omitempty"`
	VAETileHeight     int     `json:"vae_tile_height,omitempty"`
	VAETemporalTile   int     `json:"vae_temporal_tile,omitempty"`
	PreferLightVAE    bool    `json:"prefer_light_vae,omitempty"`
	PeakVRAMGB        float64 `json:"peak_vram_gb"`
	Notes             string  `json:"notes"`
}

// VRAMPlan is derived strictly from the available GPU VRAM, host RAM, resolution, and engine.
type VRAMPlan struct {
	BudgetVRAMGB        float64           `json:"budget_vram_gb"`
	HostRAMGB           float64           `json:"host_ram_gb"`
	ComputeCap          string            `json:"compute_cap"`
	TierLabel           string            `json:"tier_label"`
	StageIsolated       bool              `json:"stage_isolated"`
	MaxFramesPerSegment int               `json:"max_frames_per_segment"`
	ContinuationOverlap int               `json:"continuation_overlap_frames"`
	MaxConcurrentLoRAs  int               `json:"max_concurrent_loras"`
	OnTheFlyLoRAFusion  bool              `json:"on_the_fly_lora_fusion"`
	RecommendedSteps    int               `json:"recommended_steps"`
	PeakAcrossStagesGB  float64           `json:"peak_across_stages_gb"`
	Stages              []StageMemoryPlan `json:"stages"`
	Warnings            []string          `json:"warnings,omitempty"`
}

// GPUProbe captures detected local CUDA hardware via nvidia-smi when present.
type GPUProbe struct {
	Available  bool    `json:"available"`
	Name       string  `json:"name,omitempty"`
	TotalGB    float64 `json:"total_gb,omitempty"`
	FreeGB     float64 `json:"free_gb,omitempty"`
	ComputeCap string  `json:"compute_cap,omitempty"`
}

// ProbeLocalGPU queries nvidia-smi if available; returns Available=false on CPU-only machines.
func ProbeLocalGPU() GPUProbe {
	smiPath, err := LookTool("nvidia-smi")
	if err != nil {
		return GPUProbe{}
	}
	out, err := runToolStdout(context.Background(), smiPath, "--query-gpu=name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits")
	if err != nil {
		return GPUProbe{}
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(out)), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 4 {
		return GPUProbe{}
	}
	totalMiB, err1 := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
	freeMiB, err2 := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
	if err1 != nil || err2 != nil {
		return GPUProbe{}
	}
	return GPUProbe{
		Available:  true,
		Name:       strings.TrimSpace(parts[0]),
		TotalGB:    round2(totalMiB / 1024.0),
		FreeGB:     round2(freeMiB / 1024.0),
		ComputeCap: strings.TrimSpace(parts[3]),
	}
}

// DeriveVRAMPlan computes exact residency, quantization, streaming, VAE tile sizes,
// and continuation segment lengths from the configured VRAM budget and video engine.
func DeriveVRAMPlan(cfg ProjectConfig) VRAMPlan {
	vram := cfg.VRAMBudgetGB
	if vram <= 0 {
		vram = 24.0
	}
	hostRAM := cfg.HostRAMGB
	if hostRAM <= 0 {
		hostRAM = 32.0
	}
	width := cfg.Width
	if width <= 0 {
		width = 1280
	}
	height := cfg.Height
	if height <= 0 {
		height = 720
	}
	fps := cfg.FPS
	if fps <= 0 {
		fps = 24
	}

	// Reserve OS/CUDA context + safety margin (10%, minimum 1.2 GB).
	usable := math.Max(4.0, vram-math.Max(1.2, vram*0.10))

	plan := VRAMPlan{
		BudgetVRAMGB:       round2(vram),
		HostRAMGB:          round2(hostRAM),
		ComputeCap:         cfg.ComputeCap,
		TierLabel:          tierLabel(vram),
		StageIsolated:      true,
		MaxConcurrentLoRAs: 3,
		OnTheFlyLoRAFusion: vram < 40.0,
		RecommendedSteps:   24,
	}
	if cfg.UseSpeedLoRA {
		plan.RecommendedSteps = 6
	}
	if cfg.VideoSteps > 0 {
		plan.RecommendedSteps = cfg.VideoSteps
	}

	// Resolution scaling factor relative to 720p (1280x720 = 921,600 px).
	pixelRatio := float64(width*height) / (1280.0 * 720.0)
	if pixelRatio < 0.25 {
		pixelRatio = 0.25
	}

	isH3 := cfg.VideoEngine == EngineMiniMaxH3FL2VA || cfg.VideoEngine == EngineMiniMaxH3Ref2VA

	// Max frames per diffusion pass derived from usable VRAM and resolution.
	// MiniMax H3's native trained temporal range is 124-362 frames (~5.2-15.08s @ 24 fps),
	// and BlockSparseAttention + MiniMaxH3LowVRAM + MiniMaxH3ContextWindows scale cleanly to 15-22s.
	switch {
	case usable >= 40:
		if isH3 && cfg.UseSparseAttention {
			plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*16)/math.Sqrt(pixelRatio))), fps*8, fps*22)
		} else {
			plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*10)/math.Sqrt(pixelRatio))), fps*4, fps*15)
		}
	case usable >= 20: // Colab L4 24 GB (~21.6 GB usable)
		if isH3 && cfg.UseSparseAttention {
			// BlockSparseAttention + MiniMaxH3LowVRAM supports MiniMax H3's full 15s (362f = 17*21+5) native window on 24 GB L4.
			plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*15)/math.Sqrt(pixelRatio))), fps*8, 362)
		} else {
			plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*5)/math.Sqrt(pixelRatio))), fps*3, fps*8)
		}
	case usable >= 13: // 16 GB consumer card
		plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*4)/math.Sqrt(pixelRatio))), fps*2, fps*5)
	default: // 8-12 GB consumer card
		plan.MaxFramesPerSegment = clampInt(int(math.Round(float64(fps*3)/math.Sqrt(pixelRatio))), fps*2, fps*4)
	}

	if isH3 {
		// Seed each continuous_latent shot's latent prefix from the last half (default 50%)
		// of the previous clip, snapped onto H3's 17*k + 5 temporal latent grid (e.g. 175f = 7.29s on a 362f clip).
		ratio := cfg.ContinuationOverlapRatio
		if ratio <= 0 {
			ratio = 0.50
		}
		plan.ContinuationOverlap = DeriveHalfClipOverlapFrames(plan.MaxFramesPerSegment, ratio, plan.MaxFramesPerSegment/2)
	} else {
		plan.ContinuationOverlap = 9
	}

	// LoRA runtime overhead: on-the-fly low-rank application keeps memory tiny (~0.25 GB/LoRA).
	loraCount := len(cfg.LoRAs)
	if cfg.UseSpeedLoRA && isH3 {
		loraCount++
	}
	loraGB := round2(float64(loraCount) * 0.22)
	if !plan.OnTheFlyLoRAFusion {
		loraGB = round2(float64(loraCount) * 0.35)
	}

	// 1. LLM Screen Plan stage (Qwen4-35B-A3B Q8_0 w/ host-mapped Engram + LRU MoE expert cache, or fallback LLM)
	llmModel := nonEmpty(cfg.LLMModel, "Qwen4-35B-A3B-Q8_0")
	llmQuant, llmGB := selectLLMQuant(usable)
	llmPlan := StageMemoryPlan{
		Stage:             StageScreenPlan,
		ModelClass:        llmModel,
		Quantization:      llmQuant,
		EstimatedModelGB:  llmGB,
		ActivationArenaGB: round2(math.Min(3.5, usable*0.18)),
		PeakVRAMGB:        round2(math.Min(usable, llmGB+math.Min(3.5, usable*0.18))),
		Notes:             "Unloaded completely after screen plan JSON is persisted.",
	}
	if strings.Contains(strings.ToLower(llmModel), "qwen4") {
		// Pinned Qwen4-35B-A3B Q8_0 (~37 GB split Q8_0 + mmproj-BF16):
		// Fully resident on 48/80 GB cards; on 8-24 GB cards, Engram per_layer_token_embd stays
		// host-mapped and routed experts stream via LRU cache while DeltaNet/shared layers stay resident.
		const q4TotalGB = 37.2
		if usable >= q4TotalGB+3.0 {
			llmPlan.Quantization = "Q8_0 + BF16 mmproj (resident)"
			llmPlan.EstimatedModelGB = q4TotalGB
			llmPlan.ActivationArenaGB = 3.0
			llmPlan.PeakVRAMGB = round2(q4TotalGB + 3.0)
			llmPlan.Notes = "Qwen4-35B-A3B Q8_0 + BF16 vision projector fits fully resident; also handles VLM QA with 0 extra swaps."
		} else {
			residentExperts := int(math.Max(12, math.Min(40, math.Floor((usable-4.5)/0.42))))
			llmPlan.Quantization = "Q8_0 (host Engram + LRU MoE)"
			llmPlan.EstimatedModelGB = q4TotalGB
			llmPlan.TotalBlocks = 40
			llmPlan.ResidentBlocks = residentExperts
			llmPlan.BlockStreaming = true
			llmPlan.AsyncPrefetch = true
			llmPlan.ActivationArenaGB = round2(math.Min(2.4, usable*0.14))
			llmPlan.PeakVRAMGB = round2(math.Min(usable, usable*0.92))
			llmPlan.Notes = "Host-maps Engram table (per_layer_token_embd) in system RAM and caches hot Q8_0 MoE experts in VRAM (matches overgo plan qwen4-serving/residency)."
		}
	}

	// 2. Character/Location Asset stage (MOSS/Krea + VLM consistency check, run sequentially)
	imgQuant, imgGB := selectImageQuant(usable)
	assetPlan := StageMemoryPlan{
		Stage:             StageAssets,
		ModelClass:        fmt.Sprintf("%s -> %s (VLM QA)", nonEmpty(cfg.ImageModel, "MOSS-Image-SFT"), nonEmpty(cfg.VLMModel, "Qwen4-35B-A3B-Q8_0")),
		Quantization:      imgQuant,
		EstimatedModelGB:  imgGB,
		ActivationArenaGB: round2(1.4 * math.Sqrt(pixelRatio)),
		PeakVRAMGB:        round2(math.Min(usable, imgGB+1.4*math.Sqrt(pixelRatio))),
		Notes:             "Batch all character/location cards first, release VRAM, then run VLM consistency scoring.",
	}

	// 3. Audio / Dialog stage (Drama 3 quantized GGUF or pocket-tts + ASR duration/WER verification)
	audioPlan := StageMemoryPlan{
		Stage:             StageAudio,
		ModelClass:        fmt.Sprintf("%s + %s", nonEmpty(cfg.TTSModel, "pocket-tts"), nonEmpty(cfg.ASRModel, "nemotron-asr")),
		Quantization:      "FP16/BF16",
		EstimatedModelGB:  1.6,
		ActivationArenaGB: 0.6,
		PeakVRAMGB:        2.2,
		Notes:             "Fits fully resident even on 8 GB cards; measured speech duration sets exact video shot length.",
	}
	if strings.Contains(strings.ToLower(cfg.TTSModel), "drama") {
		dp := drama3.SelectQuantProfile(vram)
		audioPlan = StageMemoryPlan{
			Stage:             StageAudio,
			ModelClass:        fmt.Sprintf("Drama-3 (%s + %s)", dp.BackboneFile, dp.MMProjFile),
			Quantization:      dp.Name,
			EstimatedModelGB:  dp.TotalWeightGB,
			ActivationArenaGB: round2(dp.EstimatedPeakGB - dp.TotalWeightGB),
			TotalBlocks:       40,
			ResidentBlocks:    40,
			BlockStreaming:    dp.StreamExperts,
			AsyncPrefetch:     dp.StreamExperts,
			PeakVRAMGB:        dp.EstimatedPeakGB,
			Notes:             dp.RecommendedReason,
		}
		if dp.StreamExperts {
			audioPlan.ResidentBlocks = 16
		}
	}

	// 4. Video Render stage (H3 20B pruned DiT or Wan 2.1 1.3B)
	renderPlan := deriveVideoRenderPlan(cfg, usable, hostRAM, pixelRatio, loraGB, isH3)
	if renderPlan.BlockStreaming && hostRAM < renderPlan.EstimatedModelGB+8.0 {
		plan.Warnings = append(plan.Warnings, fmt.Sprintf("Host RAM (%.0f GB) is tight for streaming %.1f GB model; keep only one DiT variant loaded.", hostRAM, renderPlan.EstimatedModelGB))
	}
	if isH3 && cfg.ComputeCap == "8.9" {
		plan.Warnings = append(plan.Warnings, "Ada sm_89 (L4/4090) runs native FP8/Q4/Q6 + SageAttention2 rather than Blackwell nvfp4_awq/convrot tensor instructions.")
	}

	// 5. Controlling-Model Output-Video Consistency Review stage (Qwen4-35B-A3B Q8_0 multimodal VLM)
	reviewModel := nonEmpty(cfg.VLMModel, nonEmpty(cfg.LLMModel, "Qwen4-35B-A3B-Q8_0"))
	reviewPlan := StageMemoryPlan{
		Stage:             StageVideoReview,
		ModelClass:        reviewModel + " (Multimodal Consistency Review)",
		Quantization:      llmPlan.Quantization,
		EstimatedModelGB:  llmPlan.EstimatedModelGB,
		ActivationArenaGB: llmPlan.ActivationArenaGB,
		TotalBlocks:       llmPlan.TotalBlocks,
		ResidentBlocks:    llmPlan.ResidentBlocks,
		BlockStreaming:    llmPlan.BlockStreaming,
		AsyncPrefetch:     llmPlan.AsyncPrefetch,
		PeakVRAMGB:        llmPlan.PeakVRAMGB,
		Notes:             "Compares rendered shot keyframes + last frames against canonical character cards, location card, and screenplay beat; emits targeted edit instructions for flagged clips.",
	}
	if !strings.Contains(strings.ToLower(reviewModel), "qwen4") {
		rq, rgb := selectLLMQuant(usable)
		reviewPlan.Quantization = rq
		reviewPlan.EstimatedModelGB = rgb
		reviewPlan.TotalBlocks = 0
		reviewPlan.ResidentBlocks = 0
		reviewPlan.BlockStreaming = false
		reviewPlan.AsyncPrefetch = false
		reviewPlan.ActivationArenaGB = round2(math.Min(3.0, usable*0.18))
		reviewPlan.PeakVRAMGB = round2(math.Min(usable, rgb+reviewPlan.ActivationArenaGB))
	}

	// 6. Video Edit / Correction stage (LiveEdit or H3 Ref2VA face/character swap + controlling-model re-verify)
	editGB := 3.4
	editQuant := "BF16/FP8"
	editBlocks, editResident := 30, 30
	editStream := false
	if isH3 && cfg.EditModel == "" {
		editGB = renderPlan.EstimatedModelGB
		editQuant = renderPlan.Quantization
		editBlocks = renderPlan.TotalBlocks
		editResident = renderPlan.ResidentBlocks
		editStream = renderPlan.BlockStreaming
	} else if usable < 10 {
		editQuant = "Q6_K/INT8"
		editGB = 2.4
	}
	editPlan := StageMemoryPlan{
		Stage:             StageVideoEdit,
		ModelClass:        nonEmpty(cfg.EditModel, "LiveEdit"),
		Quantization:      editQuant,
		EstimatedModelGB:  editGB,
		ActivationArenaGB: round2(1.8 * math.Sqrt(pixelRatio)),
		LoRAOverheadGB:    loraGB,
		TotalBlocks:       editBlocks,
		ResidentBlocks:    editResident,
		BlockStreaming:    editStream,
		AsyncPrefetch:     editStream,
		PeakVRAMGB:        round2(math.Min(usable, editGB+1.8*math.Sqrt(pixelRatio)+loraGB)),
		Notes:             "Applies controlling-model edit instructions to flagged shots, then re-verifies edited clips with one batched VLM pass.",
	}

	// 7. Composite / Merge stage (CPU FFmpeg + NVENC)
	compPlan := StageMemoryPlan{
		Stage:             StageComposite,
		ModelClass:        "FFmpeg + NVENC",
		Quantization:      "YUV420P / H.264-HEVC",
		EstimatedModelGB:  0.4,
		ActivationArenaGB: 0.5,
		PeakVRAMGB:        0.9,
		Notes:             "Timeline stitch, audio ducking/mux, and optional subtitle burn-in.",
	}

	// 8. Upscale stage (tiled spatial/temporal decode + upscale)
	tileW, tileH, tempTile, lightVAE := deriveVAETiling(usable, width, height)
	upArena := round2(math.Min(usable*0.45, 1.5*float64(maxInt(1, cfg.UpscaleScale))*math.Sqrt(pixelRatio)))
	upscalePlan := StageMemoryPlan{
		Stage:             StageUpscale,
		ModelClass:        fmt.Sprintf("%dx Spatial Upscaler + Tiled VAE", maxInt(1, cfg.UpscaleScale)),
		Quantization:      "FP16",
		EstimatedModelGB:  1.2,
		ActivationArenaGB: upArena,
		VAETileWidth:      tileW,
		VAETileHeight:     tileH,
		VAETemporalTile:   tempTile,
		PreferLightVAE:    lightVAE,
		PeakVRAMGB:        round2(math.Min(usable, 1.2+upArena)),
		Notes:             "Runs once on approved clips/final edit with tiled spatial+temporal windows.",
	}

	plan.Stages = []StageMemoryPlan{llmPlan, assetPlan, audioPlan, renderPlan, reviewPlan, editPlan, compPlan, upscalePlan}
	for _, s := range plan.Stages {
		if s.PeakVRAMGB > plan.PeakAcrossStagesGB {
			plan.PeakAcrossStagesGB = s.PeakVRAMGB
		}
	}
	return plan
}

func deriveVideoRenderPlan(cfg ProjectConfig, usable, hostRAM, pixelRatio, loraGB float64, isH3 bool) StageMemoryPlan {
	tileW, tileH, tempTile, lightVAE := deriveVAETiling(usable, cfg.Width, cfg.Height)
	if !isH3 {
		// Wan 2.1 1.3B DiT (~2.7 GB BF16, ~1.5 GB FP8/INT8) + T5 encoder unloaded beforehand
		quant := "BF16/FP8 (sm_89)"
		modelGB := 2.8
		if usable < 10 {
			quant = "Q6_K/INT8"
			modelGB = 1.7
		}
		arena := round2(2.6 * math.Sqrt(pixelRatio))
		peak := round2(math.Min(usable, modelGB+arena+loraGB))
		return StageMemoryPlan{
			Stage:             StageVideoRender,
			ModelClass:        "Wan 2.1 1.3B (T2V/InP/Control/Camera)",
			Quantization:      quant,
			EstimatedModelGB:  modelGB,
			ActivationArenaGB: arena,
			LoRAOverheadGB:    loraGB,
			TotalBlocks:       30,
			ResidentBlocks:    30,
			BlockStreaming:    false,
			AsyncPrefetch:     false,
			VAETileWidth:      tileW,
			VAETileHeight:     tileH,
			VAETemporalTile:   tempTile,
			PreferLightVAE:    lightVAE,
			PeakVRAMGB:        peak,
			Notes:             "Fully resident on 8 GB+ GPUs; T5/conditioning unloaded before DiT, DiT unloaded before VAE.",
		}
	}

	// MiniMax H3 pruned 20B DiT (40 transformer blocks).
	// Weight sizes: BF16 ~40 GB, FP8/INT8 ~21 GB, Q6_K ~16.5 GB, Q4_K ~11.8 GB.
	const totalBlocks = 40
	var quant string
	var modelGB float64
	switch {
	case usable >= 44: // 48 GB 4090 D / 80 GB H100
		quant = "FP8/INT8 (fully resident)"
		modelGB = 21.0
	case usable >= 20: // 24 GB Colab L4
		quant = "Q4_K (resident on L4 sm_89)"
		modelGB = 12.2
	case usable >= 13: // 16 GB consumer GPU
		quant = "Q4_K block-streamed"
		modelGB = 11.8
	default: // 8-12 GB consumer GPU
		quant = "IQ4_XS / Q4_K aggressive stream"
		modelGB = 10.6
	}

	// Activation arena scales with resolution and segment length.
	arena := round2(math.Max(2.2, math.Min(6.5, 3.2*math.Sqrt(pixelRatio))))
	availableForWeights := usable - arena - loraGB - 0.8 // 0.8 GB double-buffer prefetch staging
	if availableForWeights < 2.0 {
		availableForWeights = 2.0
	}

	perBlockGB := modelGB / float64(totalBlocks)
	resident := int(math.Floor(availableForWeights / perBlockGB))
	streaming := false
	if resident >= totalBlocks {
		resident = totalBlocks
	} else {
		streaming = true
		if resident < 4 {
			resident = 4
		}
	}

	residentGB := float64(resident) * perBlockGB
	peak := round2(math.Min(usable, residentGB+arena+loraGB+boolFloat(streaming, 0.8)))
	notes := fmt.Sprintf("H3-Encoder (Qwen3-VL-32B) runs & unloads first; %d/%d DiT blocks resident", resident, totalBlocks)
	if streaming {
		notes += " with double-buffered async PCIe prefetch; DiT unloads before LightVAE/AudioVAE decode."
	} else {
		notes += " (zero host streaming); DiT unloads before VisualVAE + AudioVAE decode."
	}

	return StageMemoryPlan{
		Stage:             StageVideoRender,
		ModelClass:        fmt.Sprintf("MiniMax H3 20B Pruned (%s)", cfg.VideoEngine),
		Quantization:      quant,
		EstimatedModelGB:  modelGB,
		ActivationArenaGB: arena,
		LoRAOverheadGB:    loraGB,
		TotalBlocks:       totalBlocks,
		ResidentBlocks:    resident,
		BlockStreaming:    streaming,
		AsyncPrefetch:     streaming && hostRAM >= modelGB+6.0,
		VAETileWidth:      tileW,
		VAETileHeight:     tileH,
		VAETemporalTile:   tempTile,
		PreferLightVAE:    lightVAE,
		PeakVRAMGB:        peak,
		Notes:             notes,
	}
}

func selectLLMQuant(usable float64) (string, float64) {
	switch {
	case usable >= 36:
		return "Q8_0 / FP8", 18.0
	case usable >= 18:
		return "Q4_K_M", 11.5
	case usable >= 11:
		return "Q4_K_M (small/MoE)", 7.5
	default:
		return "Q4_K_M (4B-9B)", 4.8
	}
}

func selectImageQuant(usable float64) (string, float64) {
	switch {
	case usable >= 28:
		return "BF16 / FP8", 14.0
	case usable >= 18:
		return "INT8 / FP8", 9.5
	case usable >= 11:
		return "Q4/INT8 streamed", 7.2
	default:
		return "Q4 streamed", 5.2
	}
}

func deriveVAETiling(usable float64, width, height int) (tileW, tileH, tempTile int, lightVAE bool) {
	switch {
	case usable >= 36:
		return width, height, 64, false
	case usable >= 20: // 24 GB L4
		return minInt(width, 640), minInt(height, 480), 32, true
	case usable >= 13: // 16 GB
		return minInt(width, 512), minInt(height, 384), 24, true
	default: // 8-12 GB
		return minInt(width, 384), minInt(height, 256), 16, true
	}
}

func tierLabel(vram float64) string {
	switch {
	case vram >= 70:
		return "H100 / 80 GB (Full Resident)"
	case vram >= 40:
		return "4090 D / 48 GB (High Resident)"
	case vram >= 20:
		return "Colab L4 / 24 GB (Stage-Isolated + Q4/Stream)"
	case vram >= 14:
		return "Consumer 16 GB (Block-Streamed + Tiled VAE)"
	default:
		return "Low-VRAM 8-12 GB (Aggressive Stream + Compact Tiles)"
	}
}

func round2(v float64) float64   { return math.Round(v*100) / 100 }
func clampInt(v, lo, hi int) int { return maxInt(lo, minInt(hi, v)) }
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func boolFloat(cond bool, v float64) float64 {
	if cond {
		return v
	}
	return 0
}
func nonEmpty(s, fallback string) string {
	if strings.TrimSpace(s) == "" {
		return fallback
	}
	return s
}
