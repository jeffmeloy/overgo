package bookstudio

import (
	"strings"
	"testing"
)

func TestDeriveVRAMPlanScalesAcrossTiers(t *testing.T) {
	tiers := []struct {
		vramGB        float64
		wantStreaming bool
		wantLightVAE  bool
	}{
		{8.0, true, true},
		{12.0, true, true},
		{16.0, true, true},
		{24.0, false, true},  // Colab L4 fits Q4_K resident with tiled LightVAE
		{48.0, false, false}, // Local RTX 4090 D fits FP8/INT8 resident
		{80.0, false, false}, // Colab H100
	}

	var prevFrames int
	for _, tc := range tiers {
		cfg := DefaultConfig()
		cfg.VRAMBudgetGB = tc.vramGB
		cfg.VideoEngine = EngineMiniMaxH3Ref2VA
		plan := DeriveVRAMPlan(cfg)

		if !plan.StageIsolated {
			t.Fatalf("vram=%.0f: expected stage-isolated residency", tc.vramGB)
		}
		if plan.PeakAcrossStagesGB > tc.vramGB {
			t.Fatalf("vram=%.0f: peak %.2f GB exceeds budget", tc.vramGB, plan.PeakAcrossStagesGB)
		}
		var render StageMemoryPlan
		for _, st := range plan.Stages {
			if st.Stage == StageVideoRender {
				render = st
			}
		}
		if render.BlockStreaming != tc.wantStreaming {
			t.Fatalf("vram=%.0f: BlockStreaming=%v, want %v (resident %d/%d)", tc.vramGB, render.BlockStreaming, tc.wantStreaming, render.ResidentBlocks, render.TotalBlocks)
		}
		if render.PreferLightVAE != tc.wantLightVAE {
			t.Fatalf("vram=%.0f: PreferLightVAE=%v, want %v", tc.vramGB, render.PreferLightVAE, tc.wantLightVAE)
		}
		if plan.MaxFramesPerSegment < prevFrames {
			t.Fatalf("vram=%.0f: MaxFramesPerSegment %d regressed below smaller tier %d", tc.vramGB, plan.MaxFramesPerSegment, prevFrames)
		}
		prevFrames = plan.MaxFramesPerSegment
	}
}

func TestValidateAndDecoratePrompt(t *testing.T) {
	prompt, valid, err := ValidateAndDecoratePrompt(EngineMiniMaxH3Ref2VA, "A detective walks through neon rain", []LoRASelection{
		{ID: "camera-motion", Strength: 0.8},
		{ID: "face-swap", Strength: 0.75},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(valid) != 2 {
		t.Fatalf("got %d valid loras, want 2", len(valid))
	}
	if !strings.HasPrefix(prompt, "camera motion, ") {
		t.Fatalf("expected trigger prefix, got %q", prompt)
	}

	// Incompatible graph (natural-face-speech is fl2va-only) must fail clearly.
	if _, _, err := ValidateAndDecoratePrompt(EngineMiniMaxH3Ref2VA, "hi", []LoRASelection{{ID: "natural-face-speech", Strength: 0.7}}); err == nil {
		t.Fatalf("expected error for fl2va-only LoRA on ref2va engine")
	}
}
