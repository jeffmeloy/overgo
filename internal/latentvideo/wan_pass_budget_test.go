package latentvideo

import (
	"encoding/json"
	"os"
	"testing"

	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

type wanPassBudget struct {
	Workflows []wanWorkflowBudget `json:"workflows"`
}

type wanWorkflowBudget struct {
	Variant     string  `json:"variant"`
	Steps       int     `json:"steps"`
	ComfyColdMs float64 `json:"comfy_cold_ms"`
	ComfyWarmMs float64 `json:"comfy_warm_ms"`
}

// readWanPassBudget reads ComfyUI's recorded pass budget of the official Wan workflows, by variant.
func readWanPassBudget(t testing.TB) map[string]wanWorkflowBudget {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/pass_budget.json")))(t)
	var budget wanPassBudget
	testcheck.NoError(t, json.Unmarshal(raw, &budget))
	byVariant := make(map[string]wanWorkflowBudget, len(budget.Workflows))
	for _, entry := range budget.Workflows {
		byVariant[entry.Variant] = entry
	}
	return byVariant
}

// TestWanPassBudgetCoversOfficialT2VVariants verifies that the ComfyUI pass
// budget fixture names both official T2V variants timed by the Wan workflow
// clock (t2v-33f and t2v-81f) with positive cold/warm budgets and that both
// complete cleanly through the comfy-official preset. It loads no model, so it
// runs with the package's host tests.
func TestWanPassBudgetCoversOfficialT2VVariants(t *testing.T) {
	t.Parallel()
	budgets := readWanPassBudget(t)
	profile := testcheck.Must(declaredProfile())(t)
	for _, tc := range []struct {
		variant string
		frames  int
		steps   int
	}{
		{"t2v-33f", 33, 30},
		{"t2v-81f", 81, 50},
	} {
		budget, ok := budgets[tc.variant]
		if !ok {
			t.Fatalf("pass_budget.json missing %q", tc.variant)
		}
		if budget.Steps != tc.steps || budget.ComfyColdMs <= 0 || budget.ComfyWarmMs <= 0 {
			t.Fatalf("budget[%q] = %+v, want steps=%d with positive cold/warm ms", tc.variant, budget, tc.steps)
		}
		req := testcheck.Must(profile.complete(WanRequest{
			Prompt: "a fox",
			Preset: "comfy-official",
			Frames: tc.frames,
			Steps:  tc.steps,
			Format: mp4Clip,
		}))(t)
		if req.Frames != tc.frames || req.Steps != tc.steps || req.Sampler != WanSamplerComfyUniPC || req.Schedule != sampling.ScheduleSimple {
			t.Fatalf("completed request for %q = %+v", tc.variant, req)
		}
	}
}

// TestWanPassBudgetCoversOfficialConditionedVariants verifies that the ComfyUI
// pass budget fixture names all three published conditioned Wan 2.1 1.3B
// variants (inp-published, control-published, camera-zoom-in) with positive
// cold/warm budgets and that each completes cleanly through its official
// preset. It loads no model, so it runs with the package's host tests.
func TestWanPassBudgetCoversOfficialConditionedVariants(t *testing.T) {
	t.Parallel()
	budgets := readWanPassBudget(t)
	profile := testcheck.Must(declaredProfile())(t)
	for _, tc := range []struct {
		variant string
		preset  string
		width   int
		height  int
		frames  int
		steps   int
	}{
		{"inp-published", OfficialPresetInP, 480, 768, 81, 20},
		{"control-published", OfficialPresetControl, 960, 544, 77, 20},
		{"camera-zoom-in", OfficialPresetCamera, 832, 480, 81, 20},
	} {
		budget, ok := budgets[tc.variant]
		if !ok {
			t.Fatalf("pass_budget.json missing %q", tc.variant)
		}
		if budget.Steps != tc.steps || budget.ComfyColdMs <= 0 || budget.ComfyWarmMs <= 0 {
			t.Fatalf("budget[%q] = %+v, want steps=%d with positive cold/warm ms", tc.variant, budget, tc.steps)
		}
		req := testcheck.Must(profile.complete(WanRequest{
			Prompt: "a lighthouse",
			Preset: tc.preset,
			Format: mp4Clip,
		}))(t)
		if req.Width != tc.width || req.Height != tc.height || req.Frames != tc.frames || req.Steps != tc.steps ||
			req.Sampler != WanSamplerComfyUniPC || req.Schedule != sampling.ScheduleSimple {
			t.Fatalf("completed request for %q (%s) = %+v", tc.variant, tc.preset, req)
		}
	}
}
