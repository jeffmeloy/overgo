package latentvideo

import (
	"context"
	"encoding/json"
	"testing"

	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

// countingBackend is the layout fixture's backend, counting the network passes a trajectory runs.
type countingBackend struct {
	layoutFixtureBackend
	passes int
}

func (b *countingBackend) ForwardHead(ctx context.Context, patch, block, head []float32, branch any) ([]float32, error) {
	b.passes++
	return b.layoutFixtureBackend.ForwardHead(ctx, patch, block, head, branch)
}

// TestARequestRunsTheNamedPresetOfItsProfile holds a clip request to the recipe it names: on 2026-11-08 Wan's profile
// held one recipe, the authors' reference script's shift of 5, and its model card's shift of 8 was a code change. A
// request naming a preset runs its values over the authors' recipe, its own stated value standing, and comes out as
// the request that states them; one naming none runs the authors' recipe; one naming an undeclared preset is refused.
// At guidance 1 a trajectory runs one network pass a step, no unconditioned one.
func TestARequestRunsTheNamedPresetOfItsProfile(t *testing.T) {
	t.Parallel()
	profile := testcheck.Must(declaredProfile())(t)
	named := testcheck.Must(profile.complete(WanRequest{Prompt: "a fox", Preset: "model-card"}))(t)
	reference := testcheck.Must(profile.complete(WanRequest{Prompt: "a fox"}))(t)
	if named.Shift != 8 || reference.Shift != profile.Generation.Shift || named.Steps != reference.Steps || named.GuideScale != reference.GuideScale || named.Preset != "" {
		t.Fatalf("the model card's preset gave %+v against the authors' recipe %+v", named, reference)
	}
	if stated := testcheck.Must(profile.complete(WanRequest{Prompt: "a fox", Preset: "model-card", Shift: 3}))(t); stated.Shift != 3 {
		t.Fatalf("a request's own shift gave way to its preset's: %+v", stated)
	}
	if _, err := profile.complete(WanRequest{Prompt: "a fox", Preset: "nonesuch"}); err == nil {
		t.Fatal("a request ran a preset its profile does not declare")
	}
	program, request := layoutFixture(1, 2, 4)
	for _, guidance := range []struct {
		scale  float64
		passes int
	}{{1, request.Steps}, {1.5, 2 * request.Steps}} {
		backend := &countingBackend{}
		request.GuideScale = guidance.scale
		testcheck.Must(program.DenoiseWithBackend(t.Context(), backend, request))(t)
		if backend.passes != guidance.passes {
			t.Fatalf("at guidance %g a %d-step trajectory ran %d network passes, want %d", guidance.scale, request.Steps, backend.passes, guidance.passes)
		}
	}
}

// TestTheOfficialWanPresetCarriesItsSettings holds the official ComfyUI text-to-video workflow preset
// (wan-t2v-run/served) and validates sampler/schedule binding before execution: naming comfy-official fills 832 by 480,
// 33 frames, 30 steps, shift 8, guidance 6, uni_pc and simple, binds both DenoiseWithBackend and recorded settings from
// one validated config, keeps caller overrides, refuses unknown or mismatched sampler/schedule strings in both form
// validation and DenoiseWithBackend, and exports those exact fields through PresetSettings.
func TestTheOfficialWanPresetCarriesItsSettings(t *testing.T) {
	t.Parallel()
	profile := testcheck.Must(declaredProfile())(t)
	req := WanRequest{Prompt: "a fox", Preset: "comfy-official"}
	testcheck.NoError(t, ValidateWanRequestForm(req))
	if key := testcheck.Must(req.SessionKey())(t); key != "wan:33x480x832" {
		t.Fatalf("comfy-official SessionKey = %q, want wan:33x480x832", key)
	}
	filled := testcheck.Must(profile.complete(req))(t)
	if filled.Frames != 33 || filled.Width != 832 || filled.Height != 480 || filled.Steps != 30 ||
		filled.Shift != 8 || filled.GuideScale != 6 || filled.Sampler != WanSamplerComfyUniPC ||
		filled.Schedule != sampling.ScheduleSimple || filled.Preset != "" {
		t.Fatalf("comfy-official completed to %+v, want 832x480x33 30 steps shift 8 cfg 6 uni_pc simple", filled)
	}
	resolved := testcheck.Must(resolveWanSampling(filled.Sampler, filled.Schedule))(t)
	if !resolved.comfy || resolved.recordedSampler() != "uni_pc / simple" {
		t.Fatalf("resolveWanSampling(comfy-official) = %+v (recorded=%q), want comfy uni_pc / simple", resolved, resolved.recordedSampler())
	}
	defaultSampling := testcheck.Must(resolveWanSampling("", ""))(t)
	if defaultSampling.comfy || defaultSampling.recordedSampler() != WanSamplerFlowUniPC {
		t.Fatalf("resolveWanSampling(default) = %+v (recorded=%q), want authored %q", defaultSampling, defaultSampling.recordedSampler(), WanSamplerFlowUniPC)
	}
	override := testcheck.Must(profile.complete(WanRequest{Prompt: "a fox", Preset: "comfy-official", Steps: 12, Frames: 17}))(t)
	if override.Steps != 12 || override.Frames != 17 || override.Sampler != WanSamplerComfyUniPC ||
		override.Schedule != sampling.ScheduleSimple || override.Shift != 8 {
		t.Fatalf("caller overrides lost under comfy-official: %+v", override)
	}
	for _, bad := range []WanRequest{
		{Prompt: "a fox", Schedule: "simpel"},
		{Prompt: "a fox", Sampler: "euler", Schedule: sampling.ScheduleSimple},
		{Prompt: "a fox", Sampler: WanSamplerComfyUniPC},
		{Prompt: "a fox", Sampler: WanSamplerFlowUniPC, Schedule: sampling.ScheduleSimple},
		{Prompt: "a fox", Preset: "comfy-official", Sampler: "euler"},
	} {
		if err := ValidateWanRequestForm(bad); err == nil {
			t.Errorf("ValidateWanRequestForm unexpectedly admitted invalid sampling %+v", bad)
		}
	}
	// DenoiseWithBackend itself refuses typos and mismatched sampler/schedule before executing.
	var prog DenoiserProgram
	for _, bad := range []DenoiseRequest{
		{Steps: 4, Shift: 8, GuideScale: 6, Schedule: "simpel"},
		{Steps: 4, Shift: 8, GuideScale: 6, Sampler: "euler", Schedule: sampling.ScheduleSimple},
		{Steps: 4, Shift: 8, GuideScale: 6, Sampler: WanSamplerComfyUniPC},
		{Steps: 4, Shift: 8, GuideScale: 6, Sampler: WanSamplerFlowUniPC, Schedule: sampling.ScheduleSimple},
	} {
		if _, err := prog.DenoiseWithBackend(t.Context(), nil, bad); err == nil {
			t.Errorf("DenoiseWithBackend unexpectedly admitted invalid sampling (%q, %q)", bad.Sampler, bad.Schedule)
		}
	}
	settings := testcheck.Must(PresetSettings(t.TempDir()))(t)
	raw, ok := settings["comfy-official"]
	if !ok {
		t.Fatalf("PresetSettings missing comfy-official: %v", settings)
	}
	var exported struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &exported))
	if exported.Frames != 33 || exported.Width != 832 || exported.Height != 480 || exported.Steps != 30 ||
		exported.Shift != 8 || exported.GuideScale != 6 || exported.Sampler != WanSamplerComfyUniPC ||
		exported.Schedule != sampling.ScheduleSimple {
		t.Fatalf("PresetSettings[comfy-official] = %s, want official workflow settings", raw)
	}
}
