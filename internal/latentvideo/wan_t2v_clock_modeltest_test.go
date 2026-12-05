//go:build modeltest

package latentvideo

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/landing"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
	"overgo/internal/workflowclock"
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

func readWanPassBudget(t *testing.T) map[string]wanWorkflowBudget {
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
// complete cleanly through the comfy-official preset.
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

// TestTheOfficialWanT2VWorkflowIsTimedInItsOrder times served Wan 2.1 1.3B
// text-to-video quietly, first (pass-1) and warm (pass-2), at both its official
// ComfyUI settings (t2v-33f: 832x480, 33 frames, 30 steps) and scorecard
// settings (t2v-81f: 832x480, 81 frames, 50 steps) beside ComfyUI's recorded
// pass_budget.json via internal/workflowclock, appending to
// OVERGO_WORKFLOW_RECORD when set.
func TestTheOfficialWanT2VWorkflowIsTimedInItsOrder(t *testing.T) {
	recordPath, repository := os.Getenv(workflowclock.RecordEnv), testcheck.RepoRoot(t)
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(repository, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	releaseHeld, err := ownModelDirectories(nil, wanRoot)
	testcheck.NoError(t, err)
	t.Cleanup(func() { testcheck.NoError(t, releaseHeld()) })
	profile := testcheck.Must(declaredProfile())(t)
	budgets := readWanPassBudget(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")

	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
	posPrompt := "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"
	negPrompt := readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/text_to_video_wan.json"))
	textSpec := TextConditioningSpec{
		EncoderCheckpoint:   umt5Path,
		ProjectionDir:       ditPath,
		SequenceLength:      ditCfg.TextLen,
		RelativeMaxDistance: 128,
		NormEps:             1e-6,
		Card:                true,
	}

	type t2vCase struct {
		variant string
		frames  int
		steps   int
		seed    int64
	}
	cases := []t2vCase{
		{variant: "t2v-33f", frames: 33, steps: 30, seed: 10101},
		{variant: "t2v-81f", frames: 81, steps: 50, seed: 10101},
	}

	var (
		conditioning wanConditioning
		sessions     = map[string]*DenoiserCUDASession{}
		vaeSession   *vaeDecoderCUDASession
	)
	defer func() {
		for _, session := range sessions {
			if session != nil {
				testcheck.NoError(t, session.Close())
			}
		}
		if vaeSession != nil {
			testcheck.NoError(t, vaeSession.Close())
		}
		_ = testcheck.Must(ReleaseCardEncoders(context.WithoutCancel(ctx)))(t)
	}()

	const purpose = "the Wan T2V workflow's timing (wan-t2v-clock)"
	turns := func(work func() error) error {
		return landing.HoldTestTurnEach(purpose, func(inner func() error) error { return landing.HoldLaneTurn(purpose, inner) }, []func() error{work})
	}

	timing, waited, err := workflowclock.MeasureAndAppend(ctx, repository, recordPath, quietmachine.Name, os.Stderr, turns, []string{"pass-1", "pass-2"}, func(recorded string) ([]workflowclock.SectionSpec, error) {
		specs := make([]workflowclock.SectionSpec, 0, len(cases))
		for _, tc := range cases {
			budget, ok := budgets[tc.variant]
			if !ok {
				return nil, fmt.Errorf("pass_budget.json missing variant %q", tc.variant)
			}
			comfyMs := budget.ComfyColdMs
			if recorded == "pass-2" {
				comfyMs = budget.ComfyWarmMs
			}
			recordedWall := time.Duration(math.Round(comfyMs)) * time.Millisecond
			req, err := profile.complete(WanRequest{
				Prompt:         posPrompt,
				NegativePrompt: negPrompt,
				Preset:         "comfy-official",
				Frames:         tc.frames,
				Steps:          tc.steps,
				Format:         mp4Clip,
			})
			if err != nil {
				return nil, err
			}
			specs = append(specs, workflowclock.SectionSpec{
				Name: tc.variant,
				Run: func(staged context.Context) (workflowclock.SectionResult, error) {
					geom, err := ditCfg.CompileLatentGeometry(req.Frames, req.Width, req.Height)
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					promptStage := processmeasure.Stage(staged, "prompt")
					cond, uncond, err := conditioning.contexts(staged, textSpec, req)
					if err != nil {
						promptStage()
						return workflowclock.SectionResult{}, err
					}
					if _, err := ReleaseCardEncoders(staged); err != nil {
						promptStage()
						return workflowclock.SectionResult{}, err
					}
					promptStage()

					loadStage := processmeasure.Stage(staged, "load")
					session := sessions[tc.variant]
					if session == nil {
						weights, err := openDenoiserWeights(ditPath, ditCfg)
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						program, err := compileDenoiserProgram(
							ditCfg, weights, geom,
							DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
							denoiserHistory{}, sampling.NormalizedAttention{},
						)
						if err != nil {
							_ = weights.Close()
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						session, err = NewDenoiserCUDASession(program, 0)
						closeErr := weights.Close()
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						if closeErr != nil {
							_ = session.Close()
							loadStage()
							return workflowclock.SectionResult{}, closeErr
						}
						sessions[tc.variant] = session
					}
					if vaeSession == nil {
						vaeMetas, err := readWanCatalog(vaePath)
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						vaePlan, err := CompileVAEDecoderPlan(vaeMetas)
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						vaeSession, err = NewVAEDecoderCUDASession(vaePath, vaePlan, 0)
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						vaeSession.adoptLibrary(libraryClipValues)
					}
					loadStage()

					initNoise, err := torchrng.CPUNormal(tc.seed, geom.Elements())
					if err != nil {
						return workflowclock.SectionResult{}, err
					}

					beforeStats, err := session.ExecutionStats()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					samplingStage, sampleClock := processmeasure.Stage(staged, "sampling"), processmeasure.NewStopwatch()
					denoiseRes, err := session.Denoise(staged, DenoiseRequest{
						Steps:         req.Steps,
						Shift:         req.Shift,
						GuideScale:    req.GuideScale,
						Sampler:       req.Sampler,
						Schedule:      req.Schedule,
						Guidance:      req.Guidance,
						CondContext:   cond,
						UncondContext: uncond,
						InitialSample: initNoise,
					})
					if err != nil {
						samplingStage()
						return workflowclock.SectionResult{}, err
					}
					sampledNS, err := sampleClock.Elapsed()
					samplingStage()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					if err := session.cuda.ReleaseStageMemory(staged); err != nil {
						return workflowclock.SectionResult{}, err
					}
					afterStats, err := session.ExecutionStats()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					placed := afterStats.HostToDeviceBytes - beforeStats.HostToDeviceBytes

					encoder, err := newServedEncoder(staged, req.Format, req.ClipFinish, profile.SampleFPS, SignedUnitPixels)
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					decodeAndClip := processmeasure.Stage(staged, "decode")
					video, err := writeClip(staged, encoder, func(sink VideoFrameSink) error {
						_, decodeErr := vaeSession.DecodeContext(staged, profile.LatentStats, denoiseRes.Latent, geom.LatentFrames, geom.LatentHeight, geom.LatentWidth, sink)
						return decodeErr
					})
					decodeAndClip()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					if err := vaeSession.releaseWorkspace(staged); err != nil {
						return workflowclock.SectionResult{}, err
					}
					if len(video.Data) == 0 || !media.OpensAsMP4(video.Data) {
						return workflowclock.SectionResult{}, fmt.Errorf("%s (%s) produced invalid MP4 (%d bytes)", tc.variant, recorded, len(video.Data))
					}
					passes := req.Steps
					if req.GuideScale != 1 {
						passes *= 2
					}
					return workflowclock.SectionResult{
						Sampling:    time.Duration(sampledNS),
						Passes:      passes,
						PlacedBytes: placed,
						ComfyWall:   recordedWall,
					}, nil
				},
			})
		}
		return specs, nil
	})
	testcheck.NoError(t, err)
	for run, times := range timing.Runs {
		for _, sec := range times.Sections {
			t.Logf("run %d (%s), %s: %dms (sampling %dms, %d passes), ComfyUI %dms", run+1, times.Recorded, sec.Section, sec.Milliseconds, sec.SamplingMs, sec.Passes, sec.ComfyMs)
		}
		t.Logf("run %d (%s): total %dms on overgo, ComfyUI %dms", run+1, times.Recorded, times.Milliseconds, times.ComfyMs)
	}
	if recordPath != "" {
		t.Logf("the timing waited %v and appended %s to %s", waited.Round(time.Millisecond), timing.Commit, recordPath)
	}
}
