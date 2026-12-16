//go:build modeltest

package latentvideo

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
	"overgo/internal/workflowclock"
	"overgo/internal/workflowclock/record"
)

// BenchmarkTheOfficialWanT2VWorkflow times served Wan 2.1 1.3B text-to-video,
// first (pass-1) and warm (pass-2), at both its official ComfyUI settings
// (t2v-33f: 832x480, 33 frames, 30 steps) and scorecard settings (t2v-81f:
// 832x480, 81 frames, 50 steps) beside ComfyUI's recorded pass_budget.json via
// internal/workflowclock: each variant and precision has its own sitting and sessions loaded in
// it. Its output is a time, so no lane runs it (lanes list no benchmark); it
// runs on demand, for the attention campaign's wan-baseline among others,
// timed on the quiet machine and appended to the record
// OVERGO_WORKFLOW_RECORD names (without a record it times at once, beside
// whatever else the machine runs):
//
// Each sitting runs at the workflow's own precision and again with 8-bit attention (wanClockPresets), each as a
// sub-benchmark, and after its fit clip (pass-1, pass-2) draws a held-out clip on ComfyUI's second seed (seed-2).
// Each section records its seed, its preset, its peak device memory, its sampling's steps and the kernels and graphs
// its sampling launched. With OVERGO_LAUNCH_PROFILE=1 it records too the device time of every kernel it launched and
// of intervals containing library calls, and separate host and stream gaps, by operation and phase
// (processmeasure.Launch), at the cost of the graph replays the profile turns off; with OVERGO_ALLOCATION_PROFILE=1,
// the host memory its sampling allocated. So a sitting is timed, profiled and allocation-profiled apart
// (wan-baseline/profile):
//
// Run loop -run-tests -card -wan-clock wall for the eight scorecard sittings.
// Use launches, allocations or profile separately. Profile also records RGB.
// Restrict a turn with -run variant/precision, then repeat to resume.
func BenchmarkTheOfficialWanT2VWorkflow(b *testing.B) {
	repository := testcheck.RepoRoot(b)
	ops := wanClockModule(b, repository)
	roots := testcheck.Must(dataroot.Resolve())(b)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(repository, "internal", "modelrecipe", "wan_official_import.json")))(b)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	profile := testcheck.Must(declaredProfile())(b)
	budgets := readWanPassBudget(b)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")

	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(b)
	posPrompt := "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"
	negPrompt := readWanTemplateNegativePrompt(b, testcheck.FixturePath(b, "fixtures/comfy/wan-official/text_to_video_wan.json"))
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
		// heldOut is the seed of the held-out clip, ComfyUI's seed-2 (cmd/comfy-reference's wanVariants).
		heldOut int64
	}
	cases := []t2vCase{
		{variant: "t2v-33f", frames: 33, steps: 30, seed: 10101, heldOut: 20101},
		{variant: "t2v-81f", frames: 81, steps: 50, seed: 10101, heldOut: 20101},
	}

	sitting := func(b *testing.B, preset string, tc t2vCase) {
		var conditioning wanConditioning
		var session *DenoiserCUDASession
		var vaeSession *vaeDecoderCUDASession
		closeWorkflow := func() error {
			var err error
			if session != nil {
				err = session.Close()
			}
			if vaeSession != nil {
				err = errors.Join(err, vaeSession.Close())
			}
			return err
		}
		timeWanWorkflow(b, wanRoot, tc.variant, closeWorkflow, func(recorded string) ([]workflowclock.SectionSpec, error) {
			budget, ok := budgets[tc.variant]
			if !ok {
				return nil, fmt.Errorf("pass_budget.json missing variant %q", tc.variant)
			}
			recordedWall := wanClockComfyWall(budget, recorded)
			seed := tc.seed
			if recorded == wanClockHeldOut {
				seed = tc.heldOut
			}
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
			return []workflowclock.SectionSpec{{
				Name: tc.variant,
				Run: func(staged context.Context) (workflowclock.SectionResult, error) {
					driver.ResetStagePeakBytes()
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
					if session == nil {
						weights, err := openDenoiserWeights(ditPath, ditCfg)
						if err != nil {
							loadStage()
							return workflowclock.SectionResult{}, err
						}
						program, err := compileDenoiserProgram(
							ditCfg, weights, geom,
							DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage, EightBitAttention: preset == eightBitPreset},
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

					initNoise, err := torchrng.CPUNormal(seed, geom.Elements())
					if err != nil {
						return workflowclock.SectionResult{}, err
					}

					beforeStats, err := session.ExecutionStats()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					allocations := readWanAllocations()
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
					allocated := allocations()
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
						_, decodeErr := vaeSession.DecodeContext(staged, profile.LatentStats, denoiseRes.Latent, geom.LatentFrames, geom.LatentHeight, geom.LatentWidth, wanProfileSink(sink, tc.variant, recorded, preset, seed))
						return decodeErr
					})
					decodeAndClip()
					if err != nil {
						return workflowclock.SectionResult{}, err
					}
					if err := vaeSession.releaseWorkspace(); err != nil {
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
						OpsSHA256:   ops,
						Sampling:    time.Duration(sampledNS),
						Passes:      passes,
						PlacedBytes: placed,
						ComfyWall:   recordedWall,
						Seed:        seed, Preset: preset, PeakDeviceBytes: driver.StagePeakBytes(),
						Steps: req.Steps, KernelLaunches: afterStats.KernelLaunches - beforeStats.KernelLaunches, GraphLaunches: afterStats.GraphLaunches - beforeStats.GraphLaunches,
						AllocatedBytes: allocated.TotalAlloc, AllocatedObjects: allocated.Mallocs,
					}, nil
				},
			}}, nil
		})
	}

	for _, preset := range wanClockPresets {
		for _, tc := range cases {
			b.Run(record.WanPreset(preset)+"/"+tc.variant, func(b *testing.B) {
				for b.Loop() {
					sitting(b, preset, tc)
				}
			})
		}
	}
}

// timeWanWorkflow measures one variant and precision in isolation. Its three
// clips share a session. Close it before releasing the card or publishing.
func timeWanWorkflow(b *testing.B, root, variant string, closeWorkflow func() error,
	sections func(string) ([]workflowclock.SectionSpec, error),
) {
	b.Helper()
	path := os.Getenv(workflowclock.RecordEnv)
	sitting := func(work func() error) error {
		return withWanWorkflow(b, root, func() error {
			return errors.Join(work(), closeWorkflow())
		})
	}
	hold := func(work func() error) error {
		return cudatest.HoldCardTurn("the Wan "+variant+" workflow's timing", func() error { return sitting(work) })
	}
	var timing workflowclock.Timing
	var waited time.Duration
	measure := func() error {
		var err error
		timing, waited, err = workflowclock.MeasureAndAppend(b.Context(), testcheck.RepoRoot(b), path, quietmachine.Current(), os.Stderr, hold, wanClockRuns, sections)
		return err
	}
	if path == "" {
		// Unrecorded runs skip MeasureAndAppend's machine and card holds.
		testcheck.NoError(b, sitting(measure))
	} else {
		testcheck.NoError(b, measure())
	}
	for _, times := range timing.Runs {
		for _, sec := range times.Sections {
			b.Logf("%s, %s: %dms (sampling %dms, %d passes), peak %d B", times.Recorded, sec.Section, sec.Milliseconds, sec.SamplingMs, sec.Passes, sec.PeakDeviceBytes)
		}
	}
	if path != "" {
		b.Logf("the timing waited %v and appended %s to %s", waited.Round(time.Millisecond), timing.Commit, path)
	}
}

// wanClockPresets are the precisions each Wan clock sits once at: the workflow's own and 8-bit attention, so each
// executed attention is profiled at both before either is compared.
var wanClockPresets = []string{"", eightBitPreset}

// wanClockComfyWall is ComfyUI's wall of a workflow's run as its pass budget holds it: cold for pass-1, warm for
// pass-2, and none for the held-out clip, which the budget does not split.
func wanClockComfyWall(budget wanWorkflowBudget, recorded string) time.Duration {
	milliseconds := 0.0
	switch recorded {
	case "pass-1":
		milliseconds = budget.ComfyColdMs
	case "pass-2":
		milliseconds = budget.ComfyWarmMs
	}
	return time.Duration(math.Round(milliseconds)) * time.Millisecond
}

// readWanAllocations begins reading the host memory a Wan clock's sampling allocates, where the sitting profiles its
// allocations (workflowclock.AllocationEnv), and the function it returns reads what was allocated since: the bytes in
// TotalAlloc and the objects in Mallocs. A timed sitting reads none, so its walls carry no read of the heap.
func readWanAllocations() func() runtime.MemStats {
	if os.Getenv(workflowclock.AllocationEnv) != "1" {
		return func() runtime.MemStats { return runtime.MemStats{} }
	}
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	return func() runtime.MemStats {
		var after runtime.MemStats
		runtime.ReadMemStats(&after)
		return runtime.MemStats{TotalAlloc: after.TotalAlloc - before.TotalAlloc, Mallocs: after.Mallocs - before.Mallocs}
	}
}

var wanOps = flag.String("wan-ops", "", "module source revision for a paired Wan sitting")

// wanClockModule installs the selected module before opening any model. Each
// sitting has its own process. An Ampere fallback would time the same module
// twice, so refuse it even when the host has forced that path on an Ada card.
func wanClockModule(b *testing.B, repo string) string {
	if *wanOps == "" {
		return ""
	}
	if os.Getenv(record.RecordEnv) == "" {
		b.Fatal("paired Wan schedules require a recorded clock")
	}
	lib := testcheck.Must(driver.Open())(b)
	testcheck.NoError(b, lib.Init())
	info := testcheck.Must(lib.DeviceInfo(0))(b)
	testcheck.NoError(b, lib.Close())
	if !testcheck.Must(kernel.SupportsSM89(nil))(b) || info.ComputeCapabilityMajor < 8 || info.ComputeCapabilityMajor == 8 && info.ComputeCapabilityMinor < 9 {
		b.Fatal("paired Wan schedules require the compute_89 module")
	}
	original := kernel.OpsF32PTX
	ptx := testcheck.Must(record.WanOps(b.Context(), repo, *wanOps))(b)
	kernel.OpsF32PTX = ptx
	b.Cleanup(func() { kernel.OpsF32PTX = original })
	return artifact.SHA256Hex(ptx)
}
