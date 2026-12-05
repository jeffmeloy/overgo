//go:build modeltest

package latentvideo

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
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
	"overgo/internal/vitencoder"
	"overgo/internal/workflowclock"
)

// TestWanPassBudgetCoversOfficialConditionedVariants verifies that the ComfyUI
// pass budget fixture names all three published conditioned Wan 2.1 1.3B
// variants (inp-published, control-published, camera-zoom-in) with positive
// cold/warm budgets and that each completes cleanly through its official preset.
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

// TestTheOfficialWanConditionedWorkflowsAreTimedInOneSitting times served
// Wan 2.1 Fun 1.3B InP (inp-published), Control (control-published), and
// Camera (camera-zoom-in) quietly in one sitting, first (pass-1) and warm
// (pass-2) per workflow (releasing each workflow's GPU sessions before loading
// the next, matching ModelSessionDirector's single-resident-runtime budget),
// breaking out load, prompt, CLIP vision, conditioning, sampling, decode, and
// clip write beside ComfyUI's pass_budget.json via internal/workflowclock, and
// appending to OVERGO_WORKFLOW_RECORD when set.
func TestTheOfficialWanConditionedWorkflowsAreTimedInOneSitting(t *testing.T) {
	recordPath, repository := os.Getenv(workflowclock.RecordEnv), testcheck.RepoRoot(t)
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(repository, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	releaseHeld := testcheck.Must(ownModelDirectories(nil, wanRoot))(t)
	t.Cleanup(func() { testcheck.NoError(t, releaseHeld()) })
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")
	profile := testcheck.Must(declaredProfile())(t)
	budgets := readWanPassBudget(t)

	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	vaePath := filepath.Join(wanRoot, "vae", "wan_2.1_vae.safetensors")
	clipvPath := filepath.Join(wanRoot, "clip_vision", "clip_vision_h.safetensors")

	var recCtrl wanRecordingReceipt
	rawRec := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/recordings/pass-1/control-published.json")))(t)
	testcheck.NoError(t, json.Unmarshal(rawRec, &recCtrl))
	var cannyFrames []image.Image
	for _, f := range recCtrl.Files {
		if f.Node == "overgo-save-canny" {
			cannyFrames = append(cannyFrames, loadPNGImage(t, filepath.Join(refRoot, "pass-1", "control-published", f.Name)))
		}
	}
	if len(cannyFrames) != 77 {
		t.Fatalf("expected 77 recorded canny frames, got %d", len(cannyFrames))
	}

	type conditionedCase struct {
		variant       string
		preset        string
		mode          WanConditioningMode
		ditPath       string
		posPrompt     string
		negPrompt     string
		startPNG      []byte
		startImg      image.Image
		endImg        image.Image
		controlFrames []image.Image
		cameraMove    string
		cameraSpeed   float64
		seed          int64
	}
	cases := []conditionedCase{
		{
			variant:   "inp-published",
			preset:    OfficialPresetInP,
			mode:      WanConditioningInP,
			ditPath:   filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_inp_1.3B_bf16.safetensors"),
			posPrompt: "a coastal lighthouse transitioning slowly from golden sunrise to deep twilight sky, calm ocean waves",
			negPrompt: readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_inp.json")),
			startPNG:  testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_inp_start.png")))(t),
			startImg:  loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_start.png")),
			endImg:    loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_inp_end.png")),
			seed:      10201,
		},
		{
			variant:       "control-published",
			preset:        OfficialPresetControl,
			mode:          WanConditioningControl,
			ditPath:       filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_control_1.3B_bf16.safetensors"),
			posPrompt:     "a red and white sailboat gliding across bright blue water under drifting white clouds, clear daylight",
			negPrompt:     readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_control.json")),
			startPNG:      testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_control_start.png")))(t),
			startImg:      loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_control_start.png")),
			controlFrames: cannyFrames,
			seed:          10301,
		},
		{
			variant:     "camera-zoom-in",
			preset:      OfficialPresetCamera,
			mode:        WanConditioningCamera,
			ditPath:     filepath.Join(wanRoot, "diffusion_models", "wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors"),
			posPrompt:   "a peaceful alpine valley with a red wooden barn beside a winding river and pine trees under soft morning clouds",
			negPrompt:   readWanTemplateNegativePrompt(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/video_wan2.1_fun_camera_v1.1_1.3B.json")),
			startPNG:    testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_camera_start.png")))(t),
			startImg:    loadPNGImage(t, filepath.Join(inputsDir, "overgo_wan_camera_start.png")),
			cameraMove:  "Zoom In",
			cameraSpeed: 1.0,
			seed:        10401,
		},
	}

	codecProfile := SourceCodecProfile{
		InputChannels:  media.RGBChannels,
		LatentChannels: len(profile.LatentStats.Mean),
		Stride:         profile.Policy.VAEStride,
		LatentStats:    profile.LatentStats,
	}

	var source workflowclock.Source
	if recordPath != "" {
		source = testcheck.Must(workflowclock.ReadSource(ctx, repository, recordPath))(t)
	}
	timing := workflowclock.Timing{
		At: time.Now().UTC().Format(time.RFC3339),
		Runs: []workflowclock.RunTime{
			{Recorded: "pass-1"},
			{Recorded: "pass-2"},
		},
	}

	const purpose = "the three Wan conditioned workflows' timing (wan-workflow-clock)"
	turns := func(work func() error) error {
		return landing.HoldTestTurnEach(purpose, func(inner func() error) error { return landing.HoldLaneTurn(purpose, inner) }, []func() error{work})
	}

	work := func() error {
		for _, tc := range cases {
			budget, ok := budgets[tc.variant]
			if !ok {
				return fmt.Errorf("pass_budget.json missing variant %q", tc.variant)
			}
			ditCfg, err := LoadDenoiserConfig(tc.ditPath, profile.Policy)
			if err != nil {
				return err
			}
			req, err := profile.complete(WanRequest{
				Prompt:         tc.posPrompt,
				NegativePrompt: tc.negPrompt,
				Preset:         tc.preset,
				Format:         mp4Clip,
			})
			if err != nil {
				return err
			}
			textSpec := TextConditioningSpec{
				EncoderCheckpoint:   umt5Path,
				ProjectionDir:       tc.ditPath,
				SequenceLength:      ditCfg.TextLen,
				RelativeMaxDistance: 128,
				NormEps:             1e-6,
				Card:                true,
			}

			var (
				textMemo   wanConditioning
				visualMemo wanVisualMemo
				session    *DenoiserCUDASession
				vaeDecoder *vaeDecoderCUDASession
				vaeEncoder *vaeEncoderCUDASession
				clipCard   *vitencoder.Card
				imgProj    *WanImageProjector
				camAdapter *WanCamAdapter
			)
			closeWorkflow := func() error {
				var errs []error
				if camAdapter != nil {
					errs = append(errs, camAdapter.Close(context.WithoutCancel(ctx)))
					camAdapter = nil
				}
				if session != nil {
					errs = append(errs, session.Close())
					session = nil
				}
				if clipCard != nil {
					errs = append(errs, clipCard.Close())
					clipCard = nil
				}
				if vaeEncoder != nil {
					errs = append(errs, vaeEncoder.Close())
					vaeEncoder = nil
				}
				if vaeDecoder != nil {
					errs = append(errs, vaeDecoder.Close())
					vaeDecoder = nil
				}
				_, relErr := ReleaseCardEncoders(context.WithoutCancel(ctx))
				errs = append(errs, relErr)
				return errors.Join(errs...)
			}

			runPairErr := func() error {
				for runIdx, recorded := range []string{"pass-1", "pass-2"} {
					comfyMs := budget.ComfyColdMs
					if recorded == "pass-2" {
						comfyMs = budget.ComfyWarmMs
					}
					recordedWall := time.Duration(math.Round(comfyMs)) * time.Millisecond
					runRes, err := workflowclock.RunSections(ctx, recorded, []workflowclock.SectionSpec{{
						Name: tc.variant,
						Run: func(staged context.Context) (workflowclock.SectionResult, error) {
							geom, err := ditCfg.CompileLatentGeometry(req.Frames, req.Width, req.Height)
							if err != nil {
								return workflowclock.SectionResult{}, err
							}
							promptStage := processmeasure.Stage(staged, "prompt")
							condText, uncondText, err := textMemo.contexts(staged, textSpec, req)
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
								weights, err := openDenoiserWeights(tc.ditPath, ditCfg)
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
									session = nil
									loadStage()
									return workflowclock.SectionResult{}, closeErr
								}
							}
							if vaeDecoder == nil || vaeEncoder == nil {
								vaeMetas, err := readWanCatalog(vaePath)
								if err != nil {
									loadStage()
									return workflowclock.SectionResult{}, err
								}
								if vaeDecoder == nil {
									vaePlan, err := CompileVAEDecoderPlan(vaeMetas)
									if err != nil {
										loadStage()
										return workflowclock.SectionResult{}, err
									}
									vaeDecoder, err = NewVAEDecoderCUDASession(vaePath, vaePlan, 0)
									if err != nil {
										loadStage()
										return workflowclock.SectionResult{}, err
									}
									vaeDecoder.adoptLibrary(libraryClipValues)
								}
								if vaeEncoder == nil {
									encPlan, err := CompileVAEEncoderPlan(vaeMetas)
									if err != nil {
										loadStage()
										return workflowclock.SectionResult{}, err
									}
									vaeEncoder, err = newVAEEncoderCUDASession(vaePath, encPlan, 0)
									if err != nil {
										loadStage()
										return workflowclock.SectionResult{}, err
									}
									vaeEncoder.codec.adoptLibrary(libraryClipValues)
								}
							}
							if clipCard == nil {
								clipEnc, err := vitencoder.LoadCLIPVision(clipvPath)
								if err != nil {
									loadStage()
									return workflowclock.SectionResult{}, err
								}
								clipCard, err = clipEnc.OpenCard(staged, 0)
								if err != nil {
									loadStage()
									return workflowclock.SectionResult{}, err
								}
							}
							if imgProj == nil {
								imgProj, err = LoadWanImageProjector(tc.ditPath)
								if err != nil {
									loadStage()
									return workflowclock.SectionResult{}, err
								}
							}
							if tc.mode == WanConditioningCamera && camAdapter == nil {
								camAdapter, err = LoadWanCamAdapter(tc.ditPath)
								if err != nil {
									loadStage()
									return workflowclock.SectionResult{}, err
								}
							}
							loadStage()

							clipStage := processmeasure.Stage(staged, "clip vision")
							imgTokens, err := visualMemo.clipTokens(clipvPath, tc.ditPath, tc.startPNG, func() ([]float32, error) {
								penultimate, err := clipCard.PenultimateTokens(staged, tc.startPNG)
								if err != nil {
									return nil, err
								}
								return imgProj.Project(penultimate)
							})
							clipStage()
							if err != nil {
								return workflowclock.SectionResult{}, err
							}
							condCtx := slices.Concat(imgTokens, condText)
							uncondCtx := slices.Concat(imgTokens, uncondText)

							condStage := processmeasure.Stage(staged, "conditioning")
							condReq := WanConditioningRequest{
								Mode:          tc.mode,
								Profile:       codecProfile,
								Width:         req.Width,
								Height:        req.Height,
								Frames:        req.Frames,
								StartImages:   []image.Image{tc.startImg},
								ControlFrames: tc.controlFrames,
							}
							if tc.endImg != nil {
								condReq.EndImages = []image.Image{tc.endImg}
							}
							condBuilt, err := visualMemo.conditioning(condReq, func() (WanConditioning, error) {
								built, err := BuildWanConditioning(staged, func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
									lat, _, encErr := vaeEncoder.Encode(c, plan, source)
									return lat, encErr
								}, condReq)
								if err != nil {
									return WanConditioning{}, err
								}
								if err := vaeEncoder.codec.releaseWorkspace(staged); err != nil {
									return WanConditioning{}, err
								}
								return built, nil
							})
							if err != nil {
								condStage()
								return workflowclock.SectionResult{}, err
							}
							var cameraBias []float32
							if tc.mode == WanConditioningCamera {
								cameraBias, err = visualMemo.cameraBias(tc.ditPath, tc.cameraMove, tc.cameraSpeed, req.Width, req.Height, req.Frames, func() ([]float32, error) {
									camEmb, err := WanCameraEmbedding(tc.cameraMove, req.Width, req.Height, req.Frames, tc.cameraSpeed)
									if err != nil {
										return nil, err
									}
									return camAdapter.Project(staged, camEmb, geom.LatentFrames, req.Height, req.Width)
								})
								if err != nil {
									condStage()
									return workflowclock.SectionResult{}, err
								}
							}
							condStage()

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
								Steps:              req.Steps,
								Shift:              req.Shift,
								GuideScale:         req.GuideScale,
								Sampler:            req.Sampler,
								Schedule:           req.Schedule,
								Guidance:           req.Guidance,
								CondContext:        condCtx,
								UncondContext:      uncondCtx,
								ConditioningLatent: condBuilt.ModelInput,
								CameraBias:         cameraBias,
								InitialSample:      initNoise,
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
								_, decodeErr := vaeDecoder.DecodeContext(staged, profile.LatentStats, denoiseRes.Latent, geom.LatentFrames, geom.LatentHeight, geom.LatentWidth, sink)
								return decodeErr
							})
							decodeAndClip()
							if err != nil {
								return workflowclock.SectionResult{}, err
							}
							if err := vaeDecoder.releaseWorkspace(staged); err != nil {
								return workflowclock.SectionResult{}, err
							}
							if len(video.Data) == 0 || !media.OpensAsMP4(video.Data) {
								return workflowclock.SectionResult{}, fmt.Errorf("%s (%s) produced invalid MP4 (%d bytes)", tc.variant, recorded, len(video.Data))
							}
							passes := req.Steps
							if req.GuideScale != 1 {
								passes *= 2
							}
							for _, sigma := range denoiseRes.Sigmas[:req.Steps] {
								if slgBlocks, slgErr := req.Guidance.SkipLayer.BlocksAt(float64(sigma)); slgErr == nil && len(slgBlocks) > 0 {
									passes++
								}
							}
							return workflowclock.SectionResult{
								Sampling:    time.Duration(sampledNS),
								Passes:      passes,
								PlacedBytes: placed,
								ComfyWall:   recordedWall,
							}, nil
						},
					}})
					if err != nil {
						return err
					}
					timing.Runs[runIdx].Sections = append(timing.Runs[runIdx].Sections, runRes.Sections...)
					timing.Runs[runIdx].Milliseconds += runRes.Milliseconds
					timing.Runs[runIdx].ComfyMs += runRes.ComfyMs
				}
				return nil
			}()
			if err := errors.Join(runPairErr, closeWorkflow()); err != nil {
				return err
			}
		}
		return nil
	}

	var waited time.Duration
	if recordPath != "" {
		waited = testcheck.Must(workflowclock.TimedQuietly(ctx, quietmachine.Name, os.Stderr, turns, work))(t)
		testcheck.NoError(t, workflowclock.Append(ctx, repository, recordPath, source, timing))
		timing.Commit, timing.Changed, timing.Committed = source.Commit, source.Changed, source.Committed()
	} else {
		testcheck.NoError(t, work())
	}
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
