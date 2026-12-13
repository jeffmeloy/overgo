package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"io"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/graphruntime"
	"overgo/internal/inferencesurface"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/torchrng"
	"overgo/internal/vitencoder"
	"overgo/internal/workflowruntime"
)

// WanRuntime retains one generator across compatible requests, the text
// pipeline that resolves a prompt-form request, the device occupancy its
// noise plans compile against, the last prompt pair's contexts, any resident
// picture-conditioning sessions (VAE encoder, CLIP Vision H, image projector,
// depth estimator), and, until a request takes it, the encoding of prompts
// begun beside its load.
type WanRuntime struct {
	generator    *Generator
	profile      Profile
	store        artifact.Reader
	modelRoot    string
	artifacts    wanArtifacts
	text         TextConditioningSpec
	occupancy    editNoiseStream
	memo         wanConditioning
	visualMemo   wanVisualMemo
	vaeEncoder   *vaeEncoderCUDASession
	clipCard     *vitencoder.Card
	imgProj      *WanImageProjector
	camAdapter   *WanCamAdapter
	depthSession *graphruntime.ResidentSession
	depthCard    *vitencoder.DepthCard
	held         func() error
	runs         int
}

// LoadWanRuntime loads the generator a request is served by. A request that
// names a prompt has its prompts encoded on the host while the generator
// loads on the device, since neither waits on the other: the encoder keeps
// their rows, and the request finds them when it resolves, or is told what
// the encoding failed with. A load that fails leaves none of it running. The rows of the
// negative prompt every such request carries are kept in the store, under
// the identity of this package's code where the build counted one, so that a
// process encodes that prompt only when no process before it has.
func LoadWanRuntime(ctx context.Context, store artifact.Repository, path string, program recipe.Program, request WanRequest) (*WanRuntime, error) {
	profile, err := readProgramProfile(ctx, store, program)
	if err != nil {
		return nil, err
	}
	artifacts, err := resolveWanArtifacts(path, request)
	if err != nil {
		return nil, err
	}
	if request, err = profile.complete(request); err != nil {
		return nil, err
	}
	config, err := LoadDenoiserConfig(artifacts.denoiserPath, profile.Policy)
	if err != nil {
		return nil, err
	}
	// What needs no loading to refuse is refused before the pass is begun.
	storage := dtype.BF16
	if !checked.Equal(profile.Precision.MatmulWeights, dtype.BF16.String()) {
		return nil, errors.New("latent video: unsupported production precision")
	}
	text := TextConditioningSpec{
		TokenizerDir:        artifacts.tokenizerDir,
		EncoderCheckpoint:   artifacts.textEncoderPath,
		ProjectionDir:       artifacts.denoiserPath,
		SequenceLength:      config.TextLen,
		RelativeMaxDistance: referenceEncoderConfig.RelativeMaxDistance,
		NormEps:             referenceEncoderConfig.NormEps,
		Card:                true,
	}
	if identity, counted := inferencesurface.Execution(reflect.TypeFor[WanRuntime]().PkgPath()); counted {
		text.Common, text.Kept, text.KeptUnder = referenceNegativePrompt, store, identity
	}
	release, err := ownModelDirectories(nil, path)
	if err != nil {
		return nil, err
	}
	// Encode the first request's prompts on the card and release UMT5 before
	// loading the denoiser so cold-start peak VRAM never stacks UMT5 alongside
	// the denoiser and VAE sessions; prompt rows stay cached in host memory.
	if request.PromptForm() {
		_, _, _, err := encodePrompts(ctx, text, request.Prompt, request.NegativePrompt)
		_, releaseErr := ReleaseCardEncoders(ctx)
		if err := errors.Join(err, releaseErr); err != nil {
			return nil, errors.Join(err, release())
		}
	}
	ordinal := device.DefaultOrdinal()
	generator, err := NewGenerator(GeneratorConfig{
		ModelDirectory: artifacts.denoiserPath, VAEPath: artifacts.vaePath,
		Policy: profile.Policy, LatentStats: profile.LatentStats,
		Frames: request.Frames, Width: request.Width, Height: request.Height,
		Precision: DenoiserPrecision{
			MatmulWeights: storage, RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
			EightBitAttention: request.EightBitAttention,
		}, DeviceOrdinal: ordinal, CodecLibrary: true,
	})
	if err != nil {
		return nil, errors.Join(err, release())
	}
	occupancy, err := newEditNoiseStream(0, ordinal)
	if err != nil {
		return nil, errors.Join(err, generator.Close(), release())
	}
	rt := &WanRuntime{
		generator: generator, profile: profile, store: store, modelRoot: path, artifacts: artifacts,
		text: text, occupancy: occupancy, held: release,
	}
	projWeights, projBytes, err := loadProjectionWeights(artifacts.denoiserPath)
	if err != nil {
		return nil, errors.Join(err, generator.Close(), release())
	}
	rt.memo.proj = &projWeights
	rt.memo.projBytes = projBytes
	if artifacts.mode != "" {
		metas, err := readWanCatalog(artifacts.vaePath)
		if err != nil {
			return nil, errors.Join(err, rt.Close(ctx))
		}
		encPlan, err := CompileVAEEncoderPlan(metas)
		if err != nil {
			return nil, errors.Join(err, rt.Close(ctx))
		}
		rt.vaeEncoder, err = newVAEEncoderCUDASession(artifacts.vaePath, encPlan, ordinal)
		if err != nil {
			return nil, errors.Join(err, rt.Close(ctx))
		}
		rt.vaeEncoder.codec.adoptLibrary(libraryClipValues)
		if config.HasImageBranch && artifacts.clipVisionPath != "" {
			clipEnc, err := vitencoder.LoadCLIPVision(artifacts.clipVisionPath)
			if err != nil {
				return nil, errors.Join(err, rt.Close(ctx))
			}
			rt.clipCard, err = clipEnc.OpenCard(ctx, ordinal)
			if err != nil {
				return nil, errors.Join(err, rt.Close(ctx))
			}
			rt.imgProj, err = LoadWanImageProjector(artifacts.denoiserPath)
			if err != nil {
				return nil, errors.Join(err, rt.Close(ctx))
			}
		}
		if artifacts.mode == WanConditioningCamera && config.HasCameraAdapter {
			rt.camAdapter, err = LoadWanCamAdapter(artifacts.denoiserPath)
			if err != nil {
				return nil, errors.Join(err, rt.Close(ctx))
			}
		}
	}
	return rt, nil
}

func readStoredBytes(ctx context.Context, store artifact.Reader, id artifact.ID, label string) ([]byte, error) {
	if store == nil {
		return nil, fmt.Errorf("latent video: %s artifact requires a repository", label)
	}
	_, reader, found, err := store.OpenContent(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("latent video: open %s %s: %w", label, id, err)
	}
	if !found {
		return nil, fmt.Errorf("latent video: %s %s is not in the repository", label, id)
	}
	raw, readErr := io.ReadAll(reader)
	var closeErr error
	if closer, ok := reader.(io.Closer); ok {
		closeErr = closer.Close()
	}
	if err := errors.Join(readErr, closeErr); err != nil {
		return nil, fmt.Errorf("latent video: read %s %s: %w", label, id, err)
	}
	return raw, nil
}

func readStoredPicture(ctx context.Context, store artifact.Reader, id artifact.ID) (image.Image, []byte, error) {
	raw, err := readStoredBytes(ctx, store, id, "picture")
	if err != nil {
		return nil, nil, err
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, nil, fmt.Errorf("latent video: decode picture %s: %w", id, err)
	}
	return img, raw, nil
}

func (r *WanRuntime) ensureDepthCard() (*vitencoder.DepthCard, error) {
	if r.depthCard != nil {
		return r.depthCard, nil
	}
	depthPath := officialDepthModelPath(r.modelRoot)
	model, err := vitencoder.LoadDepthAnything(depthPath)
	if err != nil {
		return nil, fmt.Errorf("latent video: load depth model %s: %w", depthPath, err)
	}
	if r.depthSession == nil {
		r.depthSession, err = graphruntime.NewResidentSession(device.DefaultOrdinal())
		if err != nil {
			return nil, fmt.Errorf("latent video: open depth device session: %w", err)
		}
	}
	r.depthCard = model.OpenCard(r.depthSession)
	return r.depthCard, nil
}

func (r *WanRuntime) estimateClipDepth(ctx context.Context, frames []image.Image, width, height int) (_ []image.Image, err error) {
	depthCard, err := r.ensureDepthCard()
	if err != nil {
		return nil, err
	}
	done := processmeasure.Stage(ctx, "depth read")
	defer done()
	// The depth reads' run memory goes back on every exit, a cancelled read among them.
	defer func() { err = errors.Join(err, r.depthSession.ReleaseStageMemory(ctx)) }()
	out := make([]image.Image, len(frames))
	for i, frame := range frames {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		levels, err := media.ScaleLikeComfyUI(frame, width, height)
		if err != nil {
			return nil, fmt.Errorf("latent video: scale depth frame %d: %w", i, err)
		}
		unit := make([]float32, len(levels))
		for j, level := range levels {
			unit[j] = float32(level) / media.UnitLevels
		}
		depth, mapH, mapW, err := depthCard.DepthMap(ctx, unit, height, width, wanDepthResolution)
		if err != nil {
			return nil, fmt.Errorf("latent video: estimate depth frame %d: %w", i, err)
		}
		gray := image.NewGray(image.Rect(0, 0, mapW, mapH))
		copy(gray.Pix, depth)
		out[i] = gray
	}
	return out, nil
}

// resolve completes a request against the resident runtime: the profile's
// generation policy fills omitted parameters, a prompt-form request gains
// its contexts from the text pipeline and its noise plan from the seed on
// this device, and the result is the complete request the generator runs.
func (r *WanRuntime) resolve(ctx context.Context, request WanRequest) (WanRequest, error) {
	if err := ctx.Err(); err != nil {
		return WanRequest{}, err
	}
	request, err := r.profile.complete(request)
	if err != nil {
		return WanRequest{}, err
	}
	if !request.PromptForm() {
		return request, validateWanRequest(request)
	}
	if request.CondContext, request.UncondContext, err = r.memo.contexts(ctx, r.text, request); err != nil {
		return WanRequest{}, err
	}
	if _, err := ReleaseCardEncoders(ctx); err != nil {
		return WanRequest{}, err
	}
	samplingCfg, err := resolveWanSampling(request.Sampler, request.Schedule)
	if err != nil {
		return WanRequest{}, err
	}
	if samplingCfg.comfy {
		initial, err := torchrng.CPUNormal(int64(request.Seed), r.generator.Geometry().Elements())
		if err != nil {
			return WanRequest{}, err
		}
		request.InitialSample = initial
	} else {
		plan, _, err := sampling.CompileCounterNoisePlan(
			request.Seed, 0, r.generator.Geometry().Elements(), r.occupancy.smCount, r.occupancy.threadsPerSM,
		)
		if err != nil {
			return WanRequest{}, err
		}
		request.Noise = plan
	}
	if (r.artifacts.mode == WanConditioningInP || r.artifacts.mode == WanConditioningCamera) && request.Conditioning == nil {
		if request.StartImage == (artifact.ID{}) {
			return WanRequest{}, fmt.Errorf("latent video: %s workflow requires start_image", r.artifacts.mode)
		}
		startImg, startRaw, err := readStoredPicture(ctx, r.store, request.StartImage)
		if err != nil {
			return WanRequest{}, err
		}
		cond := &WanConditioningInput{
			Mode:           r.artifacts.mode,
			StartImages:    []image.Image{startImg},
			StartImagePNG:  startRaw,
			CLIPVisionPath: r.artifacts.clipVisionPath,
		}
		if r.artifacts.mode == WanConditioningInP && request.EndImage != (artifact.ID{}) {
			endImg, _, err := readStoredPicture(ctx, r.store, request.EndImage)
			if err != nil {
				return WanRequest{}, err
			}
			cond.EndImages = []image.Image{endImg}
		}
		if r.artifacts.mode == WanConditioningCamera {
			cond.CameraMove = request.CameraMove
			if cond.CameraMove == "" {
				cond.CameraMove = wanCameraMoveSpecs[0].name
			}
			cond.CameraSpeed = request.CameraSpeed
		}
		request.Conditioning = cond
	}
	if r.artifacts.mode == WanConditioningControl && request.Conditioning == nil {
		if request.SourceClip == (artifact.ID{}) && request.ControlClip == (artifact.ID{}) {
			return WanRequest{}, errors.New("latent video: control workflow requires source_clip or control_clip")
		}
		clipID, clipLabel := request.ControlClip, "control clip"
		if request.SourceClip != (artifact.ID{}) {
			clipID, clipLabel = request.SourceClip, "source clip"
		}
		clipBytes, err := readStoredBytes(ctx, r.store, clipID, clipLabel)
		if err != nil {
			return WanRequest{}, err
		}
		ffmpeg, err := media.FFmpeg()
		if err != nil {
			return WanRequest{}, fmt.Errorf("latent video: resolve ffmpeg for %s: %w", clipLabel, err)
		}
		decoded, err := media.DecodeEncodedVideoCovering(ctx, clipBytes, ffmpeg, float64(r.profile.SampleFPS), request.Frames, request.Width, request.Height)
		if err != nil {
			return WanRequest{}, fmt.Errorf("latent video: decode %s %s: %w", clipLabel, clipID, err)
		}
		controlFrames := decoded
		if request.SourceClip != (artifact.ID{}) {
			controlFrames, err = r.estimateClipDepth(ctx, decoded, request.Width, request.Height)
			if err != nil {
				return WanRequest{}, err
			}
		}
		cond := &WanConditioningInput{
			Mode:           WanConditioningControl,
			ControlFrames:  controlFrames,
			CLIPVisionPath: r.artifacts.clipVisionPath,
		}
		if request.StartImage != (artifact.ID{}) {
			startImg, startRaw, err := readStoredPicture(ctx, r.store, request.StartImage)
			if err != nil {
				return WanRequest{}, err
			}
			cond.StartImages = []image.Image{startImg}
			cond.StartImagePNG = startRaw
		}
		request.Conditioning = cond
	}
	return request, validateWanRequest(request)
}

func (r *WanRuntime) Reset(_ context.Context, request WanRequest) error {
	if r == nil || r.generator == nil {
		return errors.New("latent video: Wan runtime is closed")
	}
	if wanRequestMode(request) != r.artifacts.mode {
		return fmt.Errorf("latent video: request differs from resident Wan checkpoint variant (%w)", capabilityruntime.ErrResidentRefuses)
	}
	request, err := r.profile.complete(request)
	if err != nil {
		return err
	}
	geometry := r.generator.Geometry()
	volume, err := media.DownsampledVolume(request.Frames, request.Height, request.Width, r.profile.Policy.VAEStride)
	if err != nil {
		return err
	}
	if !checked.Equal(geometry.LatentFrames, volume.Frames) {
		return fmt.Errorf("latent video: request differs from resident Wan geometry (%w)", capabilityruntime.ErrResidentRefuses)
	}
	if !checked.Equal(geometry.LatentHeight, volume.Height) {
		return fmt.Errorf("latent video: request differs from resident Wan geometry (%w)", capabilityruntime.ErrResidentRefuses)
	}
	if !checked.Equal(geometry.LatentWidth, volume.Width) {
		return fmt.Errorf("latent video: request differs from resident Wan geometry (%w)", capabilityruntime.ErrResidentRefuses)
	}
	return r.admitsAttention(request)
}

// admitsAttention refuses a request whose attention, 8-bit or not, is not the one the resident denoiser was compiled
// with, so its director loads one for it.
func (r *WanRuntime) admitsAttention(request WanRequest) error {
	if request.EightBitAttention != r.generator.eightBitAttention {
		return fmt.Errorf("latent video: request differs from the resident Wan's attention (%w)", capabilityruntime.ErrResidentRefuses)
	}
	return nil
}

func (r *WanRuntime) Generate(ctx context.Context, request WanRequest) (EncodedVideo, error) {
	request, err := r.resolve(ctx, request)
	if err != nil {
		return EncodedVideo{}, err
	}
	samplingCfg, err := resolveWanSampling(request.Sampler, request.Schedule)
	if err != nil {
		return EncodedVideo{}, err
	}
	request.Sampler, request.Schedule = samplingCfg.Sampler, samplingCfg.Schedule
	if err := r.admitsAttention(request); err != nil {
		return EncodedVideo{}, err
	}
	encoder, err := newServedEncoder(ctx, request.Format, request.ClipFinish, r.profile.SampleFPS, SignedUnitPixels)
	if err != nil {
		return EncodedVideo{}, err
	}
	video, err := writeClip(ctx, encoder, func(sink VideoFrameSink) error { return r.draw(ctx, request, sink) })
	if err == nil {
		r.runs++
		video.ResidentRun = r.runs
		video.Preset = media.Preset{Width: request.Width, Height: request.Height, Frames: request.Frames, Steps: request.Steps,
			Guidance: request.GuideScale, Sampler: samplingCfg.recordedSampler(), Shift: request.Shift, EightBitAttention: request.EightBitAttention}
		if request.SourceClip != (artifact.ID{}) {
			video.SourceClip = request.SourceClip
			depthFrames := 0
			if request.Conditioning != nil {
				depthFrames = len(request.Conditioning.ControlFrames)
			}
			video.DepthReading = fmt.Sprintf("%s (%d frames @ %d)", depthCheckpointName, depthFrames, wanDepthResolution)
		}
	}
	return video, err
}

// draw denoises a resolved request's clip and decodes its frames into sink.
func (r *WanRuntime) draw(ctx context.Context, request WanRequest, sink VideoFrameSink) error {
	var conditioningLatent, cameraBias []float32
	if request.Conditioning != nil {
		condReq := WanConditioningRequest{
			Mode: request.Conditioning.Mode,
			Profile: SourceCodecProfile{
				InputChannels:  media.RGBChannels,
				LatentChannels: len(r.profile.LatentStats.Mean),
				Stride:         r.profile.Policy.VAEStride,
				LatentStats:    r.profile.LatentStats,
			},
			Width:         request.Width,
			Height:        request.Height,
			Frames:        request.Frames,
			StartImages:   request.Conditioning.StartImages,
			EndImages:     request.Conditioning.EndImages,
			ControlFrames: request.Conditioning.ControlFrames,
		}
		cond, err := r.visualMemo.conditioning(condReq, func() (WanConditioning, error) {
			encSession := r.vaeEncoder
			if encSession == nil {
				metas, err := readWanCatalog(r.artifacts.vaePath)
				if err != nil {
					return WanConditioning{}, err
				}
				encPlan, err := CompileVAEEncoderPlan(metas)
				if err != nil {
					return WanConditioning{}, err
				}
				encSession, err = newVAEEncoderCUDASession(r.artifacts.vaePath, encPlan, device.DefaultOrdinal())
				if err != nil {
					return WanConditioning{}, err
				}
				encSession.codec.adoptLibrary(libraryClipValues)
				r.vaeEncoder = encSession
			}
			built, err := BuildWanConditioning(ctx, func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
				lat, _, encErr := encSession.Encode(c, plan, source)
				return lat, encErr
			}, condReq)
			// Release transient VAE encoder activation/cuDNN workspaces before
			// denoising allocates its own workspace, an encode that failed or was
			// cancelled among them; encoder weights stay resident.
			if err = errors.Join(err, encSession.codec.releaseWorkspace()); err != nil {
				return WanConditioning{}, err
			}
			return built, nil
		})
		if err != nil {
			return err
		}
		conditioningLatent = cond.ModelInput
		if r.generator.denoiser.Program.Config.HasImageBranch {
			var imgTokens []float32
			if request.Conditioning.CLIPVisionPath != "" && len(request.Conditioning.StartImagePNG) > 0 {
				var err error
				imgTokens, err = r.visualMemo.clipTokens(request.Conditioning.CLIPVisionPath, r.artifacts.denoiserPath, request.Conditioning.StartImagePNG, func() ([]float32, error) {
					if r.clipCard == nil {
						clipEnc, err := vitencoder.LoadCLIPVision(request.Conditioning.CLIPVisionPath)
						if err != nil {
							return nil, err
						}
						r.clipCard, err = clipEnc.OpenCard(ctx, device.DefaultOrdinal())
						if err != nil {
							return nil, err
						}
					}
					if r.imgProj == nil {
						var err error
						r.imgProj, err = LoadWanImageProjector(r.artifacts.denoiserPath)
						if err != nil {
							return nil, err
						}
					}
					penultimate, err := r.clipCard.PenultimateTokens(ctx, request.Conditioning.StartImagePNG)
					if err != nil {
						return nil, err
					}
					return r.imgProj.Project(penultimate)
				})
				if err != nil {
					return err
				}
			} else {
				cfg := r.generator.denoiser.Program.Config
				imgTokens = make([]float32, cfg.ImageContextLen*cfg.Dim)
			}
			request.CondContext = slices.Concat(imgTokens, request.CondContext)
			request.UncondContext = slices.Concat(imgTokens, request.UncondContext)
		}
		if r.generator.denoiser.Program.Config.HasCameraAdapter && request.Conditioning.CameraMove != "" {
			speed := request.Conditioning.CameraSpeed
			if speed == 0 {
				speed = 1.0
			}
			var err error
			cameraBias, err = r.visualMemo.cameraBias(r.artifacts.denoiserPath, request.Conditioning.CameraMove, speed, request.Width, request.Height, request.Frames, func() ([]float32, error) {
				if r.camAdapter == nil {
					var err error
					r.camAdapter, err = LoadWanCamAdapter(r.artifacts.denoiserPath)
					if err != nil {
						return nil, err
					}
				}
				camEmb, err := WanCameraEmbedding(request.Conditioning.CameraMove, request.Width, request.Height, request.Frames, speed)
				if err != nil {
					return nil, err
				}
				return r.camAdapter.Project(ctx, camEmb, r.generator.Geometry().LatentFrames, request.Height, request.Width)
			})
			if err != nil {
				return err
			}
		}
	}
	_, err := r.generator.Generate(ctx, GenerateRequest{
		Steps: request.Steps, Shift: request.Shift, GuideScale: request.GuideScale,
		Sampler: request.Sampler, Schedule: request.Schedule,
		Guidance: request.Guidance, CondContext: request.CondContext, UncondContext: request.UncondContext,
		ConditioningLatent: conditioningLatent, CameraBias: cameraBias,
		InitialSample: request.InitialSample, Noise: request.Noise, Sink: sink,
	})
	return err
}

// PeakDeviceBytes reports the largest peak the resident device
// sessions record in their allocation ledgers.
func (r *WanRuntime) PeakDeviceBytes() (uint64, error) {
	if r == nil || r.generator == nil {
		return 0, errors.New("latent video: Wan runtime is closed")
	}
	sessions := []memoryMeter{r.generator.denoiser, r.generator.decoder}
	if r.vaeEncoder != nil {
		sessions = append(sessions, r.vaeEncoder.codec)
	}
	return peakAcrossSessions(sessions...)
}

func (r *WanRuntime) Close(ctx context.Context) error {
	if r == nil {
		return nil
	}
	var errs []error
	if r.camAdapter != nil {
		errs = append(errs, r.camAdapter.Close(ctx))
		r.camAdapter = nil
	}
	if r.depthCard != nil {
		errs = append(errs, r.depthCard.Close(ctx))
		r.depthCard = nil
	}
	if r.depthSession != nil {
		errs = append(errs, r.depthSession.Close(ctx))
		r.depthSession = nil
	}
	if r.clipCard != nil {
		errs = append(errs, r.clipCard.Close())
		r.clipCard = nil
	}
	if r.vaeEncoder != nil {
		errs = append(errs, r.vaeEncoder.Close())
		r.vaeEncoder = nil
	}
	if r.generator != nil {
		errs = append(errs, r.generator.Close())
		r.generator = nil
	}
	errs = append(errs, releaseHeld(&r.held))
	return errors.Join(errs...)
}

func RegisterWanRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *WanRuntime) error {
	if model == nil || model.generator == nil {
		return errors.New("latent video: incomplete Wan runtime binding")
	}
	return registerWanRuntime(runtime, modelID, model.Generate)
}

// LiveEditRuntime retains source codec, denoiser history graphs, and decoder.
type LiveEditRuntime struct {
	runtime *referenceEditRuntime
	profile Profile
	held    func() error
	runs    int
}

func LoadLiveEditRuntime(ctx context.Context, store artifact.Reader, path string, program recipe.Program, request ReferenceEditRequest) (*LiveEditRuntime, error) {
	profile, err := readProgramProfile(ctx, store, program)
	if err != nil {
		return nil, err
	}
	wanDirectory, editCheckpoint := LiveEditArtifacts(path)
	base, err := LoadDenoiserConfig(wanDirectory, profile.Policy)
	if err != nil {
		return nil, err
	}
	release, err := ownModelDirectories(nil, path, wanDirectory)
	if err != nil {
		return nil, err
	}
	source := request.Source
	condition := request.Condition
	runtime, err := NewReferenceEditRuntime(ReferenceEditRuntimeConfig{
		WanDirectory: wanDirectory, EditCheckpoint: editCheckpoint,
		Policy: profile.Policy, LatentStats: profile.LatentStats,
		Source:         SourceVideoShape{Channels: source.Channels, Frames: source.Frames, Height: source.Height, Width: source.Width},
		FramesPerChunk: condition.FramesPerChunk, LocalAttentionFrames: condition.LocalAttention,
		Timesteps: condition.Timesteps, Sigmas: condition.Sigmas, ContextTimestep: condition.ContextTimestep, Warp: condition.Warp,
		Layers: base.NumLayers, DeviceOrdinal: device.DefaultOrdinal(), CodecLibrary: true,
	})
	if err != nil {
		return nil, errors.Join(err, release())
	}
	return &LiveEditRuntime{runtime: runtime, profile: profile, held: release}, nil
}

func (r *LiveEditRuntime) Reset(context.Context, ReferenceEditRequest) error {
	if r == nil || r.runtime == nil {
		return errors.New("latent video: LiveEdit runtime is closed")
	}
	return nil
}

// Generate edits the request's source clip and returns the edited clip in the
// condition's format. The edit works in the range its source arrives in, 0 to
// 1 (sourceVideoFromGIF), so the frames it decodes are written as that range:
// read as -1 to 1 they come out washed, every black lifted to grey.
func (r *LiveEditRuntime) Generate(ctx context.Context, request ReferenceEditRequest) (EncodedVideo, error) {
	condition := request.Condition
	encoder, err := newServedEncoder(ctx, condition.Format, condition.ClipFinish, r.profile.SampleFPS, UnitPixels)
	if err != nil {
		return EncodedVideo{}, err
	}
	video, err := writeClip(ctx, encoder, func(sink VideoFrameSink) error {
		_, err := r.runtime.Run(ctx, condition.TextContext, condition.Seed, request.Source.Pixels, condition.InitialNoise, sink)
		return err
	})
	if err == nil {
		r.runs++
		video.ResidentRun = r.runs
		video.Preset = media.Preset{Width: video.Width, Height: video.Height, Frames: video.Frames, Steps: len(condition.Timesteps), Sampler: chunkCausalSampler}
	}
	return video, err
}

// PeakDeviceBytes reports the largest peak the resident device
// sessions record in their allocation ledgers.
func (r *LiveEditRuntime) PeakDeviceBytes() (uint64, error) {
	if r == nil || r.runtime == nil {
		return 0, errors.New("latent video: LiveEdit runtime is closed")
	}
	// The source codec is resident beside the denoiser and the decoder, so it counts with them.
	sessions := []memoryMeter{r.runtime.denoiser, r.runtime.decoder}
	if r.runtime.encoder != nil {
		sessions = append(sessions, r.runtime.encoder.codec)
	}
	return peakAcrossSessions(sessions...)
}

func (r *LiveEditRuntime) Close(context.Context) error {
	if r == nil {
		return nil
	}
	return closeHeldRuntime(&r.runtime, &r.held)
}

func closeHeldRuntime(runtime **referenceEditRuntime, held *func() error) error {
	var err error
	if *runtime != nil {
		err = (*runtime).Close()
		*runtime = nil
	}
	return errors.Join(err, releaseHeld(held))
}

func releaseHeld(held *func() error) error {
	if *held == nil {
		return nil
	}
	release := *held
	*held = nil
	return release()
}

func RegisterLiveEditRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *LiveEditRuntime) error {
	if model == nil || model.runtime == nil {
		return errors.New("latent video: incomplete LiveEdit runtime binding")
	}
	return registerReferenceEditRuntime(runtime, modelID, model.Generate)
}

func readProgramProfile(ctx context.Context, store artifact.Reader, program recipe.Program) (Profile, error) {
	profileID, ok := program.Definition().PrimaryDependency(recipe.DependencyProfile)
	if !ok {
		return Profile{}, errors.New("latent video: compiled recipe has no profile")
	}
	profile, err := videoProfileCodec().Require(ctx, store, profileID)
	if err != nil {
		return Profile{}, err
	}
	if err := profile.validate(); err != nil {
		return Profile{}, err
	}
	return profile, nil
}
