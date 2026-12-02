package latentvideo

import (
	"context"
	"errors"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/inferencesurface"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/vitencoder"
	"overgo/internal/workflowruntime"
)

// WanRuntime retains one generator across compatible requests, the text
// pipeline that resolves a prompt-form request, the device occupancy its
// noise plans compile against, the last prompt pair's contexts, and, until a
// request takes it, the encoding of prompts begun beside its load.
type WanRuntime struct {
	generator *Generator
	profile   Profile
	modelPath string
	vaePath   string
	text      TextConditioningSpec
	occupancy editNoiseStream
	memo      wanConditioning
	pass      *promptPass
	held      func() error
	runs      int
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
	if request, err = profile.complete(request); err != nil {
		return nil, err
	}
	config, err := LoadDenoiserConfig(path, profile.Policy)
	if err != nil {
		return nil, err
	}
	// What needs no loading to refuse is refused before the pass is begun.
	storage := dtype.BF16
	if !checked.Equal(profile.Precision.MatmulWeights, dtype.BF16.String()) {
		return nil, errors.New("latent video: unsupported production precision")
	}
	text := WanTextConditioningSpec(path, config.TextLen)
	text.Card = true
	if identity, counted := inferencesurface.Execution(reflect.TypeFor[WanRuntime]().PkgPath()); counted {
		text.Common, text.Kept, text.KeptUnder = referenceNegativePrompt, store, identity
	}
	release, err := ownModelDirectories(nil, path)
	if err != nil {
		return nil, err
	}
	var pass *promptPass
	if request.PromptForm() {
		pass = beginPromptPass(ctx, func(ctx context.Context) error {
			_, _, _, err := encodePrompts(ctx, text, request.Prompt, request.NegativePrompt)
			return err
		})
	}
	runtime, err := loadedBeside(ctx, pass, func() (*WanRuntime, error) {
		ordinal := device.DefaultOrdinal()
		generator, err := NewGenerator(GeneratorConfig{
			ModelDirectory: path, Policy: profile.Policy, LatentStats: profile.LatentStats,
			Frames: request.Frames, Width: request.Width, Height: request.Height,
			Precision: DenoiserPrecision{
				MatmulWeights: storage, RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
				EightBitAttention: request.EightBitAttention,
			}, DeviceOrdinal: ordinal, CodecLibrary: true,
		})
		if err != nil {
			return nil, err
		}
		occupancy, err := newEditNoiseStream(0, ordinal)
		if err != nil {
			return nil, errors.Join(err, generator.Close())
		}
		return &WanRuntime{
			generator: generator, profile: profile, modelPath: path, vaePath: AutoencoderWeights(path),
			text: text, occupancy: occupancy, pass: pass, held: release,
		}, nil
	})
	if err != nil {
		return nil, errors.Join(err, release())
	}
	return runtime, nil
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
	pass := r.pass
	r.pass = nil
	if err := pass.taken(ctx); err != nil {
		return WanRequest{}, err
	}
	if request.CondContext, request.UncondContext, err = r.memo.contexts(ctx, r.text, request); err != nil {
		return WanRequest{}, err
	}
	plan, _, err := sampling.CompileCounterNoisePlan(
		request.Seed, 0, r.generator.Geometry().Elements(), r.occupancy.smCount, r.occupancy.threadsPerSM,
	)
	if err != nil {
		return WanRequest{}, err
	}
	request.Noise = plan
	return request, validateWanRequest(request)
}

func (r *WanRuntime) Reset(_ context.Context, request WanRequest) error {
	if r == nil || r.generator == nil {
		return errors.New("latent video: Wan runtime is closed")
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
		return errors.New("latent video: request differs from resident Wan geometry")
	}
	if !checked.Equal(geometry.LatentHeight, volume.Height) {
		return errors.New("latent video: request differs from resident Wan geometry")
	}
	if !checked.Equal(geometry.LatentWidth, volume.Width) {
		return errors.New("latent video: request differs from resident Wan geometry")
	}
	return r.admitsAttention(request)
}

// admitsAttention refuses a request whose attention, 8-bit or not, is not the one the resident denoiser was compiled
// with, so its director loads one for it.
func (r *WanRuntime) admitsAttention(request WanRequest) error {
	if request.EightBitAttention != r.generator.eightBitAttention {
		return errors.New("latent video: request differs from the resident Wan's attention")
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
	}
	return video, err
}

// draw denoises a resolved request's clip and decodes its frames into sink.
func (r *WanRuntime) draw(ctx context.Context, request WanRequest, sink VideoFrameSink) error {
	var conditioningLatent []float32
	if request.Conditioning != nil {
		metas, err := readWanCatalog(r.vaePath)
		if err != nil {
			return err
		}
		encPlan, err := CompileVAEEncoderPlan(metas)
		if err != nil {
			return err
		}
		encSession, err := newVAEEncoderCUDASession(r.vaePath, encPlan, device.DefaultOrdinal())
		if err != nil {
			return err
		}
		cond, err := BuildWanConditioning(ctx, func(c context.Context, plan sourceCodecPlan, source []float32) ([]float32, error) {
			lat, _, encErr := encSession.Encode(c, plan, source)
			return lat, encErr
		}, WanConditioningRequest{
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
		})
		if closeErr := encSession.Close(); err != nil || closeErr != nil {
			return errors.Join(err, closeErr)
		}
		conditioningLatent = cond.ModelInput
		if r.generator.denoiser.Program.Config.HasImageBranch && request.Conditioning.CLIPVisionPath != "" && len(request.Conditioning.StartImagePNG) > 0 {
			clipEnc, err := vitencoder.LoadCLIPVision(request.Conditioning.CLIPVisionPath)
			if err != nil {
				return err
			}
			clipCard, err := clipEnc.OpenCard(ctx, device.DefaultOrdinal())
			if err != nil {
				return err
			}
			penultimate, err := clipCard.PenultimateTokens(ctx, request.Conditioning.StartImagePNG)
			if closeErr := clipCard.Close(); err != nil || closeErr != nil {
				return errors.Join(err, closeErr)
			}
			proj, err := LoadWanImageProjector(r.modelPath)
			if err != nil {
				return err
			}
			imgTokens, err := proj.Project(penultimate)
			if err != nil {
				return err
			}
			request.CondContext = slices.Concat(imgTokens, request.CondContext)
			request.UncondContext = slices.Concat(imgTokens, request.UncondContext)
		}
	}
	_, err := r.generator.Generate(ctx, GenerateRequest{
		Steps: request.Steps, Shift: request.Shift, GuideScale: request.GuideScale,
		Sampler: request.Sampler, Schedule: request.Schedule,
		Guidance: request.Guidance, CondContext: request.CondContext, UncondContext: request.UncondContext,
		ConditioningLatent: conditioningLatent,
		InitialSample:      request.InitialSample, Noise: request.Noise, Sink: sink,
	})
	return err
}

// PeakDeviceBytes reports the largest peak the resident device
// sessions record in their allocation ledgers.
func (r *WanRuntime) PeakDeviceBytes() (uint64, error) {
	if r == nil || r.generator == nil {
		return 0, errors.New("latent video: Wan runtime is closed")
	}
	return peakAcrossSessions(r.generator.denoiser, r.generator.decoder)
}

func (r *WanRuntime) Close(context.Context) error {
	if r == nil {
		return nil
	}
	r.pass.end()
	var err error
	if r.generator != nil {
		err = r.generator.Close()
		r.generator = nil
	}
	return errors.Join(err, releaseHeld(&r.held))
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
	profile, err := videoProfileCodec.Require(ctx, store, profileID)
	if err != nil {
		return Profile{}, err
	}
	if err := profile.validate(); err != nil {
		return Profile{}, err
	}
	return profile, nil
}
