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

// clipSession counts only clips that finished writing. Each runtime chooses
// its own pixel range and holds its model files until its stages close.
type clipSession struct {
	profile Profile
	held    func() error
	runs    int
}

func (s *clipSession) write(ctx context.Context, format ClipFormat, finish ClipFinish, pixels PixelRange, draw func(VideoFrameSink) error) (EncodedVideo, error) {
	if err := ctx.Err(); err != nil {
		return EncodedVideo{}, err
	}
	video, err := WriteClip(ctx, format, finish, s.profile.SampleFPS, pixels, draw)
	if err == nil {
		s.runs++
		video.ResidentRun = s.runs
	}
	return video, err
}

func (s *clipSession) admitGeometry(request WanRequest, latent LatentGeometry) error {
	volume, err := media.DownsampledVolume(request.Frames, request.Height, request.Width, s.profile.Policy.VAEStride)
	if err != nil {
		return err
	}
	if volume != (media.VolumeGeometry{Frames: latent.LatentFrames, Height: latent.LatentHeight, Width: latent.LatentWidth}) {
		return fmt.Errorf("latent video: request differs from resident Wan geometry (%w)", capabilityruntime.ErrResidentRefuses)
	}
	return nil
}

// WanRuntime retains one generator across compatible requests, the text
// pipeline that resolves a prompt-form request, the device occupancy its
// noise plans compile against, the last prompt pair's contexts, any resident
// picture-conditioning sessions (VAE encoder, image projector, depth
// estimator), and, until a request takes it, the encoding of prompts
// begun beside its load. CLIP Vision H stays on the host and takes the card for
// its one read of a new start picture: its 2.4 GiB had stayed there through the
// decode, whose workspace sets a request's peak.
type WanRuntime struct {
	generator *Generator
	clipSession
	store        artifact.Reader
	modelRoot    string
	artifacts    wanArtifacts
	text         TextConditioningSpec
	occupancy    editNoiseStream
	memo         wanConditioning
	visualMemo   wanVisualMemo
	vaeEncoder   *vaeEncoderCUDASession
	clipEncoder  *vitencoder.Encoder
	imgProj      *WanImageProjector
	camAdapter   *WanCamAdapter
	depthSession *graphruntime.ResidentSession
	depthCard    *vitencoder.DepthCard
}

// LoadWanRuntime encodes a prompt pair before loading the generator so
// UMT5 and the denoiser never share the cold-start peak. The common negative
// prompt's rows are kept under the execution identity when available.
func LoadWanRuntime(ctx context.Context, store artifact.Repository, path string, program recipe.Program, request WanRequest) (_ *WanRuntime, err error) {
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
	rt := &WanRuntime{
		clipSession: clipSession{profile: profile, held: release},
		store:       store, modelRoot: path, artifacts: artifacts, text: text,
	}
	defer closeOnError(&rt, &err)
	// Encode the first request's prompts on the card and release UMT5 before
	// loading the denoiser so cold-start peak VRAM never stacks UMT5 alongside
	// the denoiser and VAE sessions; prompt rows stay cached in host memory.
	if request.PromptForm() {
		_, _, _, err := encodePrompts(ctx, text, request.Prompt, request.NegativePrompt)
		_, releaseErr := ReleaseCardEncoders(ctx)
		if err := errors.Join(err, releaseErr); err != nil {
			return nil, err
		}
	}
	ordinal := device.DefaultOrdinal()
	rt.generator, err = NewGenerator(GeneratorConfig{
		ModelDirectory: artifacts.denoiserPath, VAEPath: artifacts.vaePath,
		Policy: profile.Policy, LatentStats: profile.LatentStats,
		Frames: request.Frames, Width: request.Width, Height: request.Height,
		Precision: DenoiserPrecision{
			MatmulWeights: storage, RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
			EightBitAttention: request.EightBitAttention,
		}, DeviceOrdinal: ordinal, CodecLibrary: true,
	})
	if err != nil {
		return nil, err
	}
	rt.occupancy, err = newEditNoiseStream(0, ordinal)
	if err != nil {
		return nil, err
	}
	projWeights, projBytes, err := loadProjectionWeights(artifacts.denoiserPath)
	if err != nil {
		return nil, err
	}
	rt.memo.proj = &projWeights
	rt.memo.projBytes = projBytes
	if artifacts.mode != "" {
		if err := rt.ensureEncoder(); err != nil {
			return nil, err
		}
		if config.HasImageBranch && artifacts.clipVisionPath != "" {
			rt.clipEncoder, err = vitencoder.LoadCLIPVision(artifacts.clipVisionPath)
			if err != nil {
				return nil, err
			}
			rt.imgProj, err = LoadWanImageProjector(artifacts.denoiserPath)
			if err != nil {
				return nil, err
			}
		}
		if artifacts.mode == WanConditioningCamera && config.HasCameraAdapter {
			rt.camAdapter, err = LoadWanCamAdapter(artifacts.denoiserPath)
			if err != nil {
				return nil, err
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
	defer func() { err = errors.Join(err, r.depthSession.ReleaseStageMemory()) }()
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
		cond := &WanConditioningRequest{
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
		cond := &WanConditioningRequest{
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

func (r *WanRuntime) Reset(request WanRequest) error {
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
	if err := r.admitGeometry(request, r.generator.Geometry()); err != nil {
		return err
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
	video, err := r.write(ctx, request.Format, request.ClipFinish, SignedUnitPixels, func(sink VideoFrameSink) error {
		return r.draw(ctx, request, sink)
	})
	if err == nil {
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

func (r *WanRuntime) ensureEncoder() error {
	if r.vaeEncoder != nil {
		return nil
	}
	metadata, err := readWanCatalog(r.artifacts.vaePath)
	if err != nil {
		return err
	}
	plan, err := CompileVAEEncoderPlan(metadata)
	if err != nil {
		return err
	}
	r.vaeEncoder, err = newVAEEncoderCUDASession(r.artifacts.vaePath, plan, device.DefaultOrdinal())
	if err == nil {
		r.vaeEncoder.codec.adoptLibrary(libraryClipValues)
	}
	return err
}

// draw denoises a resolved request's clip and decodes its frames into sink.
func (r *WanRuntime) draw(ctx context.Context, request WanRequest, sink VideoFrameSink) error {
	input := request.denoise()
	if request.Conditioning != nil {
		visual := *request.Conditioning
		visual.Profile = r.profile.codecProfile()
		visual.Width, visual.Height, visual.Frames = request.Width, request.Height, request.Frames
		cond, err := r.visualMemo.conditioning(visual, func() (WanConditioning, error) {
			if err := r.ensureEncoder(); err != nil {
				return WanConditioning{}, err
			}
			return r.vaeEncoder.conditioning(ctx, visual)
		})
		if err != nil {
			return err
		}
		input.ConditioningLatent = cond.ModelInput
		if r.generator.denoiser.Program.Config.HasImageBranch {
			var imgTokens []float32
			if visual.CLIPVisionPath != "" && len(visual.StartImagePNG) > 0 {
				var err error
				imgTokens, err = r.visualMemo.clipTokens(visual.CLIPVisionPath, r.artifacts.denoiserPath, visual.StartImagePNG, func() ([]float32, error) {
					if r.clipEncoder == nil {
						var err error
						r.clipEncoder, err = vitencoder.LoadCLIPVision(visual.CLIPVisionPath)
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
					penultimate, err := r.clipEncoder.ReadPenultimate(ctx, device.DefaultOrdinal(), visual.StartImagePNG)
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
			input.CondContext = slices.Concat(imgTokens, input.CondContext)
			input.UncondContext = slices.Concat(imgTokens, input.UncondContext)
		}
		if r.generator.denoiser.Program.Config.HasCameraAdapter && visual.CameraMove != "" {
			speed := visual.CameraSpeed
			if speed == 0 {
				speed = 1.0
			}
			var err error
			input.CameraBias, err = r.visualMemo.cameraBias(r.artifacts.denoiserPath, visual.CameraMove, speed, request.Width, request.Height, request.Frames, func() ([]float32, error) {
				if r.camAdapter == nil {
					var err error
					r.camAdapter, err = LoadWanCamAdapter(r.artifacts.denoiserPath)
					if err != nil {
						return nil, err
					}
				}
				camEmb, err := WanCameraEmbedding(visual.CameraMove, request.Width, request.Height, request.Frames, speed)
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
	_, err := r.generator.Generate(ctx, input, sink)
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

func (r *WanRuntime) Close() error {
	if r == nil {
		return nil
	}
	r.clipEncoder, r.imgProj = nil, nil
	return errors.Join(closeField(&r.camAdapter), closeField(&r.depthCard), closeField(&r.depthSession),
		closeField(&r.vaeEncoder), closeField(&r.generator), releaseHeld(&r.held))
}

func RegisterWanRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *WanRuntime) error {
	if model == nil || model.generator == nil {
		return errors.New("latent video: incomplete Wan runtime binding")
	}
	return registerWanRuntime(runtime, modelID, model.Generate)
}

// LiveEditRuntime retains source codec, denoiser history graphs, and decoder.
type LiveEditRuntime struct{ editSession }

// LiveEdit and the causal student own the same denoiser and codec lifetime.
type editSession struct {
	clipSession
	runtime *referenceEditRuntime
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
	config := request.Condition.runtimeConfig(wanDirectory, editCheckpoint, profile, request.Source.shape(), base.NumLayers, device.DefaultOrdinal())
	runtime, err := NewReferenceEditRuntime(config)
	if err != nil {
		return nil, errors.Join(err, release())
	}
	return &LiveEditRuntime{editSession{runtime: runtime, clipSession: clipSession{profile: profile, held: release}}}, nil
}

func (r *LiveEditRuntime) Reset(ReferenceEditRequest) error {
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
	video, err := r.write(ctx, condition.Format, condition.ClipFinish, UnitPixels, func(sink VideoFrameSink) error {
		_, err := r.runtime.Run(ctx, editInputs{
			text: condition.TextContext, seed: condition.Seed, source: request.Source.Pixels, initialNoise: condition.InitialNoise,
		}, sink)
		return err
	})
	if err == nil {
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

func (r *LiveEditRuntime) Close() error {
	if r == nil {
		return nil
	}
	return r.editSession.close()
}

func (r *editSession) close() error {
	return errors.Join(closeField(&r.runtime), releaseHeld(&r.held))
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
	if err := ctx.Err(); err != nil {
		return Profile{}, err
	}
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
