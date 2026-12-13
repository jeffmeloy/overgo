package latentvideo

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/workflowruntime"
)

// chunkCausalSampler names the sampler a chunk-causal model's clip ran, as its preset records it.
const chunkCausalSampler = "chunk-causal flow"

// WanStudentRuntime serves a few-step student of Wan as a text-to-video model: a prompt-form Wan request runs through
// the chunk-causal runtime under the student's policy, its prompt read by the base's text encoder on the card and
// projected by the student's own projection. It is compiled for one clip's geometry, and a request of another is
// refused at Reset, so its director loads one for it.
type WanStudentRuntime struct {
	runtime         *referenceEditRuntime
	profile         Profile
	text            TextConditioningSpec
	encoder         string
	projection      projectionWeights
	projectionBytes int64
	memo            wanConditioning
	held            func() error
	runs            int
	// attention is the NAG the student's blocks were compiled with, which a request asks through its nag preset;
	// a request asking other is refused at Reset, so its director loads a runtime for it.
	attention sampling.NormalizedAttention
}

// LoadWanStudentRuntime loads the student in path for the clip a request asks, its omitted parameters the profile's.
func LoadWanStudentRuntime(ctx context.Context, store artifact.Repository, path string, program recipe.Program, request WanRequest) (*WanStudentRuntime, error) {
	profile, err := readProgramProfile(ctx, store, program)
	if err != nil {
		return nil, err
	}
	// A request the student does not run as it asks is refused before any of its files is read.
	if request, err = resolveStudentRequest(profile, request); err != nil {
		return nil, err
	}
	student, err := resolveWanStudent(path)
	if err != nil {
		return nil, err
	}
	volume, err := media.DownsampledVolume(request.Frames, request.Height, request.Width, profile.Policy.VAEStride)
	if err != nil {
		return nil, err
	}
	if err := student.policy.admitLatentFrames(volume.Frames); err != nil {
		return nil, err
	}
	config, err := LoadDenoiserConfig(student.base, profile.Policy)
	if err != nil {
		return nil, err
	}
	schedule, err := chunkCausalSchedule(student.policy, profile)
	if err != nil {
		return nil, err
	}
	release, err := ownModelDirectories(nil, path, student.base)
	if err != nil {
		return nil, err
	}
	text := WanTextConditioningSpec(student.base, config.TextLen)
	text.Card = true
	named, _, err := text.content(nil, false)
	if err != nil {
		return nil, errors.Join(err, release())
	}
	runtime, err := NewReferenceEditRuntime(ReferenceEditRuntimeConfig{
		WanDirectory: student.base, EditCheckpoint: student.checkpoint, Policy: profile.Policy, LatentStats: profile.LatentStats,
		Source:         SourceVideoShape{Channels: media.RGBChannels, Frames: request.Frames, Height: request.Height, Width: request.Width},
		FramesPerChunk: schedule.FramesPerChunk, LocalAttentionFrames: schedule.LocalAttention,
		Timesteps: schedule.Timesteps, Sigmas: schedule.Sigmas, ContextTimestep: schedule.ContextTimestep, Warp: schedule.Warp,
		Layers: config.NumLayers, DeviceOrdinal: device.DefaultOrdinal(), CodecLibrary: true, Attention: request.Guidance.Attention,
	})
	if err != nil {
		return nil, errors.Join(err, release())
	}
	projection, projectionBytes, err := runtime.checkpoint.loadTextProjection()
	if err != nil {
		return nil, errors.Join(err, runtime.Close(), release())
	}
	// The student's projection is not the base's, so its contexts are kept under its checkpoint too.
	return &WanStudentRuntime{
		runtime: runtime, profile: profile, text: text, encoder: named + "\x00" + student.checkpoint,
		projection: projection, projectionBytes: projectionBytes, attention: request.Guidance.Attention, held: release,
	}, nil
}

// resolveStudentRequest guides a request by the student's NAG where a person gives a negative prompt and states no
// guidance of its own (profileEntry.StudentNegativeGuidance), fills what it leaves unset from the student's generation
// in its profile, and refuses one the student does not run as it asks: one naming a preset, which a student has none
// of, one with no prompt, one with steps, a shift or a guidance scale other than the student's own, which its
// distillation fixed, or with any guidance but NAG, which guides its attention and reads no unconditioned pass. The
// negative prompt the profile fills where none is given (withGeneration) guides nothing.
func resolveStudentRequest(profile Profile, request WanRequest) (WanRequest, error) {
	if request.Preset != "" {
		return WanRequest{}, fmt.Errorf("latent video: a few-step student has no presets, asked %q", request.Preset)
	}
	if request.NegativePrompt != "" && request.Guidance == (sampling.Guidance{}) {
		entry, err := declaredEntry()
		if err != nil {
			return WanRequest{}, err
		}
		if entry.StudentNegativeGuidance != nil {
			request.Guidance = sampling.Guidance{Attention: *entry.StudentNegativeGuidance}
		}
	}
	request = request.withGeneration(profile.Generation)
	generation := profile.Generation
	if !request.PromptForm() {
		return WanRequest{}, errors.New("latent video: a few-step student is asked by prompt")
	}
	if !checked.Equal(request.Steps, generation.Steps) || !checked.Equal(request.Shift, generation.Shift) || !checked.Equal(request.GuideScale, generation.GuideScale) {
		return WanRequest{}, fmt.Errorf("latent video: the student runs %d steps at shift %g unguided, asked %d at shift %g with guidance %g",
			generation.Steps, generation.Shift, request.Steps, request.Shift, request.GuideScale)
	}
	if request.Guidance != (sampling.Guidance{Attention: request.Guidance.Attention}) {
		return WanRequest{}, errors.New("latent video: the student runs unguided, so of guidance it reads NAG alone, which guides its attention")
	}
	return request, request.Guidance.Validate()
}

// Reset admits a request of the geometry and the NAG the runtime was compiled for.
func (r *WanStudentRuntime) Reset(_ context.Context, request WanRequest) error {
	if r == nil || r.runtime == nil {
		return errors.New("latent video: student runtime is closed")
	}
	request, err := resolveStudentRequest(r.profile, request)
	if err != nil {
		return err
	}
	volume, err := media.DownsampledVolume(request.Frames, request.Height, request.Width, r.profile.Policy.VAEStride)
	if err != nil {
		return err
	}
	latent := r.runtime.editPlan.Latent
	if !checked.Equal(media.VolumeGeometry{Frames: latent.LatentFrames, Height: latent.LatentHeight, Width: latent.LatentWidth}, volume) {
		return fmt.Errorf("latent video: request differs from the resident student's geometry (%w)", capabilityruntime.ErrResidentRefuses)
	}
	if request.Guidance.Attention != r.attention {
		return fmt.Errorf("latent video: request differs from the resident student's NAG (%w)", capabilityruntime.ErrResidentRefuses)
	}
	return nil
}

// Generate draws the clip a prompt-form request asks, the prompt's context the one kept for it where a request before
// asked it, and under NAG the negative prompt's beside it.
func (r *WanStudentRuntime) Generate(ctx context.Context, request WanRequest) (EncodedVideo, error) {
	if r == nil || r.runtime == nil {
		return EncodedVideo{}, errors.New("latent video: student runtime is closed")
	}
	request, err := resolveStudentRequest(r.profile, request)
	if err != nil {
		return EncodedVideo{}, err
	}
	if request.Guidance.Attention != r.attention {
		return EncodedVideo{}, fmt.Errorf("latent video: request differs from the resident student's NAG (%w)", capabilityruntime.ErrResidentRefuses)
	}
	prompts := []string{request.Prompt}
	if r.attention.On() {
		prompts = append(prompts, request.NegativePrompt)
	}
	contexts, err := r.memo.recall(r.encoder, prompts, func(prompts []string) ([][]float32, error) {
		conditioned, err := textConditioningsWithWeights(ctx, r.text, r.projection, r.projectionBytes, prompts...)
		contexts := make([][]float32, len(conditioned))
		for index, result := range conditioned {
			contexts[index] = result.Context
		}
		return contexts, err
	})
	if err != nil {
		return EncodedVideo{}, err
	}
	encoder, err := newServedEncoder(ctx, request.Format, request.ClipFinish, r.profile.SampleFPS, SignedUnitPixels)
	if err != nil {
		return EncodedVideo{}, err
	}
	var negative []float32
	if r.attention.On() {
		negative = contexts[1]
	}
	video, err := writeClip(ctx, encoder, func(sink VideoFrameSink) error {
		_, err := r.runtime.RunGuided(ctx, contexts[0], negative, int64(request.Seed), nil, nil, sink)
		return err
	})
	if err == nil {
		r.runs++
		video.ResidentRun = r.runs
		video.Preset = media.Preset{Width: request.Width, Height: request.Height, Frames: request.Frames, Steps: request.Steps,
			Guidance: request.GuideScale, Sampler: chunkCausalSampler, Shift: request.Shift}
	}
	return video, err
}

// PeakDeviceBytes reports the largest peak the resident device sessions record in their allocation ledgers.
func (r *WanStudentRuntime) PeakDeviceBytes() (uint64, error) {
	if r == nil || r.runtime == nil {
		return 0, errors.New("latent video: student runtime is closed")
	}
	return peakAcrossSessions(r.runtime.denoiser, r.runtime.decoder)
}

// Close gives the student's sessions back to the card; a closed runtime holds none.
func (r *WanStudentRuntime) Close(context.Context) error {
	if r == nil {
		return nil
	}
	return closeHeldRuntime(&r.runtime, &r.held)
}

// RegisterWanStudentRuntime binds the student's generation to the stages of the generation definition Wan has; a
// runtime closed or never loaded refuses each request (Generate).
func RegisterWanStudentRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *WanStudentRuntime) error {
	return registerWanRuntime(runtime, modelID, model.Generate)
}
