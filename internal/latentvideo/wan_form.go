package latentvideo

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/heldfile"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
)

// referenceEncoderConfig carries the two published umT5 encoder-config
// facts the Wan checkpoint cannot carry (relative_attention_max_distance
// and layer_norm_epsilon); the encoder's geometry derives from its tensor
// shapes.
var referenceEncoderConfig = encoderConfig{RelativeMaxDistance: 128, NormEps: 1e-6}

// referenceNegativePrompt is the reference implementation's default
// negative prompt (wan/configs/shared_config.py, sample_neg_prompt): the
// unconditional branch of a prompt-form request that names no negative
// prompt of its own.
const referenceNegativePrompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

// The reference artifact names inside a Wan model directory that the text
// pipeline reads beside the denoiser: the umT5 encoder checkpoint and the
// HF tokenizer directory.
const (
	wanEncoderCheckpoint = "models_t5_umt5-xxl-enc-bf16.pth"
	wanTokenizerDir      = "google/umt5-xxl"
	// tokenizerTable and tokenizerRoles are the two files of the tokenizer
	// directory the pipeline reads: the unigram table and its special tokens.
	tokenizerTable = "tokenizer.json"
	tokenizerRoles = "special_tokens_map.json"
)

// textPipelineDirectory returns the Wan model directory holding the text
// pipeline that modelDirectory conditions through: its own, its base beside it
// for a LiveEdit model, or its resolved base for a Wan student.
func textPipelineDirectory(modelDirectory string) (string, error) {
	if IsLiveEdit(modelDirectory) {
		wan, _ := LiveEditArtifacts(modelDirectory)
		return wan, nil
	}
	if IsWanStudent(modelDirectory) {
		student, err := resolveWanStudent(modelDirectory)
		if err != nil {
			return "", err
		}
		return student.base, nil
	}
	return modelDirectory, nil
}

// TextPipelineFiles lists the files a video model's text pipeline reads beside
// its model's inventory: the umT5 encoder checkpoint and the tokenizer's table
// and special-token map in the Wan directory it conditions through.
func TextPipelineFiles(modelDirectory string) ([]string, error) {
	directory, err := textPipelineDirectory(modelDirectory)
	if err != nil {
		return nil, err
	}
	return WanTextConditioningSpec(directory, 1).files(), nil
}

// Beside lists the files a Wan or Wan-student request reads beside its model's
// inventory: the text pipeline's checkpoint and tokenizer (plus the selected
// diffusion checkpoint and CLIP vision encoder on an official Wan directory)
// for a prompt-form request, and none for a tensor-form request that brings
// its own contexts.
func (request WanRequest) Beside(modelDirectory string) ([]string, error) {
	if !request.PromptForm() {
		return nil, nil
	}
	if IsWanOfficial(modelDirectory) {
		art, err := resolveWanArtifacts(modelDirectory, request)
		if err != nil {
			return nil, err
		}
		files := []string{art.denoiserPath, art.textEncoderPath}
		if art.clipVisionPath != "" {
			files = append(files, art.clipVisionPath)
		}
		if art.depthModelPath != "" {
			files = append(files, art.depthModelPath)
		}
		return files, nil
	}
	return TextPipelineFiles(modelDirectory)
}

// Beside lists the files a LiveEdit request reads beside its model's inventory:
// the base model's text pipeline for a clip-form request, and none for a
// resolved request that brings its own context.
func (request ReferenceEditRequest) Beside(modelDirectory string) ([]string, error) {
	if !request.ClipForm() {
		return nil, nil
	}
	return TextPipelineFiles(modelDirectory)
}

// ownModelDirectories acquires heldfile ownership over each non-empty directory
// in directories through held (heldfile.Session where nil), releasing every
// acquired directory on failure or when the returned release runs.
func ownModelDirectories(held *heldfile.Set, directories ...string) (func() error, error) {
	if held == nil {
		held = heldfile.Session
	}
	var releases []func() error
	releaseAll := func() error {
		var err error
		for _, release := range slices.Backward(releases) {
			err = errors.Join(err, release())
		}
		return err
	}
	for _, directory := range directories {
		if directory == "" {
			continue
		}
		release, err := held.Own(directory)
		if err != nil {
			return nil, errors.Join(err, releaseAll())
		}
		releases = append(releases, release)
	}
	return releaseAll, nil
}

// WanTextConditioningSpec locates the text pipeline inside a Wan model
// directory at the denoiser's context length: the tokenizer, the encoder
// checkpoint, and the denoiser's own text projection.
func WanTextConditioningSpec(modelDirectory string, textLen int) TextConditioningSpec {
	if IsWanOfficial(modelDirectory) {
		return TextConditioningSpec{
			EncoderCheckpoint:   filepath.Join(modelDirectory, filepath.FromSlash(officialUMT5Rel)),
			ProjectionDir:       officialDefaultDenoiser(modelDirectory),
			SequenceLength:      textLen,
			RelativeMaxDistance: referenceEncoderConfig.RelativeMaxDistance,
			NormEps:             referenceEncoderConfig.NormEps,
		}
	}
	return TextConditioningSpec{
		TokenizerDir:        filepath.Join(modelDirectory, filepath.FromSlash(wanTokenizerDir)),
		EncoderCheckpoint:   filepath.Join(modelDirectory, wanEncoderCheckpoint),
		ProjectionDir:       modelDirectory,
		SequenceLength:      textLen,
		RelativeMaxDistance: referenceEncoderConfig.RelativeMaxDistance,
		NormEps:             referenceEncoderConfig.NormEps,
	}
}

// PromptForm reports whether the request conditions through prompts
// rather than resident contexts: the page form, which the runtime
// resolves through the model's own text pipeline.
func (request WanRequest) PromptForm() bool {
	return request.Prompt != "" && len(request.CondContext) == 0 && len(request.UncondContext) == 0
}

// ValidateWanRequestForm admits a complete tensor-form request or the
// prompt form: a prompt without contexts, each generation parameter either
// given or left at zero for the profile's generation policy, and neither
// an initial sample nor a noise plan, which the runtime compiles from the
// seed on its device. Either form names a clip format or leaves it to GIF.
func ValidateWanRequestForm(request WanRequest) error {
	if err := errors.Join(request.Format.Validate(), request.ClipFinish.Validate()); err != nil {
		return err
	}
	if !request.PromptForm() {
		return validateWanRequest(request)
	}
	for _, value := range []int{request.Frames, request.Width, request.Height, request.Steps} {
		if value < 0 {
			return errors.New("latent video: negative Wan generation parameter")
		}
	}
	for _, value := range []float64{request.Shift, request.GuideScale, request.CameraSpeed} {
		if value < 0 || math.IsNaN(value) || math.IsInf(value, 0) {
			return errors.New("latent video: invalid Wan generation parameter")
		}
	}
	if request.CameraMove != "" {
		if _, err := lookupWanCameraMove(request.CameraMove); err != nil {
			return err
		}
	}
	if len(request.InitialSample) != 0 || request.Noise != (sampling.CounterNoisePlan{}) {
		return errors.New("latent video: a prompt-form Wan request carries no sample or noise plan")
	}
	if request.SourceClip != (artifact.ID{}) && request.ControlClip != (artifact.ID{}) {
		return errors.New("latent video: specify either source_clip or control_clip, not both")
	}
	if mode := wanRequestMode(request); mode == WanConditioningCamera {
		if request.EndImage != (artifact.ID{}) || request.SourceClip != (artifact.ID{}) || request.ControlClip != (artifact.ID{}) {
			return errors.New("latent video: camera workflow takes start_image, camera_move, and camera_speed only")
		}
	} else if mode == WanConditioningControl && request.EndImage != (artifact.ID{}) {
		return errors.New("latent video: end_image is not supported with control clips")
	}
	if request.EndImage != (artifact.ID{}) && request.StartImage == (artifact.ID{}) {
		return errors.New("latent video: end_image requires start_image")
	}
	filled, err := request.withPreset()
	if err != nil {
		return err
	}
	if _, err := resolveWanSampling(filled.Sampler, filled.Schedule); err != nil {
		return err
	}
	return filled.Guidance.Validate()
}

// withGeneration fills every generation parameter the request leaves at
// zero from the profile's generation policy, and a prompt-form request's
// missing negative prompt from the reference default; a page request
// names only what it changes.
func (request WanRequest) withGeneration(policy generationPolicy) WanRequest {
	if request.Frames == 0 {
		request.Frames = policy.Frames
	}
	if request.Width == 0 {
		request.Width = policy.Width
	}
	if request.Height == 0 {
		request.Height = policy.Height
	}
	if request.Steps == 0 {
		request.Steps = policy.Steps
	}
	if request.Shift == 0 {
		request.Shift = policy.Shift
	}
	if request.GuideScale == 0 {
		request.GuideScale = policy.GuideScale
	}
	if request.Sampler == "" {
		request.Sampler = policy.Sampler
	}
	if request.Schedule == "" {
		request.Schedule = policy.Schedule
	}
	if request.Guidance == (sampling.Guidance{}) {
		request.Guidance = policy.Guidance
	}
	if request.Seed == 0 {
		request.Seed = policy.Seed
	}
	request.EightBitAttention = request.EightBitAttention || policy.EightBitAttention
	if request.PromptForm() && request.NegativePrompt == "" {
		request.NegativePrompt = referenceNegativePrompt
	}
	return request
}

// wanContextsHeld is how many context values the Wan text cache holds beside its kept prompts: about thirty contexts
// of 512 tokens at umT5's 4,096, a quarter of a gigabyte of host memory.
const wanContextsHeld = 1 << 26

// wanConditioning keeps prompts' contexts in the shared text cache (media.ConditioningCache) under the bytes they were
// made from, so a repeated prompt, or the standard negative prompt beside a new one, does not stream the CPU encoder
// again, and a prompt after a changed encoder or tokenizer does.
type wanConditioning struct {
	cache     media.ConditioningCache
	proj      *projectionWeights
	projBytes int64
}

// contexts gives a prompt-form request's contexts: the cache's for each prompt it holds under the pipeline's bytes,
// and the pipeline's own for the others, which the cache then holds.
func (memo *wanConditioning) contexts(ctx context.Context, spec TextConditioningSpec, request WanRequest) (cond, uncond []float32, err error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	naming := processmeasure.Stage(ctx, "text pipeline named")
	content, _, err := spec.content(nil, false)
	naming()
	if err != nil {
		return nil, nil, err
	}
	contexts, err := memo.projected(ctx, spec, content, []string{request.Prompt, request.NegativePrompt})
	if err != nil {
		return nil, nil, err
	}
	return contexts[0], contexts[1], nil
}

// projected uses the session's projection for every miss. A student supplies
// its own weights and includes their checkpoint in the cache identity.
func (memo *wanConditioning) projected(ctx context.Context, spec TextConditioningSpec, identity string, prompts []string) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return memo.recall(identity, prompts, func(prompts []string) ([][]float32, error) {
		if memo.proj == nil {
			weights, sourceBytes, err := loadProjectionWeights(spec.ProjectionDir)
			if err != nil {
				return nil, err
			}
			memo.proj = &weights
			memo.projBytes = sourceBytes
		}
		conditioned, err := textConditioningsWithWeights(ctx, spec, *memo.proj, memo.projBytes, prompts...)
		if err != nil {
			return nil, err
		}
		out := make([][]float32, len(conditioned))
		for index, result := range conditioned {
			out[index] = result.Context
		}
		return out, nil
	})
}

// recall gives each prompt's context under the encoder: the cache's where it holds one, and otherwise what encode
// makes of the prompts it does not hold, in one pass, which the cache then holds. The empty and the standard negative
// prompts are kept.
func (memo *wanConditioning) recall(encoder string, prompts []string, encode func([]string) ([][]float32, error)) ([][]float32, error) {
	if memo.cache.Limit == 0 {
		memo.cache = media.ConditioningCache{Limit: wanContextsHeld, Kept: []string{"", referenceNegativePrompt}}
	}
	contexts := make([][]float32, len(prompts))
	var missing []string
	for index, prompt := range prompts {
		if held, ok := memo.cache.Lookup(encoder, prompt); ok {
			contexts[index] = held
		} else if !slices.Contains(missing, prompt) {
			missing = append(missing, prompt)
		}
	}
	if len(missing) == 0 {
		return contexts, nil
	}
	encoded, err := encode(missing)
	if err != nil {
		return nil, err
	}
	for index, prompt := range prompts {
		if contexts[index] == nil {
			contexts[index] = encoded[slices.Index(missing, prompt)]
		}
	}
	for position, prompt := range missing {
		memo.cache.Store(encoder, prompt, encoded[position])
	}
	return contexts, nil
}
