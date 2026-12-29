package projector

import (
	"context"
	"fmt"
	"sync"

	"overgo/internal/gguf"
	"overgo/internal/recipe"
)

type projectorDescriptor struct {
	kind  string
	media []recipe.DataKind
	open  func(context.Context, *gguf.File, OpenOptions) (Projector, error)
}

type fileRunner interface {
	Projector
	setCUDA(*projectorCUDA)
}

type runnerPrompts[T any] struct {
	media   []recipe.DataKind
	compile func(T) promptDispatch
}

// A route reads and validates its spec and prepares any host weights and
// graphs before device allocation. Prompt plans capture the admitted profile.
func describeProjector[S any, T fileRunner](
	label string,
	read func(*gguf.File) (S, error),
	prepare func(context.Context, projectorResources, S, OpenOptions) (T, []string, error),
	prompts runnerPrompts[T],
	optional ...string,
) projectorDescriptor {
	return projectorDescriptor{media: prompts.media, open: func(ctx context.Context, file *gguf.File, options OpenOptions) (Projector, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		spec, err := read(file)
		if err != nil {
			return nil, err
		}
		runner, names, err := prepare(ctx, projectorResources{file: file}, spec, options)
		if err != nil {
			return nil, err
		}
		if options.CUDA {
			matrices, _ := any(spec).(matrixTensors)
			cuda, err := openProjectorCUDA(ctx, file, names, optional, options, matrices)
			if err != nil {
				return nil, fmt.Errorf("projector: initialize %s CUDA: %w", label, err)
			}
			runner.setCUDA(cuda)
		}
		if options.MediaPreprocess != nil {
			if target, ok := any(runner).(interface{ setMediaPreprocess(MediaPreprocessProfile) }); ok {
				target.setMediaPreprocess(*options.MediaPreprocess)
			}
		}
		runner.setPrompt(prompts.compile(runner))
		return runner, nil
	}}
}

func catalogRunner[S any, T fileRunner](
	validate func(*gguf.File, S) ([]string, error),
	build func(projectorResources, S) T,
) func(context.Context, projectorResources, S, OpenOptions) (T, []string, error) {
	return func(_ context.Context, resources projectorResources, spec S, _ OpenOptions) (T, []string, error) {
		names, err := validate(resources.file, spec)
		if err != nil {
			var zero T
			return zero, nil, err
		}
		return build(resources, spec), names, nil
	}
}

func dispatchPrograms(images compiledImagePromptProgram, media compiledMediaPromptProgram) promptDispatch {
	dispatch := promptDispatch{video: media.Video, audio: media.Audio, audioSampleRate: media.AudioSampleRate}
	if images.Encode != nil {
		dispatch.memory = &imageMemory{encode: images.Encode}
		images.Encode = dispatch.memory.image
	}
	dispatch.images = images.execute
	if media.History != nil {
		dispatch.media = media.History(images.Encode)
	}
	return dispatch
}

func imagePrompts[T any](images func(T) compiledImagePromptProgram) runnerPrompts[T] {
	return runnerPrompts[T]{[]recipe.DataKind{recipe.DataImage}, func(r T) promptDispatch {
		return dispatchPrograms(images(r), compiledMediaPromptProgram{})
	}}
}

func videoPrompts[T any](images func(T) compiledImagePromptProgram, media func(T) compiledMediaPromptProgram) runnerPrompts[T] {
	return runnerPrompts[T]{[]recipe.DataKind{recipe.DataImage, recipe.DataVideo}, func(r T) promptDispatch {
		return dispatchPrograms(images(r), media(r))
	}}
}

func gemmaPrompts[T any](bind func(T) gemmaPromptSource) runnerPrompts[T] {
	return runnerPrompts[T]{[]recipe.DataKind{recipe.DataImage, recipe.DataAudio, recipe.DataVideo}, func(r T) promptDispatch {
		source := bind(r)
		return dispatchPrograms(compileGemma4ImageProgram(source), compileGemma4MediaProgram(source))
	}}
}

var projectorCatalog = sync.OnceValue(func() map[string]projectorDescriptor {
	catalog := map[string]projectorDescriptor{
		deepSeekOCR2ProjectorType: describeProjector("DeepSeek-OCR-2", readDeepSeekOCR2Spec, prepareDeepSeekOCR2,
			imagePrompts(func(r *deepSeekOCR2Runner) compiledImagePromptProgram {
				return compileDelimitedImagePromptProgram("DeepSeek-OCR-2", DeepSeekOCRImagePad, r.spec.OutputHidden, referenceImageEncoder(r.EncodeImage))
			})),
		deepSeekOCRProjectorType: describeProjector("DeepSeek-OCR", ReadDeepSeekOCRSpec, prepareDeepSeekOCR,
			imagePrompts(func(r *DeepSeekOCRRunner) compiledImagePromptProgram {
				return compileDelimitedImagePromptProgram("DeepSeek-OCR", DeepSeekOCRImagePad, r.spec.OutputHidden, referenceImageEncoder(r.EncodeImage))
			})),
		cogVLMProjectorType: describeProjector("CogVLM", readCogVLMVisionSpec,
			catalogRunner(validateCogVLMVisionCatalog, func(resources projectorResources, spec cogVLMVisionSpec) *cogVLMVisionRunner {
				return &cogVLMVisionRunner{resources, spec, compileVisionAttention(spec.Hidden, spec.Heads)}
			}), imagePrompts(compileCogVLMImagePrompt)),
		gemma3nVisionProjectorType: describeProjector("Gemma 3n", readGemma3nVisionSpec, prepareGemma3nVision, imagePrompts(compileGemma3nVisionImagePrompt)),
		glimmerProjectorType: describeProjector("Muse Glimmer", readGlimmerVision,
			catalogRunner(glimmerVisionCatalog, func(resources projectorResources, spec glimmerVisionSpec) *glimmerVisionRunner {
				return &glimmerVisionRunner{resources, spec}
			}), imagePrompts(glimmerPromptProgram)),
		mimoVLProjectorType: describeProjector("MiMo-VL", readMiMoVLSpec,
			catalogRunner(validateMiMoVLCatalog, func(resources projectorResources, spec miMoVLSpec) *miMoVLRunner {
				return &miMoVLRunner{resources, spec}
			}), imagePrompts(compileMiMoVLImagePrompt)),
		granite4VisionProjectorType: describeProjector("Granite 4 Vision", readGranite4VisionSpec,
			catalogRunner(validateGranite4VisionCatalog, func(resources projectorResources, spec granite4VisionSpec) *granite4VisionRunner {
				return &granite4VisionRunner{resources, spec, compileVisionAttention(spec.Hidden, spec.Heads)}
			}), imagePrompts(compileGranite4VisionImagePrompt)),
		llama4ProjectorType: describeProjector("Llama-4", readLlama4VisionSpec,
			catalogRunner(validateLlama4VisionCatalog, func(resources projectorResources, spec llama4VisionSpec) *llama4VisionRunner {
				return &llama4VisionRunner{resources, spec, compileVisionAttention(spec.Hidden, spec.Heads)}
			}), imagePrompts(compileLlama4VisionImagePrompt)),
		hunyuanVLProjectorType: describeProjector("Hunyuan-VL", readHunyuanVLSpec,
			catalogRunner(validateHunyuanVLCatalog, func(resources projectorResources, spec hunyuanVLSpec) *hunyuanVLRunner {
				return bindRaster(&hunyuanVLRunner{spec: spec}, resources, spec.rasterVisionSpec, rasterBicubic)
			}), imagePrompts(compileHunyuanVLImagePrompt)),
		paddleOCRProjectorType: describeProjector("PaddleOCR", readPaddleOCRSpec,
			catalogRunner(validatePaddleOCRCatalog, func(resources projectorResources, spec paddleOCRSpec) *paddleOCRRunner {
				return bindRaster(&paddleOCRRunner{spec: spec}, resources, spec.rasterVisionSpec, rasterBilinear)
			}), imagePrompts(compilePaddleOCRImagePrompt)),
		qwen2VLProjectorType: describeProjector("Qwen2-VL", readQwen2VLSpec,
			catalogRunner(validateQwen2VLCatalog, func(resources projectorResources, spec qwen2VLSpec) *qwen2VLRunner {
				return &qwen2VLRunner{projectorResources: resources, spec: spec}
			}), videoPrompts(compileQwen2VLImagePrompt, compileQwen2VLMediaPrompt)),
		qwen3VLProjectorType: describeProjector("Qwen3-VL", readQwen3VLSpec,
			catalogRunner(validateQwen3VLCatalog, func(resources projectorResources, spec qwen3VLSpec) *Qwen3VLRunner {
				return &Qwen3VLRunner{projectorResources: resources, spec: spec}
			}), videoPrompts(compileQwen3VLImagePrompt, compileQwen3VLMediaPrompt)),
		gemma4UVProjectorType: describeProjector("Gemma 4", readGemma4Spec,
			catalogRunner(validateGemma4Catalog, func(resources projectorResources, spec gemma4Spec) *Gemma4Runner {
				return &Gemma4Runner{projectorResources: resources, Spec: spec}
			}), gemmaPrompts(gemma4PromptSource), "mm.a.input_projection.weight"),
		gemma4VisionTowerProjectorType: describeProjector("Gemma 4 tower", readGemma4TowerSpec,
			catalogRunner(validateGemma4TowerCatalog, func(resources projectorResources, spec gemma4TowerSpec) *Gemma4TowerRunner {
				return &Gemma4TowerRunner{projectorResources: resources, Spec: spec, audioPlan: newAudioFrontendPlan(spec.Audio)}
			}), gemmaPrompts(gemma4TowerPromptSource)),
	}
	for kind, descriptor := range catalog {
		descriptor.kind = kind
		catalog[kind] = descriptor
	}
	// The unified projector still requires the vision tower even when
	// the artifact's leading declaration names its audio component.
	catalog[gemma4UAProjectorType] = catalog[gemma4UVProjectorType]
	return catalog
})
