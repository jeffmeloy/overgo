package latentvideo

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"sync"

	"overgo/internal/cuda/driver"
	"overgo/internal/devicebudget"
	"overgo/internal/devicestats"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
)

// GeneratorConfig: fixed artifact, geometry, precision, and device binding.
type GeneratorConfig struct {
	ModelDirectory string
	// VAEPath overrides AutoencoderWeights(ModelDirectory) when the denoiser
	// path points directly to a standalone safetensors checkpoint (such as
	// ComfyUI's repackaged Wan 2.1 Fun files).
	VAEPath       string
	Policy        DenoiserPolicy
	LatentStats   VAELatentStats
	Frames        int
	Width         int
	Height        int
	Precision     DenoiserPrecision
	DeviceOrdinal int
	// CodecLibrary has the autoencoder convolve a clip large enough to repay
	// it through cuDNN, on a machine that has it (libraryRoute).
	CodecLibrary bool
}

// GenerateRequest: one conditioned trajectory and streamed clip publication.
type GenerateRequest struct {
	Steps      int
	Shift      float64
	GuideScale float64
	Sampler    string
	Schedule   string
	// Guidance is how the guidance varies over the steps (sampling.Guidance).
	Guidance           sampling.Guidance
	CondContext        []float32
	UncondContext      []float32
	ConditioningLatent []float32
	CameraBias         []float32
	InitialSample      []float32
	Noise              sampling.CounterNoisePlan
	Sink               VideoFrameSink
	StepHook           func(step int, timestep int64)
}

// GenerationResult: output plus cumulative resident-session evidence.
type GenerationResult struct {
	Denoise       denoiseResult
	Decode        VAEDecodeStats
	DenoiseMemory devicestats.MemoryStats
	DecodeMemory  devicestats.MemoryStats
	Execution     devicestats.ExecutionStats
	WeightBytes   uint64
}

// Generator: one resident Wan denoiser and causal VAE pair.
type Generator struct {
	mu sync.Mutex

	geometry        LatentGeometry
	contextElements int
	// eightBitAttention is whether its denoiser computes attention in 8 bits (DenoiserPrecision.EightBitAttention).
	eightBitAttention bool
	stats             VAELatentStats
	denoiser          *DenoiserCUDASession
	decoder           *vaeDecoderCUDASession
	branches          map[[sha256.Size]byte]any
}

// NewGenerator: compile and upload both production stages once.
func NewGenerator(config GeneratorConfig) (generator *Generator, err error) {
	if config.ModelDirectory == "" {
		return nil, errors.New("latent video generator: model directory is empty")
	}
	denoiserConfig, err := LoadDenoiserConfig(config.ModelDirectory, config.Policy)
	if err != nil {
		return nil, err
	}
	weights, err := openDenoiserWeights(config.ModelDirectory, denoiserConfig)
	if err != nil {
		return nil, err
	}
	// The session decodes each tensor from the open source as it uploads it.
	defer func() { err = errors.Join(err, weights.Close()) }()
	geometry, err := denoiserConfig.CompileLatentGeometry(config.Frames, config.Width, config.Height)
	if err != nil {
		return nil, err
	}
	program, err := compileDenoiserProgram(denoiserConfig, weights, geometry, config.Precision, denoiserHistory{}, sampling.NormalizedAttention{})
	if err != nil {
		return nil, err
	}
	denoiser, err := NewDenoiserCUDASession(program, config.DeviceOrdinal)
	if err != nil {
		return nil, err
	}
	generator = &Generator{
		geometry: geometry, contextElements: denoiserConfig.TextLen * denoiserConfig.Dim,
		eightBitAttention: config.Precision.EightBitAttention, stats: config.LatentStats, denoiser: denoiser,
		branches: make(map[[sha256.Size]byte]any, tensor.PairedExtent),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, generator.Close())
			generator = nil
		}
	}()
	checkpoint := cmp.Or(config.VAEPath, AutoencoderWeights(config.ModelDirectory))
	metadata, err := readWanCatalog(checkpoint)
	if err != nil {
		return generator, err
	}
	plan, err := CompileVAEDecoderPlan(metadata)
	if err != nil {
		return generator, err
	}
	if generator.decoder, err = NewVAEDecoderCUDASession(checkpoint, plan, config.DeviceOrdinal); err == nil && config.CodecLibrary {
		generator.decoder.adoptLibrary(libraryClipValues)
	}
	return generator, err
}

// Geometry: immutable compiled latent geometry.
func (g *Generator) Geometry() LatentGeometry { return g.geometry }

// Generate: denoise then stream decoded frames; sessions remain resident.
func (g *Generator) Generate(ctx context.Context, request GenerateRequest) (result GenerationResult, err error) {
	if g == nil {
		return result, errors.New("latent video generator: closed")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.denoiser == nil || g.decoder == nil {
		return result, errors.New("latent video generator: closed")
	}
	if request.Sink == nil {
		return result, errors.New("latent video generator: frame sink is nil")
	}

	ctx = cmp.Or(ctx, context.Background())
	denoised := processmeasure.Stage(ctx, "clip denoised")
	result.Denoise, err = g.denoiser.Program.DenoiseWithBackend(ctx, g, DenoiseRequest{
		Steps: request.Steps, Shift: request.Shift, GuideScale: request.GuideScale,
		Sampler: request.Sampler, Schedule: request.Schedule, Guidance: request.Guidance,
		CondContext: request.CondContext, UncondContext: request.UncondContext,
		ConditioningLatent: request.ConditioningLatent, CameraBias: request.CameraBias,
		InitialSample: request.InitialSample, Noise: request.Noise, StepHook: request.StepHook,
	})
	denoised()
	if err == nil {
		result.DenoiseMemory, err = g.denoiser.MemoryStats()
	}
	if err == nil {
		result.Execution, err = g.denoiser.ExecutionStats()
	}
	// The denoiser's run memory is given back before the decode grows the autoencoder's workspace beside it, and on
	// every exit of the denoise, a cancelled one among them.
	// Under a cap, return both prompt projection leases to the pool before
	// trimming it. The decoder can then use these bytes for upsampling.
	if budget, budgetErr := devicebudget.Declared(); budgetErr != nil {
		err = errors.Join(err, budgetErr)
	} else if budget != 0 {
		clear(g.branches)
		err = errors.Join(err, g.denoiser.ReleaseRequestResources())
	}
	if err = errors.Join(err, g.denoiser.cuda.ReleaseStageMemory()); err != nil {
		return result, err
	}
	decoded := processmeasure.Stage(ctx, "clip decoded")
	result.Decode, err = g.decoder.DecodeContext(
		ctx, g.stats, result.Denoise.Latent,
		g.geometry.LatentFrames, g.geometry.LatentHeight, g.geometry.LatentWidth,
		request.Sink,
	)
	decoded()
	// The workspace goes back on every exit of the decode, a cancelled one among them, not at the next request.
	if err == nil {
		result.DecodeMemory, err = g.decoder.MemoryStats()
	}
	result.WeightBytes = g.denoiser.WeightBytes + g.decoder.WeightBytes
	return result, errors.Join(err, g.decoder.releaseWorkspace())
}

// ProjectBranchContexts retains a complete guidance pair across requests.
// Invalidate a changed pair before returning either handle to its consumer.
func (g *Generator) ProjectBranchContexts(ctx context.Context, conditional, unconditional []float32) (any, any, error) {
	condKey := sha256.Sum256(driver.Bytes(conditional))
	uncondKey := sha256.Sum256(driver.Bytes(unconditional))
	cond, condOK := g.branches[condKey]
	uncond, uncondOK := g.branches[uncondKey]
	contexts := tensor.PairedExtent
	if condKey == uncondKey {
		contexts = tensor.SingletonExtent
	}
	if condOK && uncondOK && len(g.branches) == contexts {
		return cond, uncond, nil
	}
	if err := g.denoiser.ReleaseRequestResources(); err != nil {
		return nil, nil, err
	}
	clear(g.branches)
	cond, err := g.denoiser.projectBranchContext(ctx, conditional)
	if err != nil {
		return nil, nil, err
	}
	uncond = cond
	if uncondKey != condKey {
		uncond, err = g.denoiser.projectBranchContext(ctx, unconditional)
		if err != nil {
			return nil, nil, errors.Join(err, g.denoiser.ReleaseRequestResources())
		}
	}
	g.branches[condKey], g.branches[uncondKey] = cond, uncond
	return cond, uncond, nil
}

// ForwardHead: delegate into the retained denoiser graph.
func (g *Generator) ForwardHead(ctx context.Context, patchTokens, blockE, headE []float32, branch any) ([]float32, error) {
	return g.denoiser.ForwardHead(ctx, patchTokens, blockE, headE, branch)
}

// ForwardHeadWithSkip delegates paired conditional and skip-layer passes into the retained denoiser session.
func (g *Generator) ForwardHeadWithSkip(ctx context.Context, patchTokens, blockE, headE []float32, branch any, skipBlocks []int) ([]float32, []float32, error) {
	return g.denoiser.ForwardHeadWithSkip(ctx, patchTokens, blockE, headE, branch, skipBlocks)
}

// SetCameraBias delegates camera-adapter patch bias upload into the retained denoiser session.
func (g *Generator) SetCameraBias(ctx context.Context, bias []float32) error {
	return g.denoiser.SetCameraBias(ctx, bias)
}

// Close: release both resident stages.
func (g *Generator) Close() error {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	var errs []error
	if g.decoder != nil {
		errs = append(errs, g.decoder.Close())
		g.decoder = nil
	}
	if g.denoiser != nil {
		errs = append(errs, g.denoiser.Close())
		g.denoiser = nil
	}
	clear(g.branches)
	return errors.Join(errs...)
}
