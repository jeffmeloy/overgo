package latentvideo

import (
	"context"
	"crypto/sha256"
	"errors"
	"sync"
	"time"

	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/devicestats"
	"overgo/internal/processmeasure"
	"overgo/internal/pytorchzip"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
)

// ReferenceEditRuntimeConfig binds one real LiveEdit artifact and geometry.
// Nothing of a request's instruction or seed is in it: Run is given those.
type ReferenceEditRuntimeConfig struct {
	WanDirectory, EditCheckpoint string
	Policy                       DenoiserPolicy
	LatentStats                  VAELatentStats
	Source                       SourceVideoShape
	FramesPerChunk               int
	LocalAttentionFrames         int
	Timesteps                    []int64
	Sigmas                       []float32
	ContextTimestep              int64
	// Warp has the network read each step's sigma of the training timesteps (ReferenceEditCondition.Warp).
	Warp                  bool
	Layers, DeviceOrdinal int
	// CodecLibrary has the autoencoder convolve a clip large enough to repay
	// it through cuDNN, on a machine that has it (libraryRoute).
	CodecLibrary bool
	// Attention is NAG in each block's cross-attention, which a run given a
	// negative context guides by (RunGuided); its zero value guides nothing.
	Attention sampling.NormalizedAttention
}

type referenceEditRuntimeResult struct {
	Latent         []float32
	Sampler        editSamplerStats
	Source         sourceEncodeStats
	Decode         VAEDecodeStats
	Denoiser       referenceEditDenoiserStats
	DenoiseWallSec float64
	DenoiseMemory  devicestats.MemoryStats
	DecoderMemory  devicestats.MemoryStats
}

// referenceEditRuntime composes shared codec, transformer, sampler, and decode
// owners. Host crossings are typed latent/patch publication boundaries.
type referenceEditRuntime struct {
	mu sync.Mutex

	config     ReferenceEditRuntimeConfig
	base       DenoiserConfig
	checkpoint referenceEditCheckpoint
	sourcePlan sourceCodecPlan
	editPlan   editPlan
	encoder    *vaeEncoderCUDASession
	denoiser   *referenceEditDenoiserCUDASession
	decoder    *vaeDecoderCUDASession
	// contextFingerprint names the text context the denoiser holds the keys
	// and values of; none before the first run.
	contextFingerprint [sha256.Size]byte
	sourceFingerprint  [sha256.Size]byte
	sourceLatent       []float32
	sourceStats        sourceEncodeStats
}

func NewReferenceEditRuntime(config ReferenceEditRuntimeConfig) (runtime *referenceEditRuntime, err error) {
	if config.WanDirectory == "" || config.EditCheckpoint == "" || len(config.Timesteps) == 0 || len(config.Sigmas) != len(config.Timesteps) {
		return nil, errors.New("reference edit runtime: incomplete config")
	}
	base, err := LoadDenoiserConfig(config.WanDirectory, config.Policy)
	if err != nil {
		return nil, err
	}
	checkpoint, err := CompileReferenceEditCheckpoint(config.EditCheckpoint, base)
	if err != nil {
		return nil, err
	}
	// A student reads no source clip and is the base model's DiT distilled, on the base's text encoder and
	// autoencoder, so every tensor of it is held to the base's before anything binds.
	if checkpoint.student() {
		if err := matchesWanDiT(config.EditCheckpoint, config.WanDirectory); err != nil {
			return nil, err
		}
	}
	vaeCheckpoint := AutoencoderWeights(config.WanDirectory)
	catalog, err := pytorchzip.ReadCatalog(vaeCheckpoint)
	if err != nil {
		return nil, err
	}
	encoderGraph, err := CompileVAEEncoderPlan(catalog.Tensors)
	if err != nil {
		return nil, err
	}
	sourcePlan, err := CompileSourceCodecBoundary(SourceCodecProfile{
		InputChannels: encoderGraph.InputChannels, LatentChannels: encoderGraph.LatentChannels,
		Stride: encoderGraph.Stride, LatentStats: config.LatentStats,
	}, config.Source)
	if err != nil {
		return nil, err
	}
	latent := LatentGeometry{
		Channels: base.InDim, LatentFrames: sourcePlan.Latent.Frames,
		LatentHeight: sourcePlan.Latent.Height, LatentWidth: sourcePlan.Latent.Width,
	}
	latent.Grid = [3]int{
		latent.LatentFrames / checkpoint.Config.PatchSize[0],
		latent.LatentHeight / checkpoint.Config.PatchSize[1],
		latent.LatentWidth / checkpoint.Config.PatchSize[2],
	}
	latent.Seq = latent.Grid[0] * latent.Grid[1] * latent.Grid[2]
	if latent.LatentFrames > config.LocalAttentionFrames+config.FramesPerChunk {
		return nil, errors.New("reference edit runtime: sliding history window is not compiled")
	}
	timesteps, err := editNetworkTimesteps(config.Timesteps, config.Sigmas, config.Warp, checkpoint.Config.Policy.NumTrainTimesteps)
	if err != nil {
		return nil, err
	}
	editPlan, err := compileEditPlan(editModelConfig{
		PatchSize: checkpoint.Config.PatchSize, InputChannels: checkpoint.Config.InDim,
		Dim: checkpoint.Config.Dim, TextLength: checkpoint.Config.TextLen,
		Layers: checkpoint.Config.NumLayers, TrainSteps: checkpoint.Config.Policy.NumTrainTimesteps,
	}, latent, checkpoint.SourceChannels, config.FramesPerChunk, config.LocalAttentionFrames, timesteps)
	if err != nil {
		return nil, err
	}
	for _, frames := range editPlan.ChunkFrames {
		if frames != config.FramesPerChunk {
			return nil, errors.New("reference edit runtime: ragged final chunk is not compiled")
		}
	}
	chunkGeometry := LatentGeometry{
		Channels: checkpoint.Config.InDim, LatentFrames: config.FramesPerChunk,
		LatentHeight: latent.LatentHeight, LatentWidth: latent.LatentWidth,
		Grid: [3]int{config.FramesPerChunk / checkpoint.Config.PatchSize[0], latent.Grid[1], latent.Grid[2]},
	}
	chunkGeometry.Seq = chunkGeometry.Grid[0] * chunkGeometry.Grid[1] * chunkGeometry.Grid[2]
	runtime = &referenceEditRuntime{
		config: config, base: base, checkpoint: checkpoint, sourcePlan: sourcePlan, editPlan: editPlan,
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, runtime.Close())
			runtime = nil
		}
	}()
	if !checkpoint.student() {
		runtime.encoder, err = newVAEEncoderCUDASession(vaeCheckpoint, encoderGraph, config.DeviceOrdinal)
	}
	if err == nil {
		runtime.denoiser, err = newReferenceEditDenoiserCUDASession(
			context.Background(), checkpoint, chunkGeometry, config.Layers,
			config.FramesPerChunk, config.LocalAttentionFrames, latent.LatentFrames, config.DeviceOrdinal, config.Attention,
		)
	}
	if err != nil {
		return runtime, err
	}
	decoderPlan, err := CompileVAEDecoderPlan(catalog.Tensors)
	if err != nil {
		return runtime, err
	}
	if runtime.decoder, err = NewVAEDecoderCUDASession(vaeCheckpoint, decoderPlan, config.DeviceOrdinal); err == nil && config.CodecLibrary {
		if runtime.encoder != nil {
			runtime.encoder.codec.adoptLibrary(libraryClipValues)
		}
		runtime.decoder.adoptLibrary(libraryClipValues)
	}
	return runtime, err
}

// Run edits a source clip under one request's condition: the text context of
// its instruction and the seed its noise is drawn from. The denoiser keeps the
// keys and values of the context it was last given and projects another only
// when a request's differs, as the encoder keeps the latent of the source it
// was last given.
func (r *referenceEditRuntime) Run(ctx context.Context, textContext []float32, seed int64, source, initialNoise []float32, sink VideoFrameSink) (referenceEditRuntimeResult, error) {
	return r.RunGuided(ctx, textContext, nil, seed, source, initialNoise, sink)
}

// RunGuided is Run with each block's cross-attention guided away from a negative prompt's context by the runtime's
// NAG; a runtime with NAG is given one, and one without is given none.
func (r *referenceEditRuntime) RunGuided(ctx context.Context, textContext, negativeContext []float32, seed int64, source, initialNoise []float32, sink VideoFrameSink) (result referenceEditRuntimeResult, err error) {
	if r == nil {
		return result, errors.New("reference edit runtime: closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.encoder == nil && !r.checkpoint.student() || r.denoiser == nil || r.decoder == nil || sink == nil {
		return result, errors.New("reference edit runtime: closed or missing sink")
	}
	if r.checkpoint.student() && !checked.Empty(source) {
		return result, errors.New("reference edit runtime: a text-to-video student reads no source clip")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if err := r.denoiser.ResetHistory(); err != nil {
		return result, err
	}
	// The contexts are of the denoiser's one extent, so their bytes one after the other name the pair.
	fingerprint := sha256.New()
	fingerprint.Write(driver.Bytes(textContext))
	fingerprint.Write(driver.Bytes(negativeContext))
	if given := [sha256.Size]byte(fingerprint.Sum(nil)); given != r.contextFingerprint {
		projected := processmeasure.Stage(ctx, "text context projected")
		err := r.denoiser.projectContexts(textContext, negativeContext)
		projected()
		if err != nil {
			return result, err
		}
		r.contextFingerprint = given
	}
	noise, err := newEditNoiseStream(seed, r.config.DeviceOrdinal)
	if err != nil {
		return result, err
	}
	if checked.Empty(initialNoise) {
		initialElements, ok := checked.ProductInt(r.editPlan.Latent.Channels, r.editPlan.Latent.LatentFrames, r.editPlan.Latent.LatentHeight, r.editPlan.Latent.LatentWidth)
		spatial, spatialOK := checked.MulInt(r.editPlan.Latent.LatentHeight, r.editPlan.Latent.LatentWidth)
		if !ok || !spatialOK {
			return result, errors.New("reference edit runtime: initial noise geometry overflows")
		}
		initialNoise = make([]float32, initialElements)
		if err := noise.FillChannelMajor(initialNoise, r.editPlan.Latent.Channels, r.editPlan.Latent.LatentFrames, spatial); err != nil {
			return result, err
		}
	} else if err := noise.Advance(len(initialNoise)); err != nil {
		return result, err
	}
	sourceLatent, sourceStats, err := r.encodeSource(ctx, source)
	if err != nil {
		return result, err
	}
	result.Source = sourceStats
	denoiseStarted := time.Now()
	result.Latent, result.Sampler, err = runEditSampler(ctx, editSamplerRequest{
		Plan: r.editPlan, InitialNoise: initialNoise, Source: sourceLatent,
		Sigmas: r.config.Sigmas, ContextTimestep: r.config.ContextTimestep, Arithmetic: editBF16,
		Denoise: func(ctx context.Context, step editStep, combined, flow []float32) error {
			defer processmeasure.Stage(ctx, "denoising pass")()
			headE, blockE, err := CompileTimestepConditioning([]float64{step.Timestep}, r.denoiser.cold.timestepWeights)
			if err != nil {
				return err
			}
			patches, err := r.denoiser.cold.PatchifyLatent(combined)
			if err != nil {
				return err
			}
			head, err := r.denoiser.RunChunk(ctx, patches, blockE, headE, step.StartFrame, step.Pass == editContextRefresh)
			if err != nil {
				return err
			}
			decoded, err := r.denoiser.cold.UnpatchifyLatent(head)
			if err != nil {
				return err
			}
			copy(flow, decoded)
			return nil
		},
		Noise: func(ctx context.Context, step editStep, destination []float32) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			return noise.FillChannelMajor(destination, r.editPlan.Latent.Channels, step.Frames, r.editPlan.Latent.LatentHeight*r.editPlan.Latent.LatentWidth)
		},
	})
	result.DenoiseWallSec = time.Since(denoiseStarted).Seconds()
	if err == nil {
		result.Denoiser = r.denoiser.Stats()
		result.DenoiseMemory, err = r.denoiser.MemoryStats()
	}
	// The denoiser's run memory is given back before the decode grows the autoencoder's workspace beside it, and on
	// every exit of the denoise, a cancelled one among them.
	if err = errors.Join(err, r.denoiser.cuda.ReleaseStageMemory(ctx)); err != nil {
		return result, err
	}
	decoded := processmeasure.Stage(ctx, "clip decoded")
	result.Decode, err = r.decoder.DecodeContext(
		ctx, r.config.LatentStats, result.Latent,
		r.editPlan.Latent.LatentFrames, r.editPlan.Latent.LatentHeight, r.editPlan.Latent.LatentWidth, sink,
	)
	decoded()
	if err == nil {
		result.DecoderMemory, err = r.decoder.MemoryStats()
	}
	return result, errors.Join(err, r.decoder.releaseWorkspace())
}

// encodeSource gives the source clip's latent and what encoding it took: the latent held when the clip is the one
// last encoded, and none for a student, which reads no source.
func (r *referenceEditRuntime) encodeSource(ctx context.Context, source []float32) ([]float32, sourceEncodeStats, error) {
	if r.checkpoint.student() {
		return nil, sourceEncodeStats{}, nil
	}
	defer processmeasure.Stage(ctx, "source clip encoded")()
	fingerprint := sha256.Sum256(driver.Bytes(source))
	if r.sourceLatent != nil && fingerprint == r.sourceFingerprint {
		stats := r.sourceStats
		stats.CacheHit = true
		stats.WallSeconds = float64(tensor.FirstOffset)
		return r.sourceLatent, stats, nil
	}
	latent, stats, err := r.encoder.Encode(ctx, r.sourcePlan, source)
	if err = errors.Join(err, r.encoder.codec.releaseWorkspace()); err != nil {
		return nil, stats, err
	}
	r.sourceFingerprint, r.sourceLatent, r.sourceStats = fingerprint, latent, stats
	return latent, stats, nil
}

type editNoiseStream struct {
	seed, offset          uint64
	smCount, threadsPerSM int
}

func newEditNoiseStream(seed int64, deviceOrdinal int) (editNoiseStream, error) {
	library, err := driver.Open()
	if err != nil {
		return editNoiseStream{}, err
	}
	defer library.Close()
	if err := library.Init(); err != nil {
		return editNoiseStream{}, err
	}
	smCount, threadsPerSM, err := library.DeviceProfile(driver.Device(deviceOrdinal))
	return editNoiseStream{seed: uint64(seed), smCount: smCount, threadsPerSM: threadsPerSM}, err
}

func (s *editNoiseStream) Advance(elements int) error {
	_, advance, err := s.plan(elements)
	if err == nil {
		s.offset += advance
	}
	return err
}

func (s *editNoiseStream) FillChannelMajor(destination []float32, channels, frames, spatial int) error {
	if err := checked.Length(destination, channels, frames, spatial); err != nil {
		return errors.New("reference edit noise: channel-major storage differs")
	}
	plan, advance, err := s.plan(len(destination))
	if err != nil {
		return err
	}
	frameMajor := make([]float32, len(destination))
	if err := sampling.FillCounterNormalNoise(frameMajor, plan); err != nil {
		return err
	}
	for frame := range frames {
		for channel := range channels {
			from := (frame*channels + channel) * spatial
			to := (channel*frames + frame) * spatial
			copy(destination[to:to+spatial], frameMajor[from:from+spatial])
		}
	}
	s.offset += advance
	return nil
}

func (s *editNoiseStream) plan(elements int) (sampling.CounterNoisePlan, uint64, error) {
	return sampling.CompileCounterNoisePlan(s.seed, s.offset, elements, s.smCount, s.threadsPerSM)
}

func (r *referenceEditRuntime) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	var errs []error
	if r.decoder != nil {
		errs = append(errs, r.decoder.Close())
		r.decoder = nil
	}
	if r.denoiser != nil {
		errs = append(errs, r.denoiser.Close())
		r.denoiser = nil
	}
	if r.encoder != nil {
		errs = append(errs, r.encoder.Close())
		r.encoder = nil
	}
	return errors.Join(errs...)
}
