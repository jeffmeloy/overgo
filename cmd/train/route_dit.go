package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/optimizer"
	"overgo/internal/overgodb"
	"overgo/internal/pytorchzip"
	"overgo/internal/recipecontract"
	"overgo/internal/sampling"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// fixtureTensor: one sha256-pinned committed f32le fixture.
type fixtureTensor struct {
	File     string `json:"file"`
	Shape    []int  `json:"shape"`
	Elements int    `json:"elements"`
	SHA256   string `json:"sha256"`
}

func loadFixtureTensor(dir string, spec fixtureTensor) ([]float32, error) {
	raw, err := os.ReadFile(dataroot.ReadPath(filepath.Join(dir, filepath.FromSlash(spec.File))))
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != spec.SHA256 {
		return nil, fmt.Errorf("fixture %s sha256=%s want %s", spec.File, got, spec.SHA256)
	}
	if len(raw) != spec.Elements*4 {
		return nil, fmt.Errorf("fixture %s bytes=%d want %d", spec.File, len(raw), spec.Elements*4)
	}
	out := make([]float32, spec.Elements)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out, nil
}

// finalLatentFixture: the committed real denoised latent of a golden run.
func finalLatentFixture(fixturesDir, manifest string) ([]float32, [4]int, error) {
	var parsed struct {
		FinalLatent fixtureTensor `json:"final_latent"`
	}
	if err := jsonfile.Decode(dataroot.ReadPath(filepath.Join(fixturesDir, manifest)), &parsed); err != nil {
		return nil, [4]int{}, err
	}
	if len(parsed.FinalLatent.Shape) != 4 {
		return nil, [4]int{}, fmt.Errorf("fixture %s final latent shape %v", manifest, parsed.FinalLatent.Shape)
	}
	values, err := loadFixtureTensor(fixturesDir, parsed.FinalLatent)
	if err != nil {
		return nil, [4]int{}, err
	}
	var shape [4]int
	copy(shape[:], parsed.FinalLatent.Shape)
	return values, shape, nil
}

// tileLatent: replicate a real channel-major seed grid across the training
// grid (dst[c][f][y][x] = src[c][f%sf][y%sh][x%sw]).
func tileLatent(src []float32, srcShape [4]int, frames, height, width int) []float32 {
	channels, sf, sh, sw := srcShape[0], srcShape[1], srcShape[2], srcShape[3]
	dst := make([]float32, channels*frames*height*width)
	for c := range channels {
		for f := range frames {
			for y := range height {
				for x := range width {
					dst[((c*frames+f)*height+y)*width+x] = src[((c*sf+f%sf)*sh+y%sh)*sw+x%sw]
				}
			}
		}
	}
	return dst
}

// latentFrameZero: slice frame 0 of a channel-major [c, f, h, w] latent.
func latentFrameZero(src []float32, shape [4]int) ([]float32, [4]int) {
	channels, frames, height, width := shape[0], shape[1], shape[2], shape[3]
	plane := height * width
	out := make([]float32, channels*plane)
	for c := range channels {
		copy(out[c*plane:(c+1)*plane], src[c*frames*plane:c*frames*plane+plane])
	}
	return out, [4]int{channels, 1, height, width}
}

type rawTextCache struct {
	Prompt  string `json:"prompt"`
	Tokens  int    `json:"tokens"`
	TextDim int    `json:"text_dim"`
	SHA256  string `json:"sha256"`
}

type ditProbeFixture struct {
	Request struct {
		Frames, Width, Height int
	} `json:"request"`
	NoisePlan struct {
		Seed        uint64 `json:"seed"`
		Grid, Block int
		Unroll      int
	} `json:"noise_plan"`
	Timesteps []int64   `json:"timesteps"`
	Sigmas    []float32 `json:"sigmas"`
}

// rawTextRows: real streamed-encoder rows for the prompt, with an optional
// deterministic on-disk cache (content-addressed; recomputed on mismatch).
func rawTextRows(ctx context.Context, spec latentvideo.TextConditioningSpec, prompt, cacheBase string) ([]float32, int, int, error) {
	if cacheBase != "" {
		var meta rawTextCache
		kept, err := jsonfile.DecodeKept(dataroot.ReadPath(cacheBase+".json"), &meta)
		if err != nil {
			return nil, 0, 0, err
		}
		var raw []byte
		if kept && meta.Prompt == prompt {
			if raw, err = os.ReadFile(dataroot.ReadPath(cacheBase + ".f32le")); err != nil && !errors.Is(err, fs.ErrNotExist) {
				return nil, 0, 0, err
			}
		}
		// A cache whose rows are absent or are not those its record names is recomputed.
		if sum := sha256.Sum256(raw); len(raw) != 0 && hex.EncodeToString(sum[:]) == meta.SHA256 && len(raw) == meta.Tokens*meta.TextDim*4 {
			rows := make([]float32, meta.Tokens*meta.TextDim)
			for i := range rows {
				rows[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
			fmt.Printf("raw text rows: cache hit (%d tokens x %d)\n", meta.Tokens, meta.TextDim)
			return rows, meta.Tokens, meta.TextDim, nil
		}
	}
	started := time.Now()
	rows, tokens, textDim, err := latentvideo.RawTextRows(ctx, spec, prompt)
	if err != nil {
		return nil, 0, 0, err
	}
	fmt.Printf("raw text rows: streamed encoder produced %d tokens x %d in %s\n", tokens, textDim, time.Since(started).Round(time.Second))
	if cacheBase != "" {
		raw := make([]byte, len(rows)*4)
		for i, v := range rows {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		sum := sha256.Sum256(raw)
		if err := clioptions.WriteOutputFile(cacheBase+".f32le", raw); err != nil {
			return nil, 0, 0, err
		}
		if err := jsonfile.Write(cacheBase+".json", rawTextCache{
			Prompt: prompt, Tokens: tokens, TextDim: textDim, SHA256: hex.EncodeToString(sum[:]),
		}, clioptions.OutputFileMode); err != nil {
			return nil, 0, 0, err
		}
	}
	return rows, tokens, textDim, nil
}

func contextDiff(got, want []float32) (maxDiff, meanDiff float64) {
	var sum float64
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		sum += d
		maxDiff = max(maxDiff, d)
	}
	return maxDiff, sum / float64(len(want))
}

// trainDiT is the dit route: full video-diffusion (DiT) training as a
// director-supervised model-session. The trainable surface is every tensor
// of the conditioned diffusion transformer (all 30 blocks, patch embedding,
// text/time embeddings, time projection, modulated head) as f32 masters over
// the shared Muon stepper with derived hyperparameters; the frozen text
// encoder and VAE sit outside the surface, and the objective is real flow
// matching, MSE against v = noise - x0 on the committed shifted schedule,
// which the session's recipe declares from text to video and the run's
// checkpoint names as its program. Conditioning is real: raw umt5-xxl rows
// for the committed g1 prompt through the streamed host encoder, x0 seeded
// from the committed sha-pinned g3/g4 final latents, noise from the golden
// Philox plan. The run trains until ctx ends, and publishes one typed
// session observation and the trained DiT as a checkpoint. With -checkpoint
// it trains the reference-edit (.pt) variant whose 32-channel patch
// embedding concatenates a real source latent (gradient stops at the source
// channels): the full video-diffusion training run the organ cells named as
// their promotion gate.
func trainDiT(ctx context.Context, flags *flag.FlagSet, args []string) (err error) {
	modelDir := flags.String("model-dir", "", "video checkpoint dir")
	checkpoint := flags.String("checkpoint", "", "reference-edit .pt checkpoint (empty: train the safetensors DiT)")
	fixturesDir := flags.String("fixtures", "fixtures/wan", "committed golden fixture dir (real conditioning and latent seeds)")
	frames := clioptions.IntOverride(flags, "frames", "video frames; omitted uses fixture request")
	width := clioptions.IntOverride(flags, "width", "video width; omitted uses fixture request")
	height := clioptions.IntOverride(flags, "height", "video height; omitted uses fixture request")
	scheduleIndex := clioptions.IntOverride(flags, "schedule-index", "required committed schedule index")
	steps := clioptions.IntOverride(flags, "steps", "required observed training steps")
	maxWall := clioptions.DurationOverride(flags, "max-wall", "optional projected-wall bound")
	stimulus := flags.String("stimulus", "docs/verification/wan-dit-training-stimulus.txt", "committed stimulus declaration grounding the recipe dataset")
	objectiveAlias := flags.String("objective-alias", "", "registered flow-matching objective alias to train under, publishing no checkpoint; empty bootstraps flow matching from text to video over -stimulus")
	out := flags.String("out", "", "directory the trained DiT's checkpoint publishes to; required unless -objective-alias")
	t5Cache := flags.String("t5-cache", "", "optional cache base path for the streamed raw text rows")
	vidgenRoot := flags.String("vidgen-root", "", "VidGen corpus directory; set to train on real VAE-encoded captioned clips instead of fixture latents")
	clipCount := flags.Int("clips", 4, "captioned clips to train over when -vidgen-root is set")
	proof := proofFlag(flags)
	if err := parseProving(flags, args, proof); err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	overrides := clioptions.ExplicitOverrides(flags)
	name := flags.Name()
	// A registered objective's processors are declared identities, not
	// executable ones, so its training membership materializes no stream a
	// checkpoint could record its position in, and the run trains on fixture
	// or corpus latents outside that membership: an -objective-alias run
	// publishes no checkpoint, and every other run publishes one at -out.
	if *objectiveAlias != "" && *out != "" {
		return fmt.Errorf("%s: an -objective-alias run publishes no checkpoint; its objective's declared processors materialize no stream to record a position in", name)
	}
	if *modelDir == "" || *steps <= 0 || !overrides.Has("schedule-index") || *objectiveAlias == "" && *out == "" {
		return fmt.Errorf("%s: model, out, positive steps, and schedule index required", name)
	}
	var fixture ditProbeFixture
	if err := jsonfile.Decode(dataroot.ReadPath(filepath.Join(*fixturesDir, "g3_denoise.json")), &fixture); err != nil {
		return err
	}
	clioptions.ApplyDefault(overrides, "frames", frames, fixture.Request.Frames)
	clioptions.ApplyDefault(overrides, "width", width, fixture.Request.Width)
	clioptions.ApplyDefault(overrides, "height", height, fixture.Request.Height)

	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()

	// Recipe authority + model identity, then session admission BEFORE any
	// weight touches memory.
	weightsPath := filepath.Join(*modelDir, "diffusion_pytorch_model.safetensors")
	if *checkpoint != "" {
		weightsPath = *checkpoint
	}
	var session routeSession
	if *objectiveAlias != "" {
		session, err = objectiveSession(ctx, store, weightsPath, *objectiveAlias)
	} else {
		// The trainer steps flow matching from the stimulus's text
		// conditioning to video.
		session, err = openSessionAs(ctx, store, weightsPath, *stimulus,
			generationContract(trainingprogram.ObjectiveFlowMatching, recipecontract.ModalityText, recipecontract.ModalityVideo, trainingprogram.MetricVideoPSNRUnit))
	}
	if err != nil {
		return err
	}
	session.proof = *proof
	defer session.settle(ctx, &err)

	loadStarted := time.Now()
	profile, err := latentvideo.ResolveProfile(*modelDir)
	if err != nil {
		return err
	}
	config, err := latentvideo.LoadDenoiserConfig(*modelDir, profile.Policy)
	if err != nil {
		return err
	}

	// Real raw text rows for the committed g1 prompt (frozen encoder,
	// outside the trainable surface).
	var g1 struct {
		Prompt        string `json:"prompt"`
		EncoderPolicy struct {
			RelativeMaxDistance int     `json:"relative_max_distance"`
			NormEps             float64 `json:"norm_eps"`
		} `json:"encoder_policy"`
		Conditional struct {
			Tensor fixtureTensor `json:"tensor"`
		} `json:"conditional"`
	}
	if err := jsonfile.Decode(dataroot.ReadPath(filepath.Join(*fixturesDir, "g1_text_conditioning.json")), &g1); err != nil {
		return err
	}
	// EncoderPolicy carries the published model facts the checkpoint cannot
	// encode and binds training to the same policy used by the g1 capture.
	textSpec := latentvideo.TextConditioningSpec{
		TokenizerDir:        filepath.Join(*modelDir, "google", "umt5-xxl"),
		EncoderCheckpoint:   filepath.Join(*modelDir, "models_t5_umt5-xxl-enc-bf16.pth"),
		ProjectionDir:       *modelDir,
		SequenceLength:      config.TextLen,
		RelativeMaxDistance: g1.EncoderPolicy.RelativeMaxDistance,
		NormEps:             g1.EncoderPolicy.NormEps,
	}
	rawText, textTokens, rawTextDim, err := rawTextRows(ctx, textSpec, g1.Prompt, *t5Cache)
	if err != nil {
		return err
	}

	// Trainable tensor set: F32 safetensors directly, or the compiled
	// reference-edit checkpoint (BF16/F32 torch storage decoded to f32).
	cfg := config
	var tensors map[string][]float32
	var textDim int
	if *checkpoint != "" {
		compiled, err := latentvideo.CompileReferenceEditCheckpoint(*checkpoint, config)
		if err != nil {
			return err
		}
		cfg = compiled.Config
		for _, name := range []string{"patch_embedding.weight", "blocks.0.self_attn.q.weight", "text_embedding.0.weight"} {
			if binding, ok := compiled.Binding(name); ok {
				fmt.Printf("checkpoint storage: %s dtype=%s\n", name, binding.Meta.DType)
			}
		}
		if tensors, textDim, err = compiled.LoadTrainerTensors(); err != nil {
			return err
		}
	} else if tensors, textDim, err = latentvideo.LoadDiTTrainerTensors(*modelDir, config); err != nil {
		return err
	}
	if textDim != rawTextDim {
		return fmt.Errorf("train -route dit:text projection width %d != encoder width %d", textDim, rawTextDim)
	}
	geometry, err := cfg.CompileLatentGeometry(*frames, *width, *height)
	if err != nil {
		return err
	}
	trainer, err := latentvideo.NewDiTTrainer(cfg, textDim, geometry, tensors, session.authority.Optimizer)
	if err != nil {
		return err
	}
	defer trainer.Close()
	// The plan declares the objective the trainer steps, so a session whose
	// recipe declares another, as a registered objective may, is refused
	// before any step.
	plan, err := trainingprogram.CompileProbeSessionPlan(trainingprogram.ProbeSpec{
		Objective: trainingprogram.ObjectiveFlowMatching, Updates: *steps, MaximumSequence: geometry.Seq,
		MaxProjectedWall: *maxWall, Parameters: trainer.ParameterCount(), Optimizer: session.authority.Optimizer,
	})
	if err != nil {
		return err
	}
	session.recordLoad(time.Since(loadStarted))
	fmt.Printf("full DiT: layers=%d trainable_parameters=%d seq=%d latent=%dx%dx%dx%d text_tokens=%d\n",
		cfg.NumLayers, trainer.ParameterCount(), geometry.Seq,
		geometry.Channels, geometry.LatentFrames, geometry.LatentHeight, geometry.LatentWidth, textTokens)
	fmt.Printf("derived_lr=%.6g derived_momentum=%.10g load_wall=%s\n",
		trainer.Config().BaseLearningRate, trainer.Config().Momentum, time.Since(loadStarted).Round(time.Millisecond))

	// Evidence: the trainer's own unrounded projection of the raw rows vs
	// the committed (bf16-disciplined) g1 projected context.
	g1Context, err := loadFixtureTensor(*fixturesDir, g1.Conditional.Tensor)
	if err != nil {
		return err
	}
	projected, err := trainer.ProjectTextContext(rawText, textTokens)
	if err != nil {
		return err
	}
	maxDiff, meanDiff := contextDiff(projected, g1Context)
	fmt.Printf("text projection vs committed g1 context: max_abs_diff=%.6g mean_abs_diff=%.6g (bf16 serving rounding expected)\n", maxDiff, meanDiff)

	// Real flow-matching batch: x0 from committed sha-pinned real latents,
	// golden Philox noise, the committed shifted schedule.
	timesteps, sigmas := fixture.Timesteps, fixture.Sigmas
	if *scheduleIndex < 0 || *scheduleIndex >= len(timesteps) {
		return fmt.Errorf("train -route dit:schedule index %d outside %d timesteps", *scheduleIndex, len(timesteps))
	}

	noiseChannels := cfg.OutDim
	noiseElements := noiseChannels * geometry.LatentFrames * geometry.LatentHeight * geometry.LatentWidth
	// mixBatch assembles one flow-matching batch: x_t = (1-sigma) x0 +
	// sigma noise, velocity target v = noise - x0, on the committed
	// shifted schedule.
	mixBatch := func(x0, source, text []float32, tokens, index int, seed uint64) (latentvideo.DiTTrainBatch, error) {
		if len(x0) != noiseElements {
			return latentvideo.DiTTrainBatch{}, fmt.Errorf("train -route dit:x0 has %d elements, need %d", len(x0), noiseElements)
		}
		step := timesteps[index]
		mix := float64(sigmas[index])
		noise := make([]float32, noiseElements)
		if err := sampling.FillCounterNormalNoise(noise, sampling.CounterNoisePlan{
			Seed: seed, Grid: fixture.NoisePlan.Grid,
			Block: fixture.NoisePlan.Block, Unroll: fixture.NoisePlan.Unroll,
		}); err != nil {
			return latentvideo.DiTTrainBatch{}, err
		}
		mixed := make([]float32, geometry.InputElements())
		target := make([]float32, noiseElements)
		for i := range x0 {
			mixed[i] = float32((1-mix)*float64(x0[i]) + mix*float64(noise[i]))
			target[i] = noise[i] - x0[i]
		}
		if source != nil {
			if wantSource := len(mixed) - noiseElements; len(source) != wantSource {
				return latentvideo.DiTTrainBatch{}, fmt.Errorf("train -route dit:source latent has %d elements, need %d", len(source), wantSource)
			}
			copy(mixed[noiseElements:], source)
		} else if len(mixed) != noiseElements {
			return latentvideo.DiTTrainBatch{}, fmt.Errorf("train -route dit:input needs %d elements (%d extra conditioning channels) without source latent", len(mixed), len(mixed)-noiseElements)
		}
		fmt.Printf("flow matching: timestep=%d sigma=%.8f (shift-5 schedule index %d)\n", step, mix, index)
		return latentvideo.DiTTrainBatch{
			Latent: mixed, RawText: text, TextTokens: tokens,
			Timestep: float64(step), Target: target,
		}, nil
	}

	var batches []latentvideo.DiTTrainBatch
	var selected []trainingworkflow.TrainingItem
	var sources [][]trainingworkflow.TrainingItem
	if *vidgenRoot != "" {
		// Real corpus batches: each clip is decoded, VAE-encoded into the
		// normalized latent space, and conditioned on its own recorded
		// caption. The schedule index and noise seed are derived per clip
		// from the declared index and the golden plan seed -- deterministic,
		// no free knobs.
		if *checkpoint != "" {
			return fmt.Errorf("train -route dit:-vidgen-root trains the text-to-video surface; it does not compose with -checkpoint source editing")
		}
		clips, err := latentvideo.ListCaptionedClips(*vidgenRoot, *clipCount)
		if err != nil {
			return err
		}
		ffmpeg, err := media.ResolveFFmpeg("")
		if err != nil {
			return err
		}
		vaeCheckpoint := latentvideo.AutoencoderWeights(*modelDir)
		vaeCatalog, err := pytorchzip.ReadCatalog(vaeCheckpoint)
		if err != nil {
			return err
		}
		encoderGraph, err := latentvideo.CompileVAEEncoderPlan(vaeCatalog.Tensors)
		if err != nil {
			return err
		}
		sourceShape := latentvideo.SourceVideoShape{Channels: 3, Frames: *frames, Height: *height, Width: *width}
		sourcePlan, err := latentvideo.CompileSourceCodecBoundary(latentvideo.SourceCodecProfile{
			InputChannels: encoderGraph.InputChannels, LatentChannels: encoderGraph.LatentChannels,
			Stride: encoderGraph.Stride, LatentStats: profile.LatentStats,
		}, sourceShape)
		if err != nil {
			return err
		}
		if sourcePlan.Latent.Frames != geometry.LatentFrames ||
			sourcePlan.Latent.Height != geometry.LatentHeight || sourcePlan.Latent.Width != geometry.LatentWidth {
			return fmt.Errorf("train -route dit:encoder latent %dx%dx%d differs from trainer geometry %dx%dx%d",
				sourcePlan.Latent.Frames, sourcePlan.Latent.Height, sourcePlan.Latent.Width,
				geometry.LatentFrames, geometry.LatentHeight, geometry.LatentWidth)
		}
		for clipIndex, clip := range clips {
			clipStarted := time.Now()
			raw, err := os.ReadFile(dataroot.ReadPath(clip.Path))
			if err != nil {
				return err
			}
			container := trainingworkflow.BytesItem(clip.Name, raw)
			sourcePixels, err := latentvideo.DecodeClipSource(ctx, ffmpeg, clip.Path, sourceShape)
			if err != nil {
				return err
			}
			if err := checkClip(clip.Path, container); err != nil {
				return err
			}
			video, err := trainingworkflow.MediaItem(clip.Name, trainingdata.Value{Modality: recipecontract.ModalityVideo, Shape: []int{sourceShape.Channels, sourceShape.Frames, sourceShape.Height, sourceShape.Width}, Encoding: trainingdata.EncodingFloat32LE, Data: tokenBytes(sourcePixels)})
			if err != nil {
				return err
			}
			caption, err := trainingworkflow.TextItem(clip.Name, clip.Caption)
			if err != nil {
				return err
			}
			start := len(selected)
			selected = append(selected, container, video, caption)
			x0, err := latentvideo.EncodeClipLatent(ctx, vaeCheckpoint, encoderGraph, sourcePlan, sourcePixels)
			if err != nil {
				return err
			}
			clipCache := ""
			if *t5Cache != "" {
				clipCache = *t5Cache + "-" + clip.Name
			}
			text, tokens, clipTextDim, err := rawTextRows(ctx, textSpec, clip.Caption, clipCache)
			if err != nil {
				return err
			}
			selected = append(selected, trainingworkflow.BytesItem(clip.Name, tokenBytes(text)))
			sources = append(sources, selected[start:])
			if clipTextDim != textDim {
				return fmt.Errorf("train -route dit:clip %q text width %d != projection width %d", clip.Name, clipTextDim, textDim)
			}
			batch, err := mixBatch(x0, nil, text, tokens,
				(*scheduleIndex+clipIndex)%len(timesteps), fixture.NoisePlan.Seed+uint64(clipIndex))
			if err != nil {
				return err
			}
			batches = append(batches, batch)
			fmt.Printf("clip %d/%d %s: encoded and conditioned in %s (%q)\n",
				clipIndex+1, len(clips), clip.Name, time.Since(clipStarted).Round(time.Second), clip.Caption[:min(len(clip.Caption), 60)])
		}
	} else {
		g3Latent, g3Shape, err := finalLatentFixture(*fixturesDir, "g3_denoise.json")
		if err != nil {
			return err
		}
		x0Seed, x0Shape := g3Latent, g3Shape
		var source []float32
		if *checkpoint != "" {
			g4Latent, g4Shape, err := finalLatentFixture(*fixturesDir, "g4_denoise.json")
			if err != nil {
				return err
			}
			x0Seed, x0Shape = latentFrameZero(g4Latent, g4Shape)
			source = tileLatent(g3Latent, g3Shape, geometry.LatentFrames, geometry.LatentHeight, geometry.LatentWidth)
		}
		x0 := tileLatent(x0Seed, x0Shape, geometry.LatentFrames, geometry.LatentHeight, geometry.LatentWidth)
		prompt, err := trainingworkflow.TextItem("conditioning", g1.Prompt)
		if err != nil {
			return err
		}
		selected = append(selected, prompt, trainingworkflow.BytesItem("latent", tokenBytes(x0)), trainingworkflow.BytesItem("text", tokenBytes(rawText)))
		if source != nil {
			selected = append(selected, trainingworkflow.BytesItem("source", tokenBytes(source)))
		}
		sources = append(sources, selected)
		batch, err := mixBatch(x0, source, rawText, textTokens, *scheduleIndex, fixture.NoisePlan.Seed)
		if err != nil {
			return err
		}
		batches = append(batches, batch)
	}

	selection, err := session.authority.CheckSelection(ctx, store, selected, nil)
	if err != nil {
		return err
	}
	fmt.Printf("training selection=%s shared=0\n", selection)
	for _, item := range selected {
		fmt.Printf("input=%q sha256=%s\n", item.Name, item.Digest)
	}
	fmt.Printf("objective: flow-matching MSE over %d latent elements, %d batches\n", noiseElements, len(batches))
	run := boundedRun{name: name, plan: plan, session: session,
		step: func(step int) (optimizer.ObservedStepResult, error) {
			index := step % len(batches)
			for _, input := range sources[index] {
				if err := session.authority.ReadInput(input); err != nil {
					return optimizer.ObservedStepResult{}, err
				}
			}
			return trainer.Step(batches[index])
		},
		// The mean flow-matching MSE across every batch, so descent is judged on the whole conditioning set, not one clip.
		loss: meanLoss(batches, trainer.Loss),
	}
	if *out != "" {
		// Every update trains on one batch of the conditioning the stimulus
		// declaration grounds.
		run.publish = func(ctx context.Context) error { return session.publishPlanned(ctx, *out, trainer, plan.Updates()) }
	}
	return run.train(ctx)
}

// objectiveSession admits a session under the training recipe activated for
// the model weights from a registered objective.
func objectiveSession(ctx context.Context, store *overgodb.Store, weights, alias string) (routeSession, error) {
	recipeID, err := trainingworkflow.BootstrapObjectiveRecipe(ctx, store, weights, alias)
	if err != nil {
		return routeSession{}, err
	}
	session, err := bindSession(ctx, store, recipeID)
	if err != nil {
		return routeSession{}, err
	}
	return session.admitted(ctx)
}

// meanLoss is a run's loss as the mean of loss over every item, so descent is judged on the whole set.
func meanLoss[T any](items []T, loss func(T) (float64, error)) func() (float64, error) {
	return func() (float64, error) {
		var total float64
		for _, item := range items {
			value, err := loss(item)
			if err != nil {
				return 0, err
			}
			total += value
		}
		return total / float64(len(items)), nil
	}
}
