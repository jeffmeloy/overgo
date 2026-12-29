package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/controlvector"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/modeldevice"
	"overgo/internal/modelrecipe"
	"overgo/internal/pathidentity"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tokenizer"
)

// OpenWithProgram binds hardware to the recipe-owned serving program: it sets up what the runner keeps on the host (the
// model file, its tokenizer, program, adapters and draft layer) and then loads the card (loadCard), as a restore loads
// it again (restoreDevice).
func OpenWithProgram(ctx context.Context, loaded *modelrecipe.LoadedProgram, options OpenOptions) (*Runner, error) {
	if ctx == nil {
		return nil, errors.New("inference: model-open context is nil")
	}
	if loaded == nil {
		return nil, errors.New("inference: resolved model program is nil")
	}
	if options.PromptCacheEntries < 0 {
		return nil, errors.New("inference: prompt cache entry count is negative")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	runtimePolicy, err := loaded.RuntimePolicy()
	if err != nil {
		return nil, err
	}
	modelState, err := loaded.State()
	if err != nil {
		return nil, fmt.Errorf("inference: read model state: %w", err)
	}
	file, path, spec, weights, program, claims, err := loaded.Take()
	if err != nil {
		return nil, fmt.Errorf("inference: take model program: %w", err)
	}
	if options.PromptTensorCores != nil {
		program.Model = program.Model.WithPromptTensorCores(*options.PromptTensorCores)
		spec = program.Model.Spec()
	}
	if spec.Loop != nil {
		program.Model, err = program.Model.WithLoopCount(0)
		if err != nil {
			return nil, errors.Join(err, file.Close())
		}
	}
	promptCacheCapacity := options.PromptCacheEntries
	if promptCacheCapacity == 0 {
		promptCacheCapacity = runtimePolicy.Serving.PromptCacheEntries
	}
	// Residency is compiled into recipe identity; runtime flags may only confirm it.
	residency, err := bindResidency(program.Residency)
	if err != nil {
		return nil, errors.Join(err, file.Close())
	}
	var draft *hyperDraft
	fail := func(openErr error) (*Runner, error) {
		return nil, errors.Join(openErr, draft.close(), file.Close())
	}
	// Bind only the single residual stream of a dense causal decoder. A draft
	// or alternate stream needs its own proven control boundary.
	if options.Control.Strength != 0 && (options.Draft != "" || !supportsControl(program.Model, spec, len(weights.Layers))) {
		return fail(errors.New("inference: residual controls require a dense causal decoder without a draft"))
	}
	control, err := controlvector.Compile(options.Control, spec.Architecture, len(weights.Layers), int(spec.EmbeddingLength))
	if err != nil {
		return fail(err)
	}
	// A served open asks for Strata's round (OpenOptions.StrataRound), which a model takes where its facts are the
	// round's: Flash-Next's geometry, its experts offloaded natively, and a qwen4exp-mtp draft whose experts the pack
	// relays; its draft then feeds the round's drafter, not the trunk's own draft layer.
	strataRound := options.StrataRound && options.Draft != "" && program.Residency == recipe.ResidencyHybridNative &&
		strataRoundSpec(spec)
	if strataRound {
		if strataRound, err = strataDraftFits(options.Draft); err != nil {
			return fail(err)
		}
	}
	if options.LookupBursts && (!strataRound || !options.HoldExperts) {
		return fail(errors.New("inference: lookup bursts require fixed expert placement and a served Strata draft"))
	}
	if options.Draft != "" && !strataRound {
		if !residency.deviceF32 && !residency.deviceNative {
			return fail(errors.New("inference: a draft layer needs device-resident weights"))
		}
		// A staged first shard can be a hard link to the requested
		// trunk. Only that file can supply this program's own head.
		embedded, err := pathidentity.Same(readnotes.Path(options.Draft), path)
		if err != nil {
			return fail(err)
		}
		if embedded {
			weights, err := program.Model.EmbeddedHyperDraft(file)
			if err != nil {
				return fail(err)
			}
			step, err := program.Model.HyperDraftProgram()
			if err != nil {
				return fail(err)
			}
			draft = &hyperDraft{weights: weights, program: step}
		} else if draft, err = openHyperDraft(options.Draft, program.Model, spec); err != nil {
			return fail(err)
		}
	}
	var expertProfile *modeldevice.ExpertProfile
	if options.ExpertProfile != "" {
		profile, err := modeldevice.ReadExpertProfile(options.ExpertProfile)
		if err != nil {
			return fail(err)
		}
		expertProfile = &profile
	}
	// The parts of the open name themselves to a request that keeps a ledger of
	// them (processmeasure): the tokenizer here, and in the card's load the
	// device worker with its context, the executor, and the one pass that
	// reads and uploads the weights.
	tokenized := processmeasure.Stage(ctx, "tokenizer")
	vocab, err := tokenizer.Load(file)
	tokenized()
	if err != nil {
		return fail(err)
	}
	loraAdapters := make([]loadedLoRA, len(options.LoRAAdapters))
	for index, configured := range options.LoRAAdapters {
		if !checked.Finite32(configured.Scale) {
			return fail(fmt.Errorf("inference: LoRA adapter %d scale is invalid", index))
		}
		adapter, loadErr := model.LoadLoRA(ctx, configured.Path, file, spec)
		if loadErr != nil {
			return fail(fmt.Errorf("inference: load LoRA adapter %d: %w", index, loadErr))
		}
		loraAdapters[index] = loadedLoRA{
			adapter: adapter, scale: configured.Scale, signature: loRAStaticSignature(adapter),
		}
	}
	var outputBias []float32
	if weights.OutputBias != nil {
		value, loadErr := model.LoadHostTensor(
			ctx,
			file,
			*weights.OutputBias,
		)
		if loadErr != nil {
			return fail(loadErr)
		}
		outputBias = slices.Clone(value.Data)
	}
	var hostWeights *model.HostTensorStore
	if residency.hostCache {
		hostWeights = model.NewHostTensorStore()
	}
	runner := &Runner{preparedModel: preparedModel{
		file: file, path: path, spec: spec, program: program, runtimePolicy: runtimePolicy, modelState: modelState,
		weights: weights, vocab: vocab,
		hostWeights:         hostWeights,
		hyperDraft:          draft,
		outputBias:          outputBias,
		outputExclusions:    vocab.NonTextGenerationRanges(),
		promptCacheCapacity: promptCacheCapacity, promptBoundaryTokens: promptBoundaryTokens, promptChunkTokens: devicePromptChunkTokens,
		card: cardLoad{
			residency: residency, deviceOrdinal: options.DeviceOrdinal, claims: claims, expertProfile: expertProfile,
			strataRound: strataRound, lookupBursts: options.LookupBursts, strataDraft: options.Draft, holdExperts: options.HoldExperts,
			spanKernels: options.SpanKernels, f32Cache: options.F32Cache, judgeOwnDrafts: options.JudgeOwnDrafts,
			projections: servedProjections(file.ViewDirectory(), weights.Layers, spec.Profile().Runtime.MMQ),
		},
	}, runnerState: runnerState{control: control, loraAdapters: loraAdapters, parked: true}}
	if err := runner.loadCard(ctx); err != nil {
		return nil, errors.Join(err, runner.Close())
	}
	return runner, nil
}

// cardLoad is what the runner's card load takes beside the model the runner keeps on the host (loadCard): the open's
// options that bear on the card, and what the first load measured of this machine, which a restore binds again.
type cardLoad struct {
	residency     residencyBinding
	deviceOrdinal int
	claims        []modelartifact.SourceClaim
	expertProfile *modeldevice.ExpertProfile
	// strataRound: the runner is opened for Strata's round, its drafter on the card while it is loaded (strataDraft): a
	// fact of the open that declarations read without the lock (SpeculativeDraftTokens).
	strataRound, lookupBursts          bool
	strataDraft                        string
	holdExperts, spanKernels, f32Cache bool
	// projections is the path the load multiplies its projections and keeps its cache on: the open's choice for its
	// checkpoint (servedProjections), which a paired measurement may switch (ServeProjections).
	projections    ProjectionPath
	judgeOwnDrafts bool
	// ownDraftVerdict is the verdict the first load's judgement reached (JudgeOwnDrafts), nil before it.
	ownDraftVerdict *bool
}

// loadCard loads the runner's card state, the one load of it: the open's first and every restore's (restoreDevice).
// A load that fails gives back what it made, and the runner stays parked; a restore whose realized residency is not
// the first load's is refused, as a model that would serve otherwise than it was opened to.
func (r *Runner) loadCard(ctx context.Context) error {
	held := r.lockCard()
	err := held.loadCardLocked(ctx)
	if err != nil {
		err = errors.Join(err, held.releaseCardLocked())
	} else {
		r.parked = false
	}
	r.mu.Unlock()
	if err != nil {
		return err
	}
	if err := r.readyCard(ctx); err != nil {
		held := r.lockCard()
		r.parked = true
		err = errors.Join(err, held.releaseCardLocked())
		r.mu.Unlock()
		return err
	}
	return nil
}

// loadCardLocked binds the device worker, the executor and the weight stores, and decides the layers' cache layout on
// them.
func (r heldRunner) loadCardLocked(ctx context.Context) error {
	r.reading.Lock()
	defer r.reading.Unlock()
	plan := &r.card
	residency, file, weights, program := plan.residency, r.file, r.weights, r.program
	var err error
	recovered := false
	if residency.deviceF32 || residency.deviceNative {
		started := processmeasure.Stage(ctx, "device worker")
		r.worker, err = device.New(plan.deviceOrdinal)
		started()
		if err != nil {
			return err
		}
		built := processmeasure.Stage(ctx, "executor")
		r.cuda, err = executor.NewWithWorker(r.worker)
		built()
		if err != nil {
			return err
		}
		// The round's drafter is placed before the experts, as Strata loads its drafter before it sizes its expert tier.
		if plan.strataRound {
			drafter := processmeasure.Stage(ctx, "round drafter")
			r.strataDraft, err = openStrataDraftFile(ctx, r.cuda, plan.strataDraft)
			drafter()
			if err != nil {
				return err
			}
		}
		// Resolve tied or dedicated output projection before residency selection.
		outputProjection := weights.TokenEmbedding
		if program.Model.Terminal().OutputHead == model.OutputHeadDedicated && weights.Output != nil {
			outputProjection = *weights.Output
		}
		// A model of dense float weights takes its products on cuBLAS and sets it up beside the upload, where its first
		// request had: Qwen2.5-0.5B's (f16) first output came 51 ms after the process's first load, 5 to 7 once loaded.
		if slices.Contains([]dtype.Type{dtype.F16, dtype.BF16, dtype.F32}, outputProjection.Type) {
			r.cuda.PreloadBLAS()
		}
		uploaded := processmeasure.Stage(ctx, "weights")
		recovered, err = loadWithHostRecovery(residency.hostRecovery, plan.strataRound, func() error {
			return loadResidentWeights(
				ctx, file, weights, outputProjection, r.loraAdapters, residency, r.worker, r.hyperDraft, plan.expertProfile,
				plan.strataRound, &r.deviceWeights, &r.rawWeights, &r.decodeWeights,
			)
		}, func() error {
			return releasePartialStores(&r.decodeWeights, &r.rawWeights, &r.deviceWeights)
		})
		uploaded()
		if err != nil {
			return err
		}
		if plan.holdExperts {
			r.rawWeights.HoldExperts()
		}
		// The round's adaptive tier places the experts, as Strata's.
		if plan.strataRound {
			r.rawWeights.TierExperts()
			if r.strataTestRouteOrder {
				r.rawWeights.OrderTierByRoutes()
			}
		}
	} else if !residency.hostReference {
		r.cuda, err = executor.New(plan.deviceOrdinal)
		if err != nil {
			return err
		}
	}
	if err := modelartifact.VerifyClaims(ctx, file, plan.claims); err != nil {
		return err
	}
	if plan.spanKernels && r.cuda != nil {
		if err := r.cuda.KeepSpanKernels(); err != nil {
			return err
		}
	}
	realized, err := realizedResidencyForOpen(program.Residency, r.deviceWeights != nil, recovered, r.rawWeights.HasExpertResidency())
	if err != nil {
		return err
	}
	// The open's first load records the realized residency, before the runner is shared, and no load after it writes it:
	// a restore that realizes another is refused. So the open's fact reads without the lock (RealizedResidency).
	switch {
	case r.realizedResidency == "":
		r.realizedResidency = realized
	case realized != r.realizedResidency:
		return fmt.Errorf("inference: the card's load realized %s residency where the model was opened with %s", realized, r.realizedResidency)
	}
	if r.rawWeights.HasExpertResidency() {
		if err := r.cuda.SetExpertBanks(r.rawWeights); err != nil {
			return err
		}
	}
	r.qsaLayers = r.qsaLayerSet()
	r.layOutCache()
	return nil
}

// readyCard makes at the load what a first request would otherwise make on the card: the Strata round's stores, the
// judgement of the model's own drafts (a restore decodes once in the mode the first load's verdict serves), the
// experts' copies in host memory, and a held runner's decode (readyHeldDecode).
func (r *Runner) readyCard(ctx context.Context) error {
	plan := &r.card
	if plan.strataRound {
		readied := processmeasure.Stage(ctx, "strata round")
		err := r.onCard(func(held heldRunner) error { return held.readyStrataRound(ctx) })
		readied()
		if err != nil {
			return err
		}
	}
	if plan.judgeOwnDrafts {
		judged := processmeasure.Stage(ctx, "draft judgement")
		refused, _, err := r.JudgeOwnDrafts(ctx, plan.ownDraftVerdict)
		judged()
		if err != nil {
			return err
		}
		plan.ownDraftVerdict = &refused
	}
	// The card's experts get their copies in host memory last, from the machine's commit the rest of the open left:
	// Windows counts a card byte against it as it counts a pinned one, and Flash-Next's every expert pinned beside its
	// card share, the round's staging for the full context and the drafter outran a 98 GB machine's (flash-next-load).
	if err := r.onCard(func(held heldRunner) error {
		if !held.rawWeights.HasExpertResidency() {
			return nil
		}
		homed := processmeasure.Stage(ctx, "expert copies")
		defer homed()
		return held.worker.Do(ctx, func(state *device.State) error {
			_, err := held.rawWeights.HomeExperts(ctx, state)
			return err
		})
	}); err != nil || !plan.holdExperts {
		return err
	}
	// A held runner's decode reserves its memory now, after the homing, so its reservations move experts that have
	// their copies, as a first request's did.
	readied := processmeasure.Stage(ctx, "held decode")
	defer readied()
	return r.readyHeldDecode(ctx)
}

// ReleaseDevice gives back everything the runner holds on the card (cardState), its device context with it, and keeps
// what it holds on the host; every operation after it is refused until its restore. It waits for an operation in
// progress. Once the runner has left the card it answers the restore that loads it back (restoreDevice), whether or not
// the release gave back all it held; a release refused before, on a runner already parked or closed, answers none.
func (r *Runner) ReleaseDevice(_ context.Context) (restore func(context.Context) error, err error) {
	held, err := r.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	r.parked = true
	// A parked runner keeps nothing of its card state to release later, so a cancelled park must still free it, as a
	// failed load and a close do.
	return r.restoreDevice, held.releaseCardLocked()
}

// restoreDevice loads the card state of a parked runner back through the open's load (loadCard), from the model the
// runner keeps on the host, which it neither reopens nor reads again but for the weights the card takes.
func (r *Runner) restoreDevice(ctx context.Context) error {
	if r == nil {
		return errRunnerNil
	}
	r.mu.Lock()
	closed, parked := r.closed, r.parked
	r.mu.Unlock()
	if closed {
		return errRunnerClosed
	}
	if !parked {
		return errors.New("inference: the runner is not parked")
	}
	return r.loadCard(ctx)
}

type residencyBinding struct {
	deviceF32, deviceNative, decodeBF16    bool
	hostCache, hostRecovery, hostReference bool
}

func bindResidency(policy recipe.ResidencyPolicy) (residencyBinding, error) {
	var binding residencyBinding
	switch policy {
	case recipe.ResidencyStream:
	case recipe.ResidencyHostCache:
		binding.hostCache = true
	case recipe.ResidencyDeviceF32:
		binding.deviceF32 = true
	case recipe.ResidencyDeviceNative:
		binding.deviceNative = true
	case recipe.ResidencyDeviceNativeBF16:
		binding.deviceNative, binding.decodeBF16 = true, true
	case recipe.ResidencyHybridNative:
		binding.deviceNative, binding.hostRecovery = true, true
	case recipe.ResidencyHostReference:
		binding.hostReference = true
	default:
		return residencyBinding{}, errors.New("inference: compiled residency policy is unavailable")
	}
	return binding, nil
}

// loadWithHostRecovery keeps an OOM fallback and partial-store release on one
// testable path. A release failure cannot become a successful streamed open.
//
// A Strata round runs on the weights the card holds, so a round's load that does not fit is refused with its cause,
// never streamed: streamed, the open left no device weights and readied the round anyway, which indexed the layers'
// cache kinds it had not made and panicked (Qwen3.8 Flash-Next's measure, 2026-11-11, with the card's memory short).
func loadWithHostRecovery(recoverOOM, round bool, load, release func() error) (bool, error) {
	err := load()
	if err == nil {
		return false, nil
	}
	if round && driver.IsOutOfMemory(err) {
		return false, fmt.Errorf("inference: the Strata round runs on the weights the card holds, and the card could not hold them: %w", err)
	}
	if !recoverOOM || !driver.IsOutOfMemory(err) {
		return false, err
	}
	if releaseErr := release(); releaseErr != nil {
		return false, errors.Join(err, releaseErr)
	}
	return true, nil
}

// releasePartialStores frees what a failed hybrid preload left, before the
// retained executor streams weights on later requests, and forgets what it
// freed. A model with no decode tensors never made a decode store.
func releasePartialStores(
	decode **modeldevice.DeviceConvertedWeights,
	raw **modeldevice.DeviceWeights,
	f32 **modeldevice.DeviceConvertedWeights,
) error {
	err := closeAcceleratorResources(*decode, *raw, *f32, nil, nil)
	if err == nil {
		*decode, *raw, *f32 = nil, nil, nil
	}
	return err
}

func realizedResidencyForOpen(policy recipe.ResidencyPolicy, resident, recovered, experts bool) (recipe.RealizedResidency, error) {
	if experts {
		if policy == recipe.ResidencyHybridNative && resident && !recovered {
			return recipe.RealizedExpertOffloaded, nil
		}
		return "", errors.New("inference: inconsistent expert residency")
	}
	if recovered {
		if policy == recipe.ResidencyHybridNative && !resident {
			return recipe.RealizedOOMStreamed, nil
		}
		return "", errors.New("inference: inconsistent recovered residency")
	}
	switch policy {
	case recipe.ResidencyDeviceF32:
		if resident {
			return recipe.RealizedDeviceF32, nil
		}
	case recipe.ResidencyDeviceNative:
		if resident {
			return recipe.RealizedDeviceNative, nil
		}
	case recipe.ResidencyDeviceNativeBF16:
		if resident {
			return recipe.RealizedDeviceNativeBF16, nil
		}
	case recipe.ResidencyHybridNative:
		if resident {
			return recipe.RealizedDeviceNative, nil
		}
	case recipe.ResidencyStream:
		if !resident {
			return recipe.RealizedStream, nil
		}
	case recipe.ResidencyHostCache:
		if !resident {
			return recipe.RealizedHostCache, nil
		}
	case recipe.ResidencyHostReference:
		if !resident {
			return recipe.RealizedHostReference, nil
		}
	}
	return "", errors.New("inference: inconsistent realized residency")
}

// loadResidentWeights: uploads the resident weight stores for a preload open in
// one pass over the file; the stores stay owned by the caller on failure.
func loadResidentWeights(
	ctx context.Context,
	file *gguf.File,
	weights model.Weights,
	outputProjection gguf.TensorInfo,
	loraAdapters []loadedLoRA,
	residency residencyBinding,
	worker *device.Worker,
	draft *hyperDraft,
	expertProfile *modeldevice.ExpertProfile,
	mappedEmbedding bool,
	deviceWeights **modeldevice.DeviceConvertedWeights,
	rawWeights **modeldevice.DeviceWeights,
	decodeWeights **modeldevice.DeviceConvertedWeights,
) error {
	var err error
	*deviceWeights, err = modeldevice.NewDeviceConvertedWeights(worker, dtype.F32)
	if err != nil {
		return err
	}
	if residency.deviceNative {
		if *rawWeights, err = modeldevice.NewDeviceWeights(worker); err != nil {
			return err
		}
	}
	selected := selectedModelTensors(file, weights)
	if draft != nil && draft.file == nil {
		// Embedded tensors belong to the same verified shard pass. Include
		// them in the allocation estimate before sizing the expert cache.
		selected = append(selected, draft.weights.Tensors()...)
	} else if err := loadHyperDraft(ctx, draft, file, outputProjection, *rawWeights, *deviceWeights); err != nil {
		return err
	}
	loader := modeldevice.NewLoader(file)
	f32Tensors := selected
	var fileBackedExperts []gguf.TensorInfo
	if residency.deviceNative {
		adaptedTensors := make(map[string]struct{})
		for _, loaded := range loraAdapters {
			for name := range loaded.adapter.Weights {
				adaptedTensors[name] = struct{}{}
			}
		}
		f32Required := f32RequiredModelTensors(weights)
		embeddingTensors := getRowsSourceTensors(weights)
		expertBanks := nativeExpertBankTensors(weights, adaptedTensors)
		f32Tensors = make([]gguf.TensorInfo, 0, len(selected))
		var quantized []gguf.TensorInfo
		for _, info := range selected {
			_, adapted := adaptedTensors[info.Name]
			_, requiresF32 := f32Required[info.Name]
			_, isEmbedding := embeddingTensors[info.Name]
			_, isExpertBank := expertBanks[info.Name]
			// native half-precision residency: 2D F16/BF16 matmul weights stream
			// into the raw store at 2 bytes (no F32 blowup). F8E4M3 joins the same
			// raw native route at ~1 byte/element + a per-row F32 scale (the
			// combined [rows*inner e4m3 | rows*4 scale] payload the GGUF carries and
			// the fp8 matmul kernel consumes). Decode reads the native dtype
			// directly; prefill upconverts to F32 for exact SGEMM. BF16 embeddings
			// use native get_rows; other embeddings and adapted/f32-required
			// tensors stay F32. BF16 routed-expert banks take the raw route too:
			// their kernels read them as stored, in decode and prefill alike.
			if isExpertBank || !adapted && !requiresF32 && (!isEmbedding || info.Type == dtype.BF16) && info.Dimensions == 2 &&
				(info.Type == dtype.F16 || info.Type == dtype.BF16 || info.Type == dtype.F8E4M3) {
				quantized = append(quantized, info)
				continue
			}
			if !adapted && !requiresF32 && info.Type.IsQuantized() {
				quantized = append(quantized, info)
			} else {
				f32Tensors = append(f32Tensors, info)
			}
		}
		if residency.hostRecovery {
			var available uint64
			if err := worker.Do(ctx, func(state *device.State) error {
				free, _, err := state.Driver.MemInfo()
				available = free
				return err
			}); err != nil {
				return err
			}
			quantized, fileBackedExperts, err = splitExpertResidency(quantized, f32Tensors, expertBanks, available)
			if err != nil {
				return err
			}
			// The open's allocations take their commit from an ordinary commit made first, which Windows grows the page
			// file for at once, as it does not for the driver's requests; where the machine cannot make it, the open
			// waits while overgo's own other processes hold the shortfall, and otherwise fails at once naming the
			// figures, before it pins anything (ReserveOpenCommit).
			if len(fileBackedExperts) != 0 {
				if err := worker.Do(ctx, func(state *device.State) error {
					return modeldevice.ReserveOpenCommit(state, fileBackedExperts)
				}); err != nil {
					return err
				}
			}
		}
		// A Strata round's runner keeps its token embedding in mapped host memory, as Strata does, where the output head
		// is its own: a step reads a few rows of it, and its card memory goes to the expert cache.
		if mappedEmbedding && weights.TokenEmbedding.Name != outputProjection.Name {
			at := slices.IndexFunc(quantized, func(info gguf.TensorInfo) bool { return info.Name == weights.TokenEmbedding.Name })
			if at >= 0 {
				loader.Mapped(*rawWeights, quantized[at:at+1])
				quantized = slices.Delete(quantized, at, at+1)
			}
		}
		loader.Raw(*rawWeights, quantized)
		if len(fileBackedExperts) != 0 {
			// The pass that reads the file fills the experts.
			loader.Experts(*rawWeights, fileBackedExperts, 0)
			if expertProfile != nil {
				loader.RankExperts(*expertProfile)
			}
		}
		// native 2D BF16 matmul weights now live in the raw store (above),
		// serving both decode (native kernel) and prefill (upconvert + SGEMM)
		// from a single 2-byte copy. The decode catalog covers only tensors that
		// stayed F32 but drive decode MulMat.
		var decodeTensors []gguf.TensorInfo
		outputIsRaw := slices.ContainsFunc(quantized, func(info gguf.TensorInfo) bool {
			return info.Name == outputProjection.Name
		})
		if _, isEmbedding := embeddingTensors[outputProjection.Name]; isEmbedding && !outputIsRaw &&
			outputProjection.Type == dtype.BF16 && outputProjection.Dimensions == 2 {
			decodeTensors = append(decodeTensors, outputProjection)
		}
		if residency.decodeBF16 {
			for _, info := range quantized {
				_, adapted := adaptedTensors[info.Name]
				if !adapted && info.Type == dtype.Q8_0 && info.Dimensions >= 2 {
					decodeTensors = append(decodeTensors, info)
				}
			}
		}
		if len(decodeTensors) > 0 {
			*decodeWeights, err = modeldevice.NewDeviceConvertedWeights(worker, dtype.BF16)
			if err != nil {
				return err
			}
			loader.Converted(*decodeWeights, decodeTensors)
		}
	}
	loader.Converted(*deviceWeights, f32Tensors)
	return loader.Load(ctx)
}

func (r *Runner) Close() error {
	if r == nil {
		return nil
	}
	held := r.lockCard()
	if r.closed {
		r.mu.Unlock()
		return nil
	}
	r.closed, r.parked = true, true
	cardErr := held.releaseCardLocked()
	// Complete any first metadata read before detaching its file.
	r.ModelProperties()
	host := r.preparedModel.detachHost()
	r.mu.Unlock()
	return errors.Join(cardErr, host.close())
}

// releaseCardLocked gives back the card state, its prompt caches and what requests made on the card first and the
// weight stores, executor and device worker last, and leaves the runner the zero cardState it had before its load.
func (r heldRunner) releaseCardLocked() error {
	r.reading.Lock()
	defer r.reading.Unlock()
	caches := r.detachPromptCaches()
	_, cacheErr := releasePromptCaches(caches)
	err := errors.Join(
		cacheErr,
		r.releaseSpanSlots(),
		r.releaseHyperDraftHistory(),
		releaseKept(&r.qsaRope, func(rope *qsaRope) error { return rope.buffer.Release() }),
		r.releaseQSAStage(),
		r.freeQSASession(),
		r.qsaWindow.release(),
		r.strata.close(r.cuda),
		r.strataDraft.close(),
		closeAcceleratorResources(r.decodeWeights, r.rawWeights, r.deviceWeights, r.cuda, r.worker),
	)
	*r.cardState = cardState{}
	return err
}

// ReserveDeviceMemory makes room on the runner's card for another owner's allocation of bytes (a projector's beside it),
// moving its experts to host memory as its own allocations do; nothing for a runner without them.
func (r *Runner) ReserveDeviceMemory(ctx context.Context, bytes uint64) error {
	if r == nil {
		return nil
	}
	_, err := readCard(r, func(card cardReading) (struct{}, error) { return struct{}{}, card.cuda.ReserveMemory(ctx, bytes) })
	return err
}

func (s *cardState) detachPromptCaches() []*cachedPrompt {
	caches := s.promptCaches
	s.promptCaches = nil
	s.decodeSession, s.decodeSessions = nil, nil
	return caches
}

func releasePromptCaches(caches []*cachedPrompt) ([]*cachedPrompt, error) {
	var errs []error
	failed := caches[:0]
	for _, promptCache := range caches {
		held := promptCache.Boundaries[:0]
		for _, boundary := range promptCache.Boundaries {
			if err := boundary.Release(); err != nil {
				errs = append(errs, err)
				held = append(held, boundary)
			}
		}
		promptCache.Boundaries = held
		if promptCache.Device != nil {
			if err := promptCache.Device.Release(); err != nil {
				errs = append(errs, err)
				failed = append(failed, promptCache)
				continue
			}
		}
		promptCache.Device = nil
		if len(held) != 0 {
			failed = append(failed, promptCache)
		}
	}
	return failed, errors.Join(errs...)
}

func closeAcceleratorResources(
	decodeWeights *modeldevice.DeviceConvertedWeights,
	rawWeights *modeldevice.DeviceWeights,
	deviceWeights *modeldevice.DeviceConvertedWeights,
	cuda *executor.Executor,
	worker *device.Worker,
) error {
	var errs []error
	// The executor closes first: memory it lent the expert residency comes back while the residency lives.
	if cuda != nil {
		errs = append(errs, cuda.Close())
	}
	if decodeWeights != nil {
		errs = append(errs, decodeWeights.Close())
	}
	if rawWeights != nil {
		errs = append(errs, rawWeights.Close())
	}
	if deviceWeights != nil {
		errs = append(errs, deviceWeights.Close())
	}
	if worker != nil {
		errs = append(errs, worker.Close())
	}
	return errors.Join(errs...)
}

// hostResources is what the runner keeps on the host and closes last (Close).
type hostResources struct {
	file        *gguf.File
	hostWeights *model.HostTensorStore
	draft       *hyperDraft
	ngramRows   *model.HostRows
}

func (m *preparedModel) detachHost() hostResources {
	resources := hostResources{file: m.file, hostWeights: m.hostWeights, draft: m.hyperDraft, ngramRows: m.ngramRows}
	m.file, m.hostWeights, m.hyperDraft, m.ngramRows = nil, nil, nil, nil
	return resources
}

func (m *hostResources) close() error {
	if m.hostWeights != nil {
		m.hostWeights.Release()
		m.hostWeights = nil
	}
	errs := []error{m.draft.close(), m.ngramRows.Close()}
	if m.file != nil {
		errs = append(errs, m.file.Close())
	}
	return errors.Join(errs...)
}

func supportsControl(plan model.ModelPlan, spec model.Spec, layers int) bool {
	return plan.Forward().LayerCapture() && plan.CachedGraph() == model.CachedGraphDense &&
		!spec.NonCausalAttention && spec.NextNPredictLayers == 0 && layers == int(spec.BlockCount)
}

// SupportsControlVectors says this session can bind a map to a single request.
func (r *Runner) SupportsControlVectors() bool {
	return r != nil && r.hyperDraft == nil && supportsControl(r.program.Model, r.spec, len(r.weights.Layers))
}
