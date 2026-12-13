package inference

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"overgo/internal/checked"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// ProductPrecision is how a load multiplies a half-precision weight and an F32 input: the matrix axis of its projection
// path.
type ProductPrecision uint8

const (
	// NativeProducts multiplies in the weight's own precision on tensor cores, the input rounded to it
	// (tensor.MulMatComputeNativeTensorCore).
	NativeProducts ProductPrecision = iota + 1
	// ExactProducts keeps the input in F32 (tensor.MulMatComputeExact).
	ExactProducts
)

// String names the products as a record of them does.
func (p ProductPrecision) String() string {
	switch p {
	case NativeProducts:
		return "native"
	case ExactProducts:
		return "exact"
	}
	return "unknown"
}

// compute is the arithmetic a product of a half-precision weight and an F32 input takes at the precision.
func (p ProductPrecision) compute() tensor.MulMatCompute {
	if p == ExactProducts {
		return tensor.MulMatComputeExact
	}
	return tensor.MulMatComputeNativeTensorCore
}

// CachePrecision is what a load keeps its keys and values as: the KV axis of its projection path.
type CachePrecision uint8

const (
	// CellCache keeps them as int8 cells where every layer holds them (cellLayerSet), else as the type the runner's
	// attention reads (cacheTypeOf): the runner's own layout.
	CellCache CachePrecision = iota + 1
	// BF16Cache keeps them as BF16 with no cells, where every read of them widens BF16 (cacheTypeOf), else as F32.
	BF16Cache
	// F32Cache keeps them as F32 with no cells.
	F32Cache
	// FreshCellCache keeps them as CellCache does, and a prompt chunk that starts the cells reads its own keys and
	// values, unrounded (tensor.Builder.SetFreshPromptCells).
	FreshCellCache
)

// String names the cache as a record of it does.
func (c CachePrecision) String() string {
	switch c {
	case CellCache:
		return "cells"
	case BF16Cache:
		return "bf16"
	case F32Cache:
		return "f32"
	case FreshCellCache:
		return "fresh-cells"
	}
	return "unknown"
}

// cells reports whether the cache keeps int8 cells where every layer holds them.
func (c CachePrecision) cells() bool { return c == CellCache || c == FreshCellCache }

// ProjectionPath is how a load multiplies its projections and keeps its keys and values, an axis each: the open's
// choice for its checkpoint (servedProjections), which a measurement switches on one load (ServeProjections) to read
// several paths over the same weights.
type ProjectionPath struct {
	Products ProductPrecision
	Cache    CachePrecision
}

var (
	// NativeProjections multiplies natively and keeps the runner's own layout: every checkpoint's path before 4a5cebea1,
	// aa109b1a8's among them, and every checkpoint's but a native BF16 one with a tied K/V projection since.
	NativeProjections = ProjectionPath{NativeProducts, CellCache}
	// ExactProjections keeps each projection's input in F32 and the keys and values in an F32 cache with no cells: a
	// native BF16 checkpoint with a tied K/V projection's path from 4a5cebea1 until FreshProjections.
	ExactProjections = ProjectionPath{ExactProducts, F32Cache}
	// FreshProjections multiplies natively and keeps the runner's cells, a prompt chunk that starts them read over its
	// own keys and values (FreshCellCache): a native BF16 checkpoint with a tied K/V projection's path
	// (servedProjections).
	FreshProjections = ProjectionPath{NativeProducts, FreshCellCache}
)

// ProjectionPaths are the paths a load can be put on (ServeProjections), every products with every cache, each once.
func ProjectionPaths() []ProjectionPath {
	var paths []ProjectionPath
	for _, products := range []ProductPrecision{NativeProducts, ExactProducts} {
		for _, cache := range []CachePrecision{CellCache, BF16Cache, F32Cache, FreshCellCache} {
			paths = append(paths, ProjectionPath{products, cache})
		}
	}
	return paths
}

// String names the path as a record of it does: native and exact for the two a checkpoint is served on, which the
// paired serving records name so, and the products' and the cache's names for the others.
func (p ProjectionPath) String() string {
	switch p {
	case NativeProjections:
		return "native"
	case ExactProjections:
		return "exact"
	}
	return p.Products.String() + "-products-" + p.Cache.String() + "-cache"
}

// ParseProjectionPath is the path a record names (ProjectionPath.String).
func ParseProjectionPath(name string) (ProjectionPath, error) {
	for _, path := range ProjectionPaths() {
		if path.String() == name {
			return path, nil
		}
	}
	return ProjectionPath{}, fmt.Errorf("inference: no projection path is named %q", name)
}

// ErrProjectionFallback marks evidence a path did not produce: a load that realized another layout than the path asks,
// or graphs whose arithmetic is not the realized path's (fellBack).
var ErrProjectionFallback = errors.New("inference: the run fell back from its projection path")

// fellBack names how executed is not the realized path p's arithmetic, nil where it is: a product of a half-precision
// weight and an F32 input multiplied otherwise than p's products multiply it, attention read over cells where p keeps
// none or none where it keeps them, a prompt chunk read over its own keys and values where p reads none so or none
// where it does, or keys and values stored as BF16 where p keeps none or none where it keeps them.
func (p ProjectionPath) fellBack(executed []executor.PrecisionKey) error {
	cells, fresh, bf16 := false, false, false
	for _, key := range executed {
		cells = cells || key.Op == tensor.OpCellAttention
		fresh = fresh || key.FreshPrompt
		bf16 = bf16 || key.Op == tensor.OpCacheStore && key.Output == dtype.BF16
		half := len(key.Inputs) == tensor.PairedExtent && (key.Inputs[0] == dtype.BF16 || key.Inputs[0] == dtype.F16) && key.Inputs[1] == dtype.F32
		if key.Op == tensor.OpMulMat && half && key.Compute != p.Products.compute() {
			return fmt.Errorf("inference: the %s path multiplied %q", p, key.Name)
		}
	}
	if cells != p.Cache.cells() || fresh != (p.Cache == FreshCellCache) || bf16 != (p.Cache == BF16Cache) {
		return fmt.Errorf("inference: the %s path read attention cells %t, prompts over their own keys and values %t and stored BF16 keys and values %t",
			p, cells, fresh, bf16)
	}
	return nil
}

// ProjectionRun is how a run on a projection path went (RunOnProjections): the path the load realized and how the
// run's graphs computed.
type ProjectionRun struct {
	Realized ProjectionPath
	Executed executor.ExecutedPrecision
}

// RunOnProjections puts the loaded runner on path (ServeProjections), runs run on it and answers the path the load
// realized and how run's graphs computed (executor.RecordPrecision). A load that realized another layout than path asks,
// as a runner without cells does for CellCache or one whose attention reads no BF16 for BF16Cache, or graphs whose
// arithmetic is not the realized path's (fellBack), is a fallback: run's evidence is no evidence of path, and the error
// wraps ErrProjectionFallback. An error of run's own is answered as it is.
func (r *Runner) RunOnProjections(ctx context.Context, path ProjectionPath, run func() error) (ProjectionRun, error) {
	if err := r.ServeProjections(ctx, path); err != nil {
		return ProjectionRun{}, err
	}
	held, err := r.lockOpen()
	if err != nil {
		return ProjectionRun{}, err
	}
	realized, card := held.realizedProjections(), held.cuda
	r.mu.Unlock()
	if card == nil {
		return ProjectionRun{}, errors.New("inference: a projection run records the card's arithmetic")
	}
	stop := card.RecordPrecision()
	err = run()
	result := ProjectionRun{Realized: realized, Executed: stop()}
	if err != nil {
		return result, err
	}
	if realized != path {
		return result, fmt.Errorf("%w: the load realized %s for %s", ErrProjectionFallback, realized, path)
	}
	if err := realized.fellBack(result.Executed.Keys); err != nil {
		return result, fmt.Errorf("%w: %w", ErrProjectionFallback, err)
	}
	return result, nil
}

// realizedProjections is the path the load is on as its layout realized it: its products, and its cache as cells,
// BF16 or F32 by what the layout holds, cells the path reads fresh where it asks so.
func (r heldRunner) realizedProjections() ProjectionPath {
	realized := ProjectionPath{Products: r.card.projections.Products, Cache: F32Cache}
	switch {
	case r.cellLayers != nil && r.card.projections.Cache == FreshCellCache:
		realized.Cache = FreshCellCache
	case r.cellLayers != nil:
		realized.Cache = CellCache
	case r.cacheType == dtype.BF16:
		realized.Cache = BF16Cache
	}
	return realized
}

// PromptChunkTokens is the most tokens the runner reads of a prompt a chunk (devicePromptChunkTokens), a fact of its
// open.
func (r *Runner) PromptChunkTokens() int {
	if r == nil {
		return 0
	}
	return r.promptChunkTokens
}

// Projections is the path the runner multiplies its projections and keeps its cache on.
func (r *Runner) Projections() (ProjectionPath, error) {
	held, err := r.lockOpen()
	if err != nil {
		return ProjectionPath{}, err
	}
	defer r.mu.Unlock()
	return held.card.projections, nil
}

// ServeProjections puts the loaded runner on path: the graphs it builds after multiply as path does, and its cache takes
// path's layout (layOutCache). The prompt caches and kept decode sessions it holds were made on the path before, so it
// gives them back, and a request after it reads its prompt as one past the cache's capacity does. A restore keeps the
// path. Nothing serves through it: it is a paired measurement's switch between two paths on one load.
func (r *Runner) ServeProjections(ctx context.Context, path ProjectionPath) error {
	if _, err := ParseProjectionPath(path.String()); err != nil {
		return err
	}
	held, err := r.lockOpen()
	if err != nil {
		return err
	}
	defer r.mu.Unlock()
	if _, err := releasePromptCaches(ctx, held.detachPromptCaches()); err != nil {
		return err
	}
	held.card.projections = path
	held.layOutCache()
	return nil
}

// layOutCache decides the layers' cache layout on the card for the load's projection path: attention cells where every
// layer holds them, unless the open asked for the F32 cache or the path keeps BF16 or F32 (CachePrecision), the type the
// cache the cells leave keeps its keys and values at, and whether the runner decodes through Strata's verifier, which
// cells decide.
func (r heldRunner) layOutCache() {
	f32Cache := r.card.f32Cache || r.card.projections.Cache == F32Cache
	r.cellLayers = nil
	if !f32Cache && r.card.projections.Cache != BF16Cache {
		r.cellLayers = r.cellLayerSet()
	}
	r.cacheType = r.cacheTypeOf(f32Cache)
	r.qsaWindows = r.qsaWindowSet()
}

// UsableContext is the most tokens a sequence's cache holds on the runner's cache layout within budget bytes of the
// card, the card's free memory with the model loaded and nothing else held: the longest context, up to the model's,
// whose cache storage at the capacity a request of it takes (cacheCapacity) fits, weighed as a prompt read's admission
// weighs a new storage's buffers (newStorageBuffers, executor.AllocatedBytes). Zero where no context's storage fits. It
// reads nothing on the card, so two layouts on one load compare at one budget: an F32 cache, its sliding layers holding
// every token, against int8 cells whose sliding layers ring.
func (r *Runner) UsableContext(budget uint64) (uint32, error) {
	held, err := r.lockOpen()
	if err != nil {
		return 0, err
	}
	defer r.mu.Unlock()
	return held.usableContext(budget)
}

// usableContext is UsableContext with the runner held.
func (r heldRunner) usableContext(budget uint64) (uint32, error) {
	limit := r.spec.ContextLength
	if limit == 0 {
		return 0, errors.New("inference: a model without a context length has no usable context to weigh")
	}
	var weighErr error
	// The bytes grow with the tokens (cachePageCapacity and the cells' pages never shrink), so the first that does not
	// fit bounds the context.
	over := sort.Search(int(limit), func(index int) bool {
		bytes, err := r.sequenceCacheBytes(uint32(index) + 1)
		weighErr = errors.Join(weighErr, err)
		return err != nil || bytes > budget
	})
	return uint32(over), weighErr
}

// sequenceCacheBytes is the card bytes a new cache storage for a sequence of tokens takes on the runner's layout, at the
// capacity a read of them sizes it to (cacheCapacity): the buffers a prompt read allocates for it (newStorageBuffers)
// over the plan compileDeviceCacheTargetPlans makes of it, a layer each that keeps its own tokens holding each
// token-aligned key, value and state at its schema's leading extents and the capacity, and the cells of the layers that
// keep theirs in cells; each buffer in the class the executor allocates it at.
func (r heldRunner) sequenceCacheBytes(tokens uint32) (uint64, error) {
	capacity := r.cacheCapacity(nil, tokens, 0)
	plan := deviceCacheTargetPlan{}
	if r.qsaLayers != nil {
		plan.qsaCapacity = qsaCapacity(capacity)
	}
	if r.cellLayers != nil {
		plan.cellCapacity = cellCapacity(capacity)
	}
	for layer := range r.weights.Layers {
		// A layer over cells keeps its tokens in them, no cache value of its own.
		if r.layerProgram(layer).Layer().SharedKV || r.holdsCells(layer) {
			continue
		}
		_, schema, err := r.deviceCacheSchema(layer, tokens)
		if err != nil {
			return 0, err
		}
		states := []model.CacheState[model.CacheValueSchema]{schema.Primary.Key, schema.Primary.Value}
		schema.RangeStates(func(_ model.CacheStateName, state model.CacheState[model.CacheValueSchema]) {
			states = append(states, state)
		})
		for _, state := range states {
			if !state.Mode.TokenAligned() {
				continue
			}
			shape, ok := tensor.WithTrailingExtent(state.Value.Shape, uint64(capacity))
			if !ok {
				return 0, errors.New("inference: cache capacity shape is invalid")
			}
			elements, err := shape.Elements()
			if err != nil {
				return 0, err
			}
			if plan.elements, ok = checked.Add64(plan.elements, elements); !ok {
				return 0, errors.New("inference: cache storage extent overflows")
			}
		}
	}
	sizes, err := r.newStorageBuffers(plan)
	if err != nil {
		return 0, err
	}
	return executor.AllocatedBytes(sizes...)
}
