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

// ProjectionPath is how a load multiplies its projections and keeps its keys and values: the open's choice for its
// checkpoint (servedProjections), which a paired serving measurement switches on one load (ServeProjections) to read
// two paths over the same weights.
type ProjectionPath uint8

const (
	// NativeProjections multiplies each half-precision projection in its weight's own precision on tensor cores, its
	// input rounded to it, and keeps the cache the runner's layers allow: attention cells where every layer holds them
	// (cellLayerSet), else the cache type the runner's attention reads (cacheTypeOf). Every checkpoint's path before
	// 4a5cebea1, aa109b1a8's among them, and every checkpoint's but a native BF16 one with a tied K/V projection since.
	NativeProjections ProjectionPath = iota + 1
	// ExactProjections keeps each projection's input in F32 and the keys and values in an F32 cache with no cells
	// (servedProjections).
	ExactProjections
)

// projectionPaths are the paths a load can be put on (ServeProjections), each once.
var projectionPaths = []ProjectionPath{NativeProjections, ExactProjections}

// String names the path as a record of it does.
func (p ProjectionPath) String() string {
	switch p {
	case NativeProjections:
		return "native"
	case ExactProjections:
		return "exact"
	}
	return "unknown"
}

// ParseProjectionPath is the path a record names (ProjectionPath.String).
func ParseProjectionPath(name string) (ProjectionPath, error) {
	for _, path := range projectionPaths {
		if path.String() == name {
			return path, nil
		}
	}
	return 0, fmt.Errorf("inference: no projection path is named %q", name)
}

// fellBack names how executed is not the path's arithmetic, nil where it is: a product of a half-precision weight and
// an F32 input multiplied otherwise than the path multiplies it (tensor.MulMatComputeNativeTensorCore on native
// projections, tensor.MulMatComputeExact on exact ones), or attention read over cells where the layout keeps none, or
// none where it keeps them (cells).
func (p ProjectionPath) fellBack(executed []executor.PrecisionKey, cells bool) error {
	compute := tensor.MulMatComputeNativeTensorCore
	if p == ExactProjections {
		compute = tensor.MulMatComputeExact
	}
	read := false
	for _, key := range executed {
		read = read || key.Op == tensor.OpCellAttention
		half := len(key.Inputs) == tensor.PairedExtent && (key.Inputs[0] == dtype.BF16 || key.Inputs[0] == dtype.F16) && key.Inputs[1] == dtype.F32
		if key.Op == tensor.OpMulMat && half && key.Compute != compute {
			return fmt.Errorf("inference: the %s path multiplied %q", p, key.Name)
		}
	}
	if read != cells {
		return fmt.Errorf("inference: the %s path read attention cells %t where its layout holds them %t", p, read, cells)
	}
	return nil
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
		return 0, err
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
// layer holds them, unless the open asked for the F32 cache or the path keeps it (ExactProjections), the type the cache
// the cells leave keeps its keys and values at, and whether the runner decodes through Strata's verifier, which cells
// decide.
func (r heldRunner) layOutCache() {
	f32Cache := r.card.f32Cache || r.card.projections == ExactProjections
	r.cellLayers = nil
	if !f32Cache {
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
