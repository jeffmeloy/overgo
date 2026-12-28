package inference

import (
	"context"
	"errors"
	"math"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tokenizer"
)

// A cohort's cells share one allocation per generation of page capacities.
// The step records index the combined table. Rotary positions stay local.
type cellBatch struct {
	rows            tensor.PackedCellRows
	positions, last []uint32
	tokens          []tokenizer.TokenID
	capacity        uint32
	prompt          bool
}

func (r *Runner) planCellBatch(appends []deviceBatchAppend) (*cellBatch, error) {
	p := &cellBatch{prompt: appends[0].Past == nil}
	n := len(appends)
	p.rows = tensor.PackedCellRows{Cells: make([]uint32, 0, n), Bases: make([]uint32, 0, n)}
	p.tokens = make([]tokenizer.TokenID, 0, n)
	p.positions, p.last = make([]uint32, 0, n), make([]uint32, 0, n)
	for _, item := range appends {
		if item.Projected != nil || (item.Past == nil) != p.prompt || !p.prompt && len(item.Tokens) != 1 {
			return nil, nil
		}
		// Keep a fresh prompt within the decode arithmetic of both arms.
		if p.prompt && len(p.tokens)+len(item.Tokens) > tensor.GatedDeltaFusedTokens {
			return nil, nil
		}
		var past, position uint32
		if item.Past != nil {
			past, position = item.Past.Tokens, item.Past.Position
			if item.Past.storage == nil || item.Past.storage.cells == nil || past == 0 || item.Past.storedCapacity() < past ||
				item.Past.staleLive() || item.Past.staleCells() {
				return nil, errors.New("inference: packed step has no live cell prefix")
			}
		}
		sequence, err := r.planForwardSequence(item.Tokens, past, position)
		if err != nil {
			return nil, err
		}
		capacity := cellCapacity(r.cacheCapacity(item.Past, past+uint32(len(item.Tokens)), item.Reserve))
		if capacity == 0 || uint64(p.capacity)+uint64(capacity) > math.MaxInt32 {
			return nil, errors.New("inference: packed cells exceed device addressing")
		}
		for i := range item.Tokens {
			p.rows.Bases = append(p.rows.Bases, p.capacity)
			p.rows.Cells = append(p.rows.Cells, p.capacity+past+uint32(i))
		}
		p.capacity += capacity
		p.tokens = append(p.tokens, item.Tokens...)
		p.positions = append(p.positions, sequence.positions...)
		p.last = append(p.last, uint32(len(p.tokens)-1))
	}
	return p, nil
}

// A ragged fresh prompt has no rectangular recurrent time axis. Run the
// scans from zero separately and join their outputs in sequence order.
func (p *cellBatch) promptLayer(program model.CompiledLayerProgram, block model.CachedBlockContext, weights model.LayerGraphWeights) (model.DenseBlockResult, error) {
	var out model.DenseBlockResult
	b := block.Builder
	width := block.Input.Shape.Dims[0]
	join := func(a, v *tensor.Tensor) *tensor.Tensor {
		if a == nil {
			return v
		}
		return b.Concat(a, v, uint32(a.Shape.Rank-1))
	}
	start := uint32(0)
	for _, last := range p.last {
		row := block
		row.Positions = p.positions[start : last+1]
		row.TokenRows = block.TokenRows[start : last+1]
		row.Input = b.FlatSlice(block.Input, uint64(start)*width, width, uint64(len(row.Positions)))
		result, err := program.Build(row, weights)
		if err != nil {
			return out, err
		}
		if result.Key == nil || result.Value == nil || len(result.States) != 0 {
			return out, errors.New("inference: packed prompt requires paired recurrent state")
		}
		conv := result.Key.Shape.Dims
		out.Output = join(out.Output, result.Output)
		out.Key = join(out.Key, b.Reshape(result.Key, conv[0], conv[1], 1))
		out.Value = join(out.Value, result.Value)
		if err := b.Err(); err != nil {
			return out, err
		}
		start = last + 1
	}
	return out, nil
}

// rowView points an ordinary branch at its own pools. Its table is the
// identity starting at zero, even for a row in the middle of the batch.
func (r *Runner) rowView(owner *deviceCacheStorage, base, capacity uint32) *deviceCacheStorage {
	row := &attentionCells{parent: owner, base: base, capacity: capacity, pageTable: owner.cells.pageTable, layers: make([]attentionLayerCells, len(r.cellLayers))}
	row.pageTable.Shape = tensor.MustShape(uint64(capacity) / tensor.CellPageCells)
	row.pageTable.CapacityBytes = uint64(capacity) / tensor.CellPageCells * i32Bytes
	for i, held := range owner.cells.layers {
		if !r.holdsCells(i) {
			continue
		}
		codes, scales := r.cellLayerBytes(i)
		view := func(v executor.DeviceValue, stride uint64) executor.DeviceValue {
			v.Pointer += driver.DevicePtr(uint64(base) * stride)
			v.Shape.Dims[1] = v.Shape.Dims[1] / uint64(owner.cells.capacity) * uint64(capacity)
			v.CapacityBytes = uint64(capacity) * stride
			return v
		}
		row.layers[i] = attentionLayerCells{
			keyCodes: view(held.keyCodes, codes), valueCodes: view(held.valueCodes, codes),
			keyScales: view(held.keyScales, scales), valueScales: view(held.valueScales, scales),
		}
	}
	return &deviceCacheStorage{refs: 1, cells: row, keys: make([]executor.DeviceValue, len(row.layers)), values: make([]executor.DeviceValue, len(row.layers))}
}

func (p *cellBatch) sharedPools(appends []deviceBatchAppend) *deviceCacheStorage {
	if p.prompt {
		return nil
	}
	var owner *deviceCacheStorage
	for i, item := range appends {
		s := item.Past.storage
		if s.holders() != 1 || s.cells.parent == nil || s.cells.base != p.rows.Bases[i] || s.cells.capacity <= item.Past.Tokens {
			return nil
		}
		if i == 0 {
			owner = s.cells.parent
		}
		if s.cells.parent != owner || owner.cells.capacity != p.capacity {
			return nil
		}
	}
	return owner
}

func (p *cellBatch) pools(ctx context.Context, r heldRunner, appends []deviceBatchAppend) ([]*deviceCacheStorage, error) {
	stores := make([]*deviceCacheStorage, len(appends))
	if p.sharedPools(appends) != nil {
		for i, item := range appends {
			if !item.Past.storage.retainThrough(item.Past.Tokens + 1) {
				return nil, errors.Join(errors.New("inference: packed cell row released"), releaseStorages(stores))
			}
			stores[i] = item.Past.storage
		}
		return stores, nil
	}
	cells, err := r.newAttentionCells(ctx, p.capacity)
	if err != nil {
		return nil, err
	}
	owner := &deviceCacheStorage{refs: len(appends), cells: cells}
	var copies []executor.DeviceRangeCopy
	var base uint32
	for i, item := range appends {
		end := p.capacity
		if i+1 < len(appends) {
			end = p.rows.Bases[p.last[i]+1]
		}
		stores[i] = r.rowView(owner, base, end-base)
		if item.Past != nil {
			copies = r.cellPageCopies(copies, stores[i].cells, item.Past.storage.cells, item.Past.Tokens)
		}
		base = end
	}
	if len(copies) != 0 {
		if err := r.cuda.CopyDeviceRanges(ctx, copies); err != nil {
			return nil, errors.Join(err, releaseStorages(stores))
		}
	}
	return stores, nil
}

func (b *ContinuousBatch) forwardCellRows(ctx context.Context, r heldRunner, appends []deviceBatchAppend,
	plan deviceOutputPlan,
) ([]*deviceKVCache, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, true, err
	}
	p, err := r.planCellBatch(appends)
	if err != nil || p == nil {
		return nil, false, err
	}
	stores, err := p.pools(ctx, r, appends)
	if err != nil {
		return nil, true, err
	}
	next, err := b.executeCellRows(ctx, r, p, stores[0].cells.parent.cells, appends, plan)
	if err != nil {
		return nil, true, errors.Join(err, releaseStorages(stores))
	}
	for i, cache := range next {
		cache.storage = stores[i]
		cache.storage.cells.written = cache.Tokens
	}
	return next, true, nil
}

func (b *ContinuousBatch) executeCellRows(ctx context.Context, r heldRunner, p *cellBatch, pools *attentionCells,
	appends []deviceBatchAppend, plan deviceOutputPlan,
) (next []*deviceKVCache, err error) {
	var past *deviceKVCache
	var selection executor.DeviceValue
	var owner *executor.RetainedOutputs
	if !p.prompt {
		past, selection, owner, err = r.packDeviceBatchCaches(ctx, appends, newGreedyFeedback(plan, appends))
		if err != nil {
			return nil, err
		}
		if owner != nil {
			defer func() {
				if releaseErr := owner.Release(); releaseErr != nil {
					err = errors.Join(err, releaseErr)
					for _, cache := range next {
						err = errors.Join(err, cache.Release())
					}
					next = nil
				}
			}()
		}
	}
	identity := decodeSessionIdentity{capacity: p.capacity, branches: 1, tokenCount: uint32(len(p.tokens)), output: plan, adapters: r.currentAdapterSignature()}
	session := b.cellSession
	if !p.prompt && session != nil && session.program.identity == identity &&
		(session.graphs[0].feedback != nil) == (selection.Pointer != 0) && session.program.updateCellRows(p) {
		if err := bindParameterizedDecodeInputs(session, []deviceBatchAppend{{Past: past}}, greedyFeedback{selection}); err != nil {
			return nil, err
		}
	} else {
		session, err = r.compilePackedBatch(ctx, p.tokens, past, selection, plan, p)
		if err != nil {
			return nil, err
		}
		if !p.prompt {
			session.program, err = compileDecodeSessionPlan(session.execution.Graph, session.graphs, []deviceCacheTargetPlan{{}}, identity)
			if err != nil {
				return nil, err
			}
			b.cellSession = session
		}
	}
	execution := session.execution
	graph := session.graphs[0]
	if err := bindCellInputs(execution.Graph, execution.Inputs, graph.cellInputs, pools); err != nil {
		return nil, err
	}
	execute := r.cuda.ExecuteRetainedCompiled
	if p.prompt {
		execute = r.cuda.ExecuteRetainedCompiledOnce
	}
	retained, err := execute(ctx, execution.Graph, session.hostFeeds, execution.Inputs, nil, session.program.attributes)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, errors.Join(err, retained.Release())
	}
	return r.assemblePackedCaches(ctx, retained, graph, appends, plan)
}

// Rebind every token's own rotary position and absolute cell on replay.
// A different partition of the same total capacity needs a new graph.
func (s *decodeSessionPlan) updateCellRows(p *cellBatch) bool {
	for _, slot := range s.dynamic {
		switch slot.kind {
		case decodeDynamicTokenRows:
			for i, token := range p.tokens {
				slot.positions[0][i] = uint32(token)
			}
		case decodeDynamicPositions:
			for _, axis := range slot.positions {
				copy(axis, p.positions)
			}
		case decodeDynamicCells:
			if !slices.Equal(slot.cells.Bases, p.rows.Bases) {
				return false
			}
			copy(slot.cells.Cells, p.rows.Cells)
		default:
			return false
		}
	}
	return true
}
