package inference

import (
	"errors"
	"fmt"
	"slices"

	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
)

type decodeDynamicKind uint8

const (
	decodeDynamicTokenRows decodeDynamicKind = iota
	decodeDynamicPositions
	decodeDynamicAttention
	decodeDynamicCacheAppend
	// decodeDynamicQueryStart is a block selection's or a sparse attention's first query, the past's token count.
	decodeDynamicQueryStart
	// decodeDynamicQSACells is a QSA step's cells, from the past's token count.
	decodeDynamicQSACells
	// decodeDynamicCells is an attention cell step's cells, from the past's token count.
	decodeDynamicCells
)

type decodeDynamicSlot struct {
	node       *tensor.Tensor
	branch     int
	kind       decodeDynamicKind
	value      tensor.Attributes
	positions  [4][]uint32
	attention  *tensor.AttentionAttributes
	append     *tensor.CacheAppendAttributes
	queryStart *uint32
	// qsa is a QSA step's attributes and qsaOffset its first cell's distance from the past's tokens.
	qsa       *tensor.QSAAttentionAttributes
	qsaOffset uint32
	// cells is an attention cell step's attributes, its first cell the past's tokens.
	cells *tensor.CellAttentionAttributes
}

type decodeSessionIdentity struct {
	capacity uint32
	// source is the page capacity of the past cache the program was
	// compiled to read: the cache-append copy's extent. Two pasts can share
	// the target capacity while their pages differ (256 tokens on a
	// 256-token page, 300 on a 512-token page both append into 512), and a
	// session compiled for the larger page reads past the smaller one.
	source     uint32
	branches   uint32
	tokenCount uint32
	output     deviceOutputPlan
	// blockSelection holds whether the step's block-sparse layers select attention blocks, which changes the graph's structure.
	blockSelection bool
	adapters       [32]byte
	// checkpoints are the span's token counts after which its layers keep their fixed state, each adding a scan and
	// outputs.
	checkpoints [maxSpanCheckpoints]uint32
	// window holds whether the step is a verify window over its sequence's live state (deviceBatchAppend.Window).
	window bool
	// ownRow holds whether the step's token brings its embedding row (deviceBatchAppend.ownRow).
	ownRow bool
}

func (i decodeSessionIdentity) matches(
	capacity, source, tokenCount uint32,
	output deviceOutputPlan,
	blockSelection bool,
	adapters [32]byte,
) bool {
	return i.capacity == capacity && i.source == source && i.branches > 0 && i.tokenCount == tokenCount &&
		i.output == output && i.blockSelection == blockSelection && i.adapters == adapters
}

type decodeSessionBranchPlan struct {
	cacheInputs []decodeCacheInputPlan
	feedback    decodeInputSlot
}

type decodeInputSlot struct {
	slot    executor.InputSlot
	present bool
}

type decodeStateInputSlot struct {
	name model.CacheStateName
	slot executor.InputSlot
}

type decodeCacheInputPlan struct {
	key, value decodeInputSlot
	states     []decodeStateInputSlot
}

type decodeSessionPlan struct {
	identity   decodeSessionIdentity
	targets    []deviceCacheTargetPlan
	attributes *executor.RuntimeAttributes
	dynamic    []decodeDynamicSlot
	branches   []decodeSessionBranchPlan
}

func compileDecodeSessionPlan(
	compiled *executor.CompiledGraph,
	graphs []deviceBatchGraph,
	targets []deviceCacheTargetPlan,
	identity decodeSessionIdentity,
) (decodeSessionPlan, error) {
	if compiled == nil || identity.capacity == 0 || identity.branches == 0 || identity.tokenCount == 0 ||
		len(graphs) != int(identity.branches) || len(targets) != len(graphs) {
		return decodeSessionPlan{}, errors.New("inference: decode session identity is invalid")
	}
	plan := decodeSessionPlan{
		identity: identity, targets: targets, attributes: compiled.NewRuntimeAttributes(),
		branches: make([]decodeSessionBranchPlan, len(graphs)),
	}
	positionRow := func(graph deviceBatchGraph, node *tensor.Tensor) bool {
		return slices.Contains(graph.positionRows, node)
	}
	appendSlot := func(slot decodeDynamicSlot) error {
		if err := plan.attributes.Set(slot.node, slot.value); err != nil {
			return err
		}
		plan.dynamic = append(plan.dynamic, slot)
		return nil
	}
	for branch, graph := range graphs {
		if graph.feedback == nil && graph.tokenInput == nil {
			return decodeSessionPlan{}, errors.New("inference: decode session has no parameterized token input")
		}
		branchPlan := decodeSessionBranchPlan{cacheInputs: make([]decodeCacheInputPlan, len(graph.cacheInputs))}
		var err error
		branchPlan.feedback, err = compileDecodeInputSlot(compiled, graph.feedback)
		if err != nil {
			return decodeSessionPlan{}, err
		}
		for layer, inputs := range graph.cacheInputs {
			compiledInputs := &branchPlan.cacheInputs[layer]
			compiledInputs.key, err = compileDecodeInputSlot(compiled, inputs.key)
			if err != nil {
				return decodeSessionPlan{}, err
			}
			compiledInputs.value, err = compileDecodeInputSlot(compiled, inputs.value)
			if err != nil {
				return decodeSessionPlan{}, err
			}
			for _, name := range inputs.states.SortedNames() {
				// A state the graph never reads needs no binding (the lexical history, read on the host).
				slot, read := compiled.InputSlot(inputs.states[name].Value)
				if !read {
					continue
				}
				compiledInputs.states = append(compiledInputs.states, decodeStateInputSlot{name: name, slot: slot})
			}
		}
		plan.branches[branch] = branchPlan
		nodes, err := tensor.Topological(decodeGraphOutputs(graph, identity.output)...)
		if err != nil {
			return decodeSessionPlan{}, err
		}
		for _, node := range nodes {
			slot := decodeDynamicSlot{node: node, branch: branch}
			switch node.Op {
			case tensor.OpGetRows:
				// Both embedding gathers follow replayed tokens, except for
				// a supplied media row. Its per-layer gather always reads
				// the padding identity, independent of the placeholder.
				tokenRows := node == graph.tokenInput || node == graph.perLayerRows && !identity.ownRow
				if !tokenRows && !positionRow(graph, node) {
					continue
				}
				value := node.Attrs.(tensor.GetRowsAttributes)
				value.Rows = append([]uint32(nil), value.Rows...)
				slot.value, slot.positions[0] = &value, value.Rows
				if tokenRows {
					slot.kind = decodeDynamicTokenRows
				} else {
					slot.kind = decodeDynamicPositions
				}
			case tensor.OpRoPENormal, tensor.OpRoPENeoX:
				value := node.Attrs.(tensor.RoPEAttributes)
				value.Positions = append([]uint32(nil), value.Positions...)
				slot.kind, slot.value, slot.positions[0] = decodeDynamicPositions, &value, value.Positions
			case tensor.OpRoPEMulti:
				if len(node.Inputs) == tensor.PairedExtent {
					continue
				}
				value := node.Attrs.(tensor.RoPEMultiAttributes)
				for axis := range value.Positions {
					value.Positions[axis] = append([]uint32(nil), value.Positions[axis]...)
					slot.positions[axis] = value.Positions[axis]
				}
				slot.kind, slot.value = decodeDynamicPositions, &value
			case tensor.OpAttention:
				value := node.Attrs.(tensor.AttentionAttributes)
				slot.kind, slot.value, slot.attention = decodeDynamicAttention, &value, &value
			case tensor.OpCacheAppend:
				value := node.Attrs.(tensor.CacheAppendAttributes)
				slot.kind, slot.value, slot.append = decodeDynamicCacheAppend, &value, &value
			case tensor.OpTopK:
				value := node.Attrs.(tensor.TopKAttributes)
				if value.BlockSize == 0 {
					continue
				}
				slot.kind, slot.value, slot.queryStart = decodeDynamicQueryStart, &value, &value.QueryStart
			case tensor.OpSparseAttention:
				value := node.Attrs.(tensor.SparseAttentionAttributes)
				slot.kind, slot.value, slot.queryStart = decodeDynamicQueryStart, &value, &value.QueryStart
			case tensor.OpQSAAttention:
				value := node.Attrs.(tensor.QSAAttentionAttributes)
				value.Cells = slices.Clone(value.Cells)
				slot.kind, slot.value, slot.qsa = decodeDynamicQSACells, &value, &value
				slot.qsaOffset = value.Cells[0] - graph.pastTokens
			case tensor.OpCellAttention:
				value := node.Attrs.(tensor.CellAttentionAttributes)
				value.Cells = slices.Clone(value.Cells)
				slot.kind, slot.value, slot.cells = decodeDynamicCells, &value, &value
			default:
				continue
			}
			if err := appendSlot(slot); err != nil {
				return decodeSessionPlan{}, fmt.Errorf("inference: compile decode slot %s: %w", node.Op, err)
			}
		}
	}
	return plan, nil
}

func compileDecodeInputSlot(compiled *executor.CompiledGraph, node *tensor.Tensor) (decodeInputSlot, error) {
	if node == nil {
		return decodeInputSlot{}, nil
	}
	slot, ok := compiled.InputSlot(node)
	if !ok {
		return decodeInputSlot{}, fmt.Errorf("inference: decode input %q is not compiled", node.Name)
	}
	return decodeInputSlot{slot: slot, present: true}, nil
}

func decodeGraphOutputs(graph deviceBatchGraph, output deviceOutputPlan) []*tensor.Tensor {
	var result []*tensor.Tensor
	// Shared-KV aliases: collect each output once.
	seen := make(map[*tensor.Tensor]struct{})
	// Collect state before later layers keep its full history live.
	for layer := range graph.keys {
		// A verify window's layers keep their fixed state where it sits and output none.
		for _, node := range graph.states[layer].AppendValues([]*tensor.Tensor{graph.keys[layer], graph.values[layer]}) {
			if node != nil {
				result = appendUniqueGraphOutputs(result, seen, node)
			}
		}
	}
	// A verify window's rows for its commit, and a one-token window's commits of state no other output reads.
	for _, window := range graph.window {
		parts := windowParts(window)
		for _, node := range append(parts[:], window.Kept) {
			if node != nil {
				result = appendUniqueGraphOutputs(result, seen, node)
			}
		}
	}
	// A span's checkpoints follow every layer's state, so the states keep their places in a span slot.
	for _, checkpoints := range graph.checkpoints {
		for _, checkpoint := range checkpoints {
			for _, node := range checkpoint.States.AppendValues([]*tensor.Tensor{checkpoint.Key, checkpoint.Value}) {
				if node != nil {
					result = appendUniqueGraphOutputs(result, seen, node)
				}
			}
		}
	}
	if graph.hidden != nil {
		result = appendUniqueGraphOutputs(result, seen, graph.hidden)
	}
	if output.encoder != nil {
		result = appendUniqueGraphOutputs(result, seen, output.encoder.residuals...)
	}
	return appendUniqueGraphOutputs(result, seen, output.graphOutputs(graph)...)
}

func appendUniqueGraphOutputs(
	outputs []*tensor.Tensor,
	seen map[*tensor.Tensor]struct{},
	candidates ...*tensor.Tensor,
) []*tensor.Tensor {
	for _, node := range candidates {
		if _, duplicate := seen[node]; duplicate {
			continue
		}
		seen[node] = struct{}{}
		outputs = append(outputs, node)
	}
	return outputs
}

func (p *decodeSessionPlan) updateBranch(
	branch int,
	rows []uint32,
	position, pastTokens uint32,
) error {
	if p == nil || p.attributes == nil {
		return errors.New("inference: decode session plan is unavailable")
	}
	if branch < 0 || branch >= len(p.branches) || int(p.identity.tokenCount) != len(rows) {
		return errors.New("inference: decode session branch is invalid")
	}
	if uint64(pastTokens)+uint64(p.identity.tokenCount) > uint64(p.identity.capacity) {
		return errors.New("inference: decode session exceeds capacity")
	}
	for index := range p.dynamic {
		slot := &p.dynamic[index]
		if slot.branch != branch {
			continue
		}
		switch slot.kind {
		case decodeDynamicTokenRows:
			if len(slot.positions[0]) != len(rows) {
				return errors.New("inference: decode token-row count changed")
			}
			copy(slot.positions[0], rows)
		case decodeDynamicPositions:
			for _, target := range slot.positions {
				if len(target) == 0 {
					continue
				}
				if len(target) != len(rows) {
					return errors.New("inference: decode position count changed")
				}
				for offset := range target {
					target[offset] = position + uint32(offset)
				}
			}
		case decodeDynamicAttention:
			slot.attention.QueryStart = pastTokens
			slot.attention.KeyValueTokens = pastTokens + p.identity.tokenCount
		case decodeDynamicCacheAppend:
			slot.append.Offset = pastTokens
		case decodeDynamicQueryStart:
			*slot.queryStart = pastTokens
		case decodeDynamicQSACells:
			for index := range slot.qsa.Cells {
				slot.qsa.Cells[index] = pastTokens + slot.qsaOffset + uint32(index)
			}
		case decodeDynamicCells:
			for index := range slot.cells.Cells {
				slot.cells.Cells[index] = pastTokens + uint32(index)
			}
		}
	}
	return nil
}
