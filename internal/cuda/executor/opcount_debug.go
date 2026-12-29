package executor

import (
	"cmp"
	"fmt"
	"os"
	"slices"

	"overgo/internal/envsetting"
	"overgo/internal/tensor"
	"overgo/internal/tensor/planner"
)

func dumpResourceMemory(resources *executorResources) {
	if envsetting.Neutral("OVERGO_MEMORY_PLAN", "prints a graph's memory plan") == "" || resources == nil {
		return
	}
	var pool, free uint64
	for _, lease := range resources.buffers.allocations {
		pool += lease.size
	}
	for size, pointers := range resources.buffers.free {
		free += size * uint64(len(pointers))
	}
	var staging, scores uint64
	if resources.blas != nil {
		staging, scores = resources.blas.stagingBytes, resources.blas.scoreBytes
	}
	fmt.Fprintf(os.Stderr, "[memory-resources] arena=%d staging=%d scores=%d q8=%d pool=%d free=%d\n",
		resources.arenaSize, staging, scores, resources.q8Input.stagingBytes, pool, free)
}

// OVERGO_OP_COUNTS=1: dump per-graph launch composition at compile time.
func dumpOpCounts(compiled *CompiledGraph) {
	if envsetting.Neutral("OVERGO_OP_COUNTS", "prints a graph's operation counts") == "" && envsetting.Neutral("OVERGO_MEMORY_PLAN", "prints a graph's memory plan") == "" {
		return
	}
	if envsetting.Neutral("OVERGO_MEMORY_PLAN", "prints a graph's memory plan") != "" {
		// What the arena holds where an allocation reaches its top, in address order: the tensors a cut has to reach
		// and the holes between them, which the largest allocations alone do not show. A view is held at its root's
		// offset, so each offset is listed once, by its largest holder.
		top := 0
		for _, allocation := range compiled.memory.Allocations {
			if allocation.Offset+allocation.Size == compiled.memory.ArenaSize {
				top = allocation.First
				break
			}
		}
		held := make(map[uint64]planner.Allocation)
		for _, allocation := range compiled.memory.Allocations {
			if allocation.First <= top && top <= allocation.Last && allocation.Size > held[allocation.Offset].Size {
				held[allocation.Offset] = allocation
			}
		}
		var live uint64
		allocations := make([]planner.Allocation, 0, len(held))
		for _, allocation := range held {
			live += allocation.Size
			allocations = append(allocations, allocation)
		}
		slices.SortFunc(allocations, func(a, b planner.Allocation) int { return cmp.Compare(b.Size, a.Size) })
		allocations = allocations[:min(20, len(allocations))]
		slices.SortFunc(allocations, func(a, b planner.Allocation) int { return cmp.Compare(a.Offset, b.Offset) })
		fmt.Fprintf(os.Stderr, "[memory-plan] arena=%d allocations=%d held=%d at its top\n", compiled.memory.ArenaSize, len(compiled.memory.Allocations), live)
		for _, allocation := range allocations {
			fmt.Fprintf(os.Stderr, "[memory-plan]   offset=%d id=%d op=%s size=%d live=%d..%d shape=%v\n",
				allocation.Offset, allocation.Tensor.ID, allocation.Tensor.Op, allocation.Size, allocation.First, allocation.Last, allocation.Tensor.Shape.Dims)
		}
	}
	if envsetting.Neutral("OVERGO_OP_COUNTS", "prints a graph's operation counts") == "" {
		return
	}
	counts := make(map[string]int)
	launches := 0
	for _, node := range compiled.order {
		if node.Op == tensor.OpInput {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			counts["skipped:"+node.Op.String()]++
			continue
		}
		if _, elided := compiled.elided[node]; elided {
			counts["elided:"+node.Op.String()]++
			continue
		}
		if _, aliases, err := tensor.ResolveStorageView(node); err != nil {
			counts["unresolved view:"+node.Op.String()+": "+err.Error()]++
			continue
		} else if aliases {
			counts["alias:"+node.Op.String()]++
			continue
		}
		key := node.Op.String()
		fusion := compiled.nodes[compiled.orderIndexes[node]].fusion
		if fusion != nil {
			switch fusion.kind {
			case compiledFusionWeightedRMS:
				key = "fused:weighted_rms"
				if fusion.weightedRMS().addLeft != nil {
					key = "fused:weighted_rms_add"
				}
			case compiledFusionActivatedGate:
				key = "fused:activated_gate"
			case compiledFusionStreamSum:
				key = "fused:stream_sum"
			case compiledFusionStreamCombine:
				key = "fused:stream_combine"
			case compiledFusionScaledActivation:
				key = "fused:scaled_activation"
			case compiledFusionWeightedRMSGate:
				key = "fused:weighted_rms_gate"
			case compiledFusionQ8ArgmaxPartials, compiledFusionQ8ArgmaxReduction:
				key = "fused:q8_argmax"
			case compiledFusionBF16Gate:
				key = "fused:bf16_gate"
			case compiledFusionBF16ProjAdd:
				key = "fused:bf16_projection_add"
			case compiledFusionBF16Append:
				key = "fused:bf16_append"
			case compiledFusionBF16ArgmaxPartials, compiledFusionBF16ArgmaxReduction:
				key = "fused:bf16_argmax"
			case compiledFusionRopeAppend:
				key = "fused:rope_append"
			case compiledFusionCacheRows:
				key = "fused:cache_rows"
			case compiledFusionPartialRotary:
				key = "fused:partial_rotary"
			case compiledFusionAxisRoPE:
				key = "fused:axis_rope"
			case compiledFusionGatedBiasAdd:
				key = "fused:gated_bias_add"
			case compiledFusionGatedRMS:
				key = "fused:gated_rms"
			case compiledFusionPackedHeads:
				key = "fused:packed_heads"
			case compiledFusionPackedFeed:
				key = "fused:packed_feed"
			case compiledFusionBF16GeluLinear:
				key = "fused:bf16_gelu_linear"
			case compiledFusionLayerNormModulate:
				key = "fused:layer_norm_modulate"
			case compiledFusionGELUTanh:
				key = "fused:gelu_tanh"
			case compiledFusionBF16Attention:
				key = "fused:bf16_attention"
			}
		} else if node.Op == tensor.OpMulMat {
			left, right := node.Inputs[0], node.Inputs[1]
			key = fmt.Sprintf("mul_mat[%s %dx%d rhs=%d]",
				left.Type, left.Shape.Dims[0], left.Shape.Dims[1], right.Shape.Dims[1])
		}
		counts[key]++
		launches++
	}
	keys := make([]string, 0, len(counts))
	for key := range counts {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	fmt.Fprintf(os.Stderr, "[op-counts] graph nodes=%d launched=%d\n", len(compiled.order), launches)
	for _, key := range keys {
		fmt.Fprintf(os.Stderr, "[op-counts]   %-40s %d\n", key, counts[key])
	}
}
