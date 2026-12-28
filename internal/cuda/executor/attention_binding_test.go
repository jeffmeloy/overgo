package executor

import (
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// probeAttention counts launches of a compiled node with exactly its reserved scratch. Probe never opens the driver.
func probeAttention(t *testing.T, graph *CompiledGraph, node *tensor.Tensor, attributes tensor.Attributes) map[string]int {
	t.Helper()
	var functions functionSet
	for id := range functions {
		functions[id] = boundKernel{id: kernelFunctionID(id), argumentCount: kernelFunctionArgumentCounts[id]}
	}
	trace := &device.LaunchTrace{Probe: true, Census: make(map[string]int)}
	state := &device.State{Trace: trace}
	index := graph.orderIndexes[node]
	frame := graph.nodes[index]
	values := make([]driver.DevicePtr, len(graph.order))
	for i := range values {
		values[i] = driver.DevicePtr(i+1) << 36
	}
	pointers := launchPointerFrame{values: values, attribute: 1 << 45,
		slots: graph.operandSlots[frame.operandOffset : frame.operandOffset+len(node.Inputs)+1]}
	var blas *blasState
	if graph.attentionScoreBytes != 0 {
		blas = &blasState{scores: 1 << 46, scoreBytes: graph.attentionScoreBytes}
	}
	if fusion := frame.fusion; fusion != nil {
		pointers.slots = graph.operandSlots[fusion.operandOffset : fusion.operandOffset+fusion.operandCount]
		_, err := launchCompiledFusion(state, functions, blas, nil, node, fusion, pointers, nil)
		testcheck.NoError(t, err)
		return trace.Census
	}
	testcheck.NoError(t, frame.launcher(state, functions, blas, nil, node, attributes, pointers))
	return trace.Census
}

// TestAttentionBindingOwnsReadsAndScratch checks the kernels that actually consume the bound buffers after rewrites.
func TestAttentionBindingOwnsReadsAndScratch(t *testing.T) {
	t.Run("block beyond a full window", func(t *testing.T) {
		node, feeds := cellBlockBoundary(t)
		got := testcheck.Must(reference.Execute([]*tensor.Tensor{node}, feeds))(t)
		checkCellBlockBoundary(t, got[node].Data)
		graph := testcheck.Must(Compile(node))(t)
		// Two 64-cell partials per head, including the maximum and sum.
		if want := uint64(3 * 4 * 2 * (256 + 2) * 4); graph.attentionScoreBytes != want {
			t.Errorf("block crossing the window reserved %d bytes, want %d", graph.attentionScoreBytes, want)
		}
		live := node.Attrs.(tensor.CellAttentionAttributes)
		live.Reach = []uint32{66, 64, 65}
		if err := graph.NewRuntimeAttributes().Set(node, live); err == nil {
			t.Error("accepted a read past the last appended cell")
		}
		// A graph compiled for one partial can replay the same block at
		// the start of the sequence, but cannot cross the full window.
		plain := *node
		live.Reach = nil
		plain.Attrs = live
		one := testcheck.Must(Compile(&plain))(t).NewRuntimeAttributes()
		if err := one.Set(&plain, node.Attrs); err == nil {
			t.Error("accepted a second partial on a one-partial graph")
		}
		live.Cells, live.Reach = []uint32{0, 1, 2}, []uint32{1, 1, 2}
		testcheck.NoError(t, one.Set(&plain, live))
	})
	t.Run("growing window", func(t *testing.T) {
		const width, heads, span, capacity = 64, 4, 32, 1024
		b := tensor.NewBuilder()
		b.SetCacheAppendPlan(tensor.CacheAppendPlan{ActiveTokens: span, CapacityTokens: capacity})
		appendKV := func(name string) *tensor.Tensor {
			cache := floatInput(b, name, width, 1, capacity)
			rows := floatInput(b, name+"_append", width, 1, span)
			return b.AppendCache(cache, rows, 2)
		}
		q := floatInput(b, "q", width, heads, span)
		node := b.AttentionWithOptions(q, appendKV("k"), appendKV("v"), tensor.AttentionOptions{
			Scale: 0.125, Causal: true, QueryStart: span, Window: 96, KeyBias: floatInput(b, "bias", capacity),
		})
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		// Four head widths a score tile plus each row's maximum and sum, regardless of the initial 64 keys.
		if want := uint64(heads * span * (4*width + 2) * 4); graph.attentionScoreBytes != want || !graph.needBlas {
			t.Errorf("window reserved %d bytes, cuBLAS %t, want %d with cuBLAS", graph.attentionScoreBytes, graph.needBlas, want)
		}
		next := node.Attrs.(tensor.AttentionAttributes)
		for _, keys := range []uint32{2 * span, capacity} {
			next.QueryStart, next.KeyValueTokens = keys-span, keys
			override := graph.NewRuntimeAttributes()
			testcheck.NoError(t, override.Set(node, next))
			trace := probeAttention(t, graph, node, next)
			if !override.launchArguments || trace[kernelFunctionNames[kernelAttentionOnlineSoftmaxF32]] != 1 {
				t.Errorf("%d keys: host arguments %t, launches %v", keys, override.launchArguments, trace)
			}
		}
	})
	t.Run("short question after media", func(t *testing.T) {
		const width, heads, question = 256, 4, 11
		for _, prefix := range []uint32{0, 4, 20, 21, 30, 285} {
			b := tensor.NewBuilder()
			tokens := uint64(prefix) + question
			q := floatInput(b, "q", width, heads, question)
			k := floatInput(b, "k", width, 1, tokens)
			v := floatInput(b, "v", width, 1, tokens)
			node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{
				Scale: 0.0625, Causal: true, QueryStart: prefix, Window: 512,
			})
			testcheck.NoError(t, b.Err())
			graph := testcheck.Must(Compile(node))(t)
			trace := probeAttention(t, graph, node, node.Attrs)
			batched := trace[kernelFunctionNames[kernelAttentionOnlineSoftmaxF32]] != 0
			if batched != (prefix >= 21) {
				t.Errorf("prefix %d launched %v", prefix, trace)
			}
		}
	})
	t.Run("attention folded into residual", func(t *testing.T) {
		b := tensor.NewBuilder()
		round := func(name string, tokens uint64) *tensor.Tensor {
			return b.BF16Round(floatInput(b, name, 128, 2, tokens))
		}
		q, k, v := round("q", 16), round("k", 513), round("v", 513)
		read := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 1, ScoresInRegisters: true})
		sum := b.Add(b.Input("residual", dtype.F32, q.Shape), read)
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(sum))(t)
		fusion := graph.nodes[graph.orderIndexes[sum]].fusion
		if fusion == nil || fusion.kind != compiledFusionBF16Attention || !graph.nodes[graph.orderIndexes[read]].skipped {
			t.Fatal("expected the Add launch to own the BF16 attention")
		}
		if want := uint64(128 * 2 * 513 * 4); graph.attentionScoreBytes != want {
			t.Fatalf("packed BF16 keys and values reserved %d bytes, want %d", graph.attentionScoreBytes, want)
		}
	})
	t.Run("suffix and earlier span", func(t *testing.T) {
		b := tensor.NewBuilder()
		q := floatInput(b, "q", 64, 4, 2)
		k := b.Input("k", dtype.BF16, tensor.MustShape(64, 1, 1024))
		v := b.Input("v", dtype.BF16, k.Shape)
		node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 1, Causal: true, Window: 32})
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		next := node.Attrs.(tensor.AttentionAttributes)
		before := probeAttention(t, graph, node, next)
		next.QueryStart, next.KeyValueTokens = 510, 512
		override := graph.NewRuntimeAttributes()
		testcheck.NoError(t, override.Set(node, &next))
		after := probeAttention(t, graph, node, next)
		if !override.launchArguments || before[kernelFunctionNames[kernelAttentionOnlineBf16CacheF32]] != 1 ||
			after[kernelFunctionNames[kernelAttentionDecodeBf16CacheF32]] != 1 || after[kernelFunctionNames[kernelAttentionDecodeCombineF32]] != 1 {
			t.Fatalf("non-suffix and suffix shared a capture or read the wrong cache: %v then %v", before, after)
		}
	})
	t.Run("masked decode", func(t *testing.T) {
		b := tensor.NewBuilder()
		q := floatInput(b, "q", 64, 4, 1)
		k := floatInput(b, "k", 64, 1, 4096)
		v := b.Input("v", dtype.F32, k.Shape)
		node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 1, Causal: true, QueryStart: 4095, Window: 256,
			BlockIDs: floatInput(b, "blocks", 4096)})
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		trace := probeAttention(t, graph, node, node.Attrs)
		if graph.attentionScoreBytes != 0 || graph.needBlas || trace[kernelFunctionNames[kernelAttentionOnlineF32]] != 1 {
			t.Fatalf("masked read reserved %d bytes, cuBLAS %t, launches %v", graph.attentionScoreBytes, graph.needBlas, trace)
		}
	})
	t.Run("selected rows", func(t *testing.T) {
		b := tensor.NewBuilder()
		q := floatInput(b, "q", 256, 24, 2)
		k := floatInput(b, "k", 256, 2, 4096)
		v := b.Input("v", dtype.F32, k.Shape)
		ids := floatInput(b, "ids", 2048, 2)
		node := b.SparseAttentionWithOffset(q, k, v, ids, 1, true, 2046)
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		next := node.Attrs.(tensor.SparseAttentionAttributes)
		next.QueryStart = 4094
		override := graph.NewRuntimeAttributes()
		testcheck.NoError(t, override.Set(node, next))
		trace := probeAttention(t, graph, node, next)
		const want = 24 * 2 * 64 * (256 + 2) * 4
		if graph.needBlas || graph.attentionScoreBytes != want || override.launchArguments ||
			trace[kernelFunctionNames[kernelSparseAttentionSplitF32]] != 1 || trace[kernelFunctionNames[kernelAttentionDecodeCombineF32]] != 1 {
			t.Fatalf("selected read reserved %d bytes, cuBLAS %t, host arguments %t, launches %v", graph.attentionScoreBytes, graph.needBlas, override.launchArguments, trace)
		}
	})
}

// cellBlockBoundary puts the last visible value on a new page and a larger
// value just outside the block. Zero scores give each visible cell equal mass.
func cellBlockBoundary(t *testing.T) (*tensor.Tensor, map[*tensor.Tensor]reference.Value) {
	t.Helper()
	node := buildTestCellAttention(t, tensor.NewBuilder(), 256, 4, 2, tensor.CellAttentionAttributes{
		Cells: []uint32{63, 64, 65}, Capacity: 128, Window: 64, Scale: 1, Reach: []uint32{64, 64, 65},
	})
	x := node.Inputs
	feeds := make(map[*tensor.Tensor]reference.Value)
	for _, input := range x {
		feeds[input] = reference.Value{Shape: input.Shape, Data: make([]float32, testcheck.Must(input.Shape.Elements())(t))}
	}
	feeds[x[cellInputPageTable]].Data[1] = 1
	for i := range feeds[x[cellInputValue]].Data {
		feeds[x[cellInputValue]].Data[i] = 127 * float32(i/(2*256))
	}
	return node, feeds
}

func checkCellBlockBoundary(t *testing.T, got []float32) {
	t.Helper()
	means := []float32{127.0 / 65, 127.0 / 64, (127.0 + 254) / 64}
	if len(got) != len(means)*4*256 {
		t.Fatalf("unexpected block output length %d", len(got))
	}
	for i, value := range got {
		want := means[i/(4*256)]
		if !(value >= want-1e-6 && value <= want+1e-6) {
			t.Fatalf("block value %d = %g, want %g", i, value, want)
		}
	}
}

// TestMediaAttentionDispatch checks the compiled kernels and simultaneous scratch on the three media layouts.
func TestMediaAttentionDispatch(t *testing.T) {
	t.Setenv("OVERGO_PTX_ARCH", "")
	for _, tc := range []struct {
		name                    string
		heads, kv, rows, keys   uint64
		bias, native, registers bool
		regular                 kernelFunctionID
	}{
		{"Wan self", 12, 12, 32760, 32760, false, false, true, kernelAttentionFlashBf16F32},
		{"Wan cross", 12, 12, 32760, 512, false, false, true, kernelAttentionFlashBf16F32},
		{"Krea", 48, 12, 515, 515, true, false, false, kernelAttentionTiledBf16F32},
		{"MOSS", 24, 24, 1025, 1025, false, true, true, kernelAttentionRegistersBf16F32},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, eight := range []bool{false, true} {
				b := tensor.NewBuilder()
				head := func(name string, heads, tokens uint64) *tensor.Tensor {
					x := floatInput(b, name, 128, heads, tokens)
					if eight {
						return x
					}
					if tc.native {
						return b.BF16RoundNative(x)
					}
					return b.BF16Round(x)
				}
				opts := tensor.AttentionOptions{Scale: 1, EightBit: eight, ScoresInRegisters: tc.registers && !eight}
				if tc.bias {
					opts.KeyBias = floatInput(b, "bias", tc.keys)
				}
				node := b.AttentionWithOptions(head("q", tc.heads, tc.rows), head("k", tc.kv, tc.keys), head("v", tc.kv, tc.keys), opts)
				testcheck.NoError(t, b.Err())
				graph := testcheck.Must(Compile(node))(t)
				trace := probeAttention(t, graph, node, node.Attrs)
				expected := tc.regular
				want := tc.kv * tc.keys * 128 * 4
				if eight {
					expected = kernelAttentionSage128F32
					// Only codes, block scales and the two channel arrays survive packing.
					qBlocks, kBlocks := (tc.rows+63)/64, (tc.keys+63)/64
					_, want = alignedParts(0, []uint64{
						tc.heads * tc.rows * 128, tc.kv * tc.keys * 128, tc.kv * kBlocks * 64 * 128,
						tc.heads * qBlocks * 4, tc.kv * kBlocks * 4, tc.kv * 128 * 4, tc.kv * 128 * 4,
					})
					if trace[kernelFunctionNames[kernelSageQuantizeI8F32]] != 2 || trace[kernelFunctionNames[kernelSageQuantizeVFp8F32]] != 1 {
						t.Fatalf("missing quantization in %v", trace)
					}
					t.Setenv("OVERGO_PTX_ARCH", "sm80")
					fallback := probeAttention(t, graph, node, node.Attrs)
					if fallback[kernelFunctionNames[kernelAttentionTiledF32]] != 1 || len(fallback) != 1 {
						t.Fatalf("without FP8 got %v, want one tiled F32 read", fallback)
					}
				}
				if trace[kernelFunctionNames[expected]] != 1 || graph.attentionScoreBytes != want {
					t.Errorf("eight-bit %t: %v, %d B, want %s and %d B", eight, trace, graph.attentionScoreBytes, kernelFunctionNames[expected], want)
				}
			}
		})
	}
	for _, opts := range []tensor.AttentionOptions{
		{Scale: 1, EightBit: true, Causal: true},
		{Scale: 1, EightBit: true, Int8: true},
	} {
		b := tensor.NewBuilder()
		q := floatInput(b, "q", 128, 1, 64)
		if b.AttentionWithOptions(q, q, q, opts) != nil || b.Err() == nil {
			t.Errorf("admitted incompatible attention options %+v", opts)
		}
	}
}

// TestMixedAttentionWorkspace holds a single graph to the largest surviving
// read, even when kernel families and replay visibility differ.
func TestMixedAttentionWorkspace(t *testing.T) {
	t.Setenv("OVERGO_PTX_ARCH", "")
	b := tensor.NewBuilder()
	cell := buildTestCellAttention(t, b, 256, 4, 2, tensor.CellAttentionAttributes{Cells: []uint32{0}, Capacity: 128, Scale: 1})
	stream := buildTestQSA(b, []uint32{32897, 32898}, 65536, false, 8192, true)
	input := func(name string, width, heads, rows uint64) *tensor.Tensor {
		return floatInput(b, name, width, heads, rows)
	}
	grouped := b.AttentionWithOptions(b.BF16Round(input("image", 128, 48, 65)), b.BF16Round(input("joint_k", 128, 12, 577)),
		b.BF16Round(input("joint_v", 128, 12, 577)), tensor.AttentionOptions{Scale: 1, KeyBias: floatInput(b, "bias", 577)})
	flash := b.AttentionWithOptions(b.BF16Round(input("clip", 128, 12, 1000)), b.BF16Round(input("text_k", 128, 12, 512)),
		b.BF16Round(input("text_v", 128, 12, 512)), tensor.AttentionOptions{Scale: 1, ScoresInRegisters: true})
	sparse := b.SparseAttentionWithOffset(input("sparse", 256, 24, 2), input("past_k", 256, 2, 4096),
		input("past_v", 256, 2, 4096), floatInput(b, "selection", 2048, 2), 1, true, 2046)
	testcheck.NoError(t, b.Err())
	nodes := []*tensor.Tensor{cell, stream, flash, sparse, grouped}
	kernels := []kernelFunctionID{kernelStrataCellAttnChunkQ8256x2, kernelStrataPrefillKvAppendQ8, kernelAttentionFlashBf16F32, kernelSparseAttentionSplitF32, kernelAttentionTiledBf16F32}
	// Every prefix has a different maximum. Reversing the full list checks
	// that later small reads neither shrink nor add to that reservation.
	var largest uint64
	for i, node := range nodes {
		alone := testcheck.Must(Compile(node))(t)
		if alone.attentionScoreBytes <= largest {
			t.Fatalf("read %d needs %d B, preceding maximum %d B", i, alone.attentionScoreBytes, largest)
		}
		largest = alone.attentionScoreBytes
		graph := testcheck.Must(Compile(nodes[:i+1]...))(t)
		if graph.attentionScoreBytes != largest || graph.needBlas {
			t.Fatalf("prefix %d: %d bytes, cuBLAS %t, want %d without cuBLAS", i, graph.attentionScoreBytes, graph.needBlas, largest)
		}
	}
	graph := testcheck.Must(Compile(grouped, sparse, flash, stream, cell))(t)
	if graph.attentionScoreBytes != largest || graph.needBlas {
		t.Fatalf("reversed: %d bytes, cuBLAS %t", graph.attentionScoreBytes, graph.needBlas)
	}
	for i, node := range nodes {
		got := probeAttention(t, graph, node, node.Attrs)
		if got[kernelFunctionNames[kernels[i]]] != 1 {
			t.Errorf("read %d lost its dispatch: %v", i, got)
		}
	}
}
