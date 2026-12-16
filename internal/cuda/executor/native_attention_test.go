package executor

import (
	"fmt"
	"maps"
	"math"
	"testing"

	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestWanSitePrecision checks the surviving launches of a conditioned diffusion block.
// The speed preset changes self and text attention only. The storage policy
// independently controls the vision residual and the feed-forward epilogue.
func TestWanSitePrecision(t *testing.T) {
	for _, storage := range []bool{false, true} {
		for _, eight := range []bool{false, true} {
			for _, context := range []string{"text", "vision", "guided"} {
				t.Run(fmt.Sprintf("storage=%t/eight=%t/%s", storage, eight, context), func(t *testing.T) {
					checkWanBlockPrecision(t, storage, eight, context)
				})
			}
		}
	}
}

func checkWanBlockPrecision(t *testing.T, storage, eight bool, context string) {
	t.Helper()
	const (
		width, heads         = 128, 2
		dim                  = width * heads
		ffn                  = 2 * dim
		tokens, text, vision = 65, 512, 257
	)
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	input := func(name string, dims ...uint64) *tensor.Tensor {
		return b.Input(name, dtype.F32, tensor.MustShape(dims...))
	}
	weight := func(name string, cols, rows uint64) *tensor.Tensor {
		return b.Input(name, dtype.BF16, tensor.MustShape(cols, rows))
	}
	projections := func(prefix string) model.ConditionedDiffusionAttentionWeights {
		return model.ConditionedDiffusionAttentionWeights{
			Query: weight(prefix+"q", dim, dim), QueryBias: input(prefix+"qb", dim), QueryNorm: input(prefix+"qn", dim),
			Key: weight(prefix+"k", dim, dim), KeyBias: input(prefix+"kb", dim), KeyNorm: input(prefix+"kn", dim),
			Value: weight(prefix+"v", dim, dim), ValueBias: input(prefix+"vb", dim),
			Output: weight(prefix+"out", dim, dim), OutputBias: input(prefix+"ob", dim),
		}
	}
	weights := model.ConditionedDiffusionBlockWeights{
		Modulation: input("modulation", 6*dim), SelfAttention: projections("self"), CrossAttention: projections("text"),
		FFNExpand: weight("up", dim, ffn), FFNExpandBias: input("up_bias", ffn),
		FFNContract: weight("down", ffn, dim), FFNContractBias: input("down_bias", dim),
	}
	var positions [3][]uint32
	for axis := range positions {
		positions[axis] = make([]uint32, tokens)
	}
	options := model.ConditionedDiffusionBlockOptions{
		Dim: dim, Heads: heads, FFNDim: ffn, Epsilon: 1e-6, RotaryBase: 10000,
		AxisChannels: model.ThreeAxisRotaryChannels(width), AxisPositions: positions,
		RoundAttentionStorage: storage, EightBitAttention: eight,
	}
	if context == "guided" {
		options.Attention = [3]float64{4, 2.5, 0.25} // Wan NAG, Table 5.
	}
	program := testcheck.Must(model.CompileConditionedDiffusionProgram(options))(t)
	x, time := input("x", dim, tokens), input("time", 6*dim)
	textK, textV := input("text_k", width, heads, text), input("text_v", width, heads, text)
	want := map[uint64]int{tokens: 1, text: 1}
	var block model.ConditionedDiffusionBlockResult
	var visionK *tensor.Tensor
	switch context {
	case "guided":
		want[text]++
		block = testcheck.Must(program.BuildGuidedBlock(b, x, time, textK, textV,
			input("negative_k", width, heads, text), input("negative_v", width, heads, text), nil, nil, weights))(t)
	case "vision":
		want[vision]++
		visionK = input("image_k", width, heads, vision)
		block = testcheck.Must(program.BuildBlockWithExtraCross(b, x, time, textK, textV, visionK, input("image_v", width, heads, vision), weights))(t)
	default:
		block = testcheck.Must(program.BuildBlock(b, x, time, textK, textV, weights))(t)
	}
	graph := testcheck.Must(Compile(block.Output))(t)
	seen := map[uint64]int{}
	var residual, gelu bool
	for index, node := range graph.order {
		if node.Op == tensor.OpAttention {
			length := node.Inputs[1].Shape.Dims[2]
			seen[length]++
			wantEight := eight && length != vision
			a := node.Attrs.(tensor.AttentionAttributes)
			if a.EightBit != wantEight || a.ScoresInRegisters != (storage && !wantEight) {
				t.Errorf("%d keys: unexpected precision %+v", length, a)
			}
			for _, x := range node.Inputs[:3] {
				if (x.Op == tensor.OpBF16Round) != (storage && !wantEight) {
					t.Errorf("%d keys: unexpected input %v", length, x.Op)
				}
			}
		}
		if f := graph.nodes[index].fusion; f != nil {
			switch f.kind {
			case compiledFusionBF16Attention:
				if f.bf16Attention.key == visionK {
					residual = node == block.CrossAttention && f.bf16Attention.addInput == node.Inputs[0]
				}
			case compiledFusionBF16GeluLinear:
				gelu = f.bf16GeluLinear.projection.Inputs[0] == weights.FFNExpand
			}
		}
	}
	if !maps.Equal(seen, want) || residual != (storage && visionK != nil) || gelu != storage {
		t.Errorf("attention sites %v, fused vision residual %t, fused GELU %t", seen, residual, gelu)
	}
}

func nativeAttentionTestGraph(t *testing.T, tokens uint64) *tensor.Tensor {
	t.Helper()
	b := tensor.NewBuilder()
	q := b.Input("q", dtype.F32, tensor.MustShape(8, 4, tokens, 2))
	k := b.Input("k", dtype.F32, tensor.MustShape(8, 2, tokens, 2))
	v := b.Input("v", dtype.F32, tensor.MustShape(8, 2, tokens, 2))
	out := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: .25, Causal: true, NativeMath: true})
	if b.Err() != nil {
		t.Fatal(b.Err())
	}
	return out
}

func TestNativeAttentionSelection(t *testing.T) {
	for _, width := range []uint64{32, 128} {
		for _, native := range []bool{false, true} {
			b := tensor.NewBuilder()
			q := b.BF16Round(b.Input("q", dtype.F32, tensor.MustShape(width, 4, 16)))
			k := b.BF16Round(b.Input("k", dtype.F32, tensor.MustShape(width, 2, 16)))
			v := b.BF16Round(b.Input("v", dtype.F32, tensor.MustShape(width, 2, 16)))
			out := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: .25, NativeMath: native})
			compiled := testcheck.Must(Compile(out))(t)
			fusion := compiled.nodes[compiled.orderIndexes[out]].fusion
			want := !native && width == uint64(attentionBF16Width)
			if fused := fusion != nil && fusion.kind == compiledFusionBF16Attention; fused != want {
				t.Fatalf("attention fusion violates source selection: native=%v width=%d fused=%v want=%v", native, width, fused, want)
			}
		}
	}
	native := nativeAttentionTestGraph(t, 22)
	policy := native.Attrs.(tensor.AttentionAttributes)
	policy.Causal = false
	native.Attrs = policy
	compiled := testcheck.Must(Compile(native))(t)
	parameters := compiled.NewRuntimeAttributes()
	testcheck.NoError(t, parameters.Set(native, policy))
	policy.KeyValueTokens = 10
	if err := parameters.Set(native, policy); err == nil {
		t.Fatal("native static key extent changed at runtime")
	}
	for _, tokens := range []uint64{1, 10, 22, 151, 2048, 2049, 4096} {
		node := nativeAttentionTestGraph(t, tokens)
		graph := testcheck.Must(Compile(node))(t)
		// Four token matrices plus one score matrix, eight head batches, F32.
		want := (4*8*tokens + tokens*tokens) * 8 * 4
		if !graph.needBlas || graph.matmulStagingBytes != want || graph.attentionScoreBytes != 0 {
			t.Fatalf("native staging differs: got=%d want=%d", graph.matmulStagingBytes, want)
		}
	}
	for _, options := range []tensor.AttentionOptions{
		{Scale: 1, NativeMath: true, NaiveF32: true}, {Scale: 1, NativeMath: true, MemoryEfficientF32: true},
		{Scale: 1, NativeMath: true, Causal: true, Window: 1}, {Scale: 1, NativeMath: true, Softcap: 1},
		{Scale: float32(math.NaN()), NativeMath: true}, {Scale: float32(math.Inf(1)), NativeMath: true},
	} {
		node := nativeAttentionTestGraph(t, 10)
		b := tensor.NewBuilder()
		in := node.Inputs
		if b.AttentionWithOptions(in[0], in[1], in[2], options) != nil || b.Err() == nil {
			t.Fatal("conflicting native policy admitted", options)
		}
	}
	for _, invalid := range []string{"keys", "width", "groups", "elements", "capacity"} {
		t.Run(invalid, func(t *testing.T) {
			node := nativeAttentionTestGraph(t, 22)
			switch invalid {
			case "keys":
				node.Inputs[1].Shape.Dims[2] = tensor.NativeAttentionSoftmaxWidth + 1
			case "width":
				node.Inputs[0].Shape.Dims[0] = math.MaxInt32 + 1
			case "groups":
				node.Inputs[0].Shape.Dims[1] = math.MaxInt32
			case "elements":
				node.Inputs[0].Shape.Dims[2] = math.MaxInt32
			case "capacity":
				a := node.Attrs.(tensor.AttentionAttributes)
				a.KeyValueTokens = 10
				node.Attrs = a
			}
			if _, err := nativeAttentionGeometry(node); err == nil {
				t.Fatal("unsupported native geometry admitted")
			}
		})
	}
	b := tensor.NewBuilder()
	x := b.Input("x", dtype.F32, tensor.MustShape(8, 2, tensor.NativeAttentionSoftmaxWidth+1))
	if b.AttentionWithOptions(x, x, x, tensor.AttentionOptions{Scale: 1, NativeMath: true}) != nil || b.Err() == nil {
		t.Fatal("native softmax limit ignored")
	}
	b = tensor.NewBuilder()
	out := b.AttentionWithOptions(x, x, x, tensor.AttentionOptions{Scale: 1})
	if b.Err() != nil || out.Attrs.(tensor.AttentionAttributes).NativeMath {
		t.Fatal("default attention changed", b.Err())
	}
}
