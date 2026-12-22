package executor

import (
	"strings"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestNonCausalFlashRequiresOptIn(t *testing.T) {
	for _, tc := range []struct {
		compute      tensor.MulMatCompute
		cores, flash bool
	}{
		{tensor.MulMatComputeNativeTensorCore, false, false},
		{tensor.MulMatComputeNativeTensorCore, true, false},
		{tensor.MulMatComputeMMQ, false, false},
		{tensor.MulMatComputeNativeTensorCore, false, true},
	} {
		b := tensor.NewBuilder()
		b.SetMulMatCompute(tc.compute)
		shape := tensor.MustShape(64, 32, 1797) // FL2VA decoder tile, including registers and padding.
		q, k, v := b.Input("q", dtype.F32, shape), b.Input("k", dtype.F32, shape), b.Input("v", dtype.F32, shape)
		node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{
			Scale: 0.125, TensorCores: tc.cores, NonCausalFlash: tc.flash,
		})
		testcheck.NoError(t, b.Err())
		graph := testcheck.Must(Compile(node))(t)
		key, _ := precisionKey(node)
		if strings.Contains(key.Name, "non-causal-flash") != tc.flash {
			t.Fatalf("%+v recorded precision %q", tc, key.Name)
		}
		trace := probeAttention(t, graph, node, node.Attrs)
		if tc.flash {
			if graph.needBlas || graph.attentionScoreBytes != 0 || trace[kernelFunctionNames[kernelAttentionFlash64F32]] != 1 {
				t.Fatalf("launches %v, BLAS %t, scratch %d", trace, graph.needBlas, graph.attentionScoreBytes)
			}
		} else if !graph.needBlas || graph.attentionScoreBytes == 0 || trace[kernelFunctionNames[kernelAttentionOnlineSoftmaxF32]] == 0 {
			t.Fatalf("%+v lost the staged F32 path, launches %v", tc, trace)
		}
	}
}

// TestPromptAttentionKeepsTheF32PathByDefault holds a prompt's causal attention, admissible to the tensor-core kernel
// in every other way (a kernel width, grouped heads, more queries than the strided-batched path's floor), off that
// kernel unless its model admits it: the kernel's half-precision products moved dense models' held-out quality
// (gemma-4-12B-it-fp8's BBH 0.657 to 0.643, restored to 0.657 by the f32 path at the same commit, 2026-10-24), which
// no speed path may.
func TestPromptAttentionKeepsTheF32PathByDefault(t *testing.T) {
	t.Parallel()
	for _, admitted := range []bool{false, true} {
		builder := tensor.NewBuilder()
		shape := tensor.MustShape(128, 4, 96)
		query := builder.Input("query", dtype.F32, shape)
		key := builder.Input("key", dtype.F32, shape)
		value := builder.Input("value", dtype.F32, shape)
		attention := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.0883883, Causal: true, TensorCores: admitted})
		testcheck.NoError(t, builder.Err())
		attributes, ok := attention.Attrs.(tensor.AttentionAttributes)
		if !ok {
			t.Fatalf("the attention's attributes are %T", attention.Attrs)
		}
		if flashAttention(attention, attributes) != admitted {
			t.Fatalf("a causal prompt's attention reads on tensor cores: %t, want %t, as its model admits", !admitted, admitted)
		}
	}
}
