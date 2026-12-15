package executor

import (
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestAProfileNamesAnAttentionByItsShape holds the shape a profiled run files an attention's launches under
// (profiledAttention): a cross-attention's query and key tokens, heads, head width and sequences as its queries and
// keys hold them, its keys as many as its attributes read where they name fewer than the keys hold, its masks as its
// attributes set them, and no shape for an operation that is no attention. A profile filing its launches on a nil
// profile, as every unprofiled run does, does nothing.
func TestAProfileNamesAnAttentionByItsShape(t *testing.T) {
	t.Parallel()
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(128, 4, 96, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(128, 2, 40, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(128, 2, 40, 2))
	attention := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.0883883})
	sum := builder.Add(query, query)
	testcheck.NoError(t, builder.Err())
	attributes := attention.Attrs.(tensor.AttentionAttributes)
	want := processmeasure.AttentionShape{QueryTokens: 96, KeyTokens: 40, QueryHeads: 4, KeyValueHeads: 2, Width: 128, Sequences: 2}
	if got := profiledAttention(attention, attributes); got == nil || *got != want {
		t.Errorf("the attention is filed as %+v; want %+v", got, want)
	}
	attributes.KeyValueTokens, attributes.HasKeyBias, attributes.Causal = 24, true, true
	want.KeyTokens, want.KeyBias, want.Causal = 24, true, true
	if got := profiledAttention(attention, attributes); got == nil || *got != want {
		t.Errorf("the attention reading 24 keys under a bias and causally is filed as %+v; want %+v", got, want)
	}
	if got := profiledAttention(sum, sum.Attrs); got != nil {
		t.Errorf("an addition is filed as the attention %+v; want none", got)
	}
	var unprofiled *device.LaunchProfile
	unprofiled.Operation(attention.Op.String(), profiledAttention(attention, attributes))
	unprofiled.Phase(processmeasure.LaunchPhasePreparation)
	if err := unprofiled.Resolve(&device.State{}); err != nil {
		t.Errorf("an unprofiled run's resolve failed: %v", err)
	}
}
