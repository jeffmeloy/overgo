package executor

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestMemoryEfficientAttentionAvoidsScoreStaging(t *testing.T) {
	b := tensor.NewBuilder()
	x := b.Input("x", dtype.F32, tensor.MustShape(384, 1, 257))
	out := b.AttentionWithOptions(x, x, x, tensor.AttentionOptions{Scale: 1, MemoryEfficientF32: true})
	compiled := testcheck.Must(Compile(out))(t)
	if compiled.attentionScoreBytes != 0 {
		t.Fatalf("retained %d unused score bytes", compiled.attentionScoreBytes)
	}
}
