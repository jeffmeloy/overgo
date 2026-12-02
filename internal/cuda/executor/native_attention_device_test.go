//go:build cudatest

package executor

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestNativeAttentionLifetime(t *testing.T) {
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	before, err := worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	for _, tokens := range []uint64{22, 151, 1, 22} {
		out := nativeAttentionTestGraph(t, tokens)
		feeds := map[*tensor.Tensor]reference.Value{}
		for i, in := range out.Inputs {
			feeds[in] = patternedValue(in.Shape, i+3, .01, -.1)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := cuda.Execute(ctx, []*tensor.Tensor{out}, feeds); !errors.Is(err, context.Canceled) {
			t.Fatal("canceled execution", err)
		}
		first := testcheck.Must(cuda.Execute(t.Context(), []*tensor.Tensor{out}, feeds))(t)
		testcheck.NoError(t, cuda.ReleaseWeightStaging(t.Context()))
		if cuda.resources.blas.stagingBytes != 0 {
			t.Fatal("phase release retains native attention workspace")
		}
		again := testcheck.Must(cuda.Execute(t.Context(), []*tensor.Tensor{out}, feeds))(t)
		compare(t, again[out].Data, first[out].Data, accuracyExact)
	}
	testcheck.NoError(t, cuda.Close())
	after, err := worker.MemoryStats(t.Context())
	if err != nil || after.CurrentBytes != before.CurrentBytes {
		t.Fatalf("native attention resource release: before=%+v after=%+v error=%v", before, after, err)
	}
}
