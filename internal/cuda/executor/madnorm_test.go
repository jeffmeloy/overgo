//go:build cudatest

package executor

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestMADNormGraphDeviceMatchesReference(t *testing.T) {
	const rows, width = 7, 8
	shape := tensor.MustShape(width, rows)
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, shape)
	output := builder.MADNorm(input, 1e-8)
	testcheck.NoError(t, builder.Err())
	rng := rand.New(rand.NewSource(7))
	values := make([]float32, rows*width)
	for index := range values {
		values[index] = rng.Float32()*2 - 1
	}
	value := testcheck.Must(reference.NewValue(shape, values))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: value}
	want := testcheck.Must(reference.Execute([]*tensor.Tensor{output}, feeds))(t)
	cuda := newFixtureExecutor(t)
	got := testcheck.Must(cuda.Execute(context.WithoutCancel(t.Context()), []*tensor.Tensor{output}, feeds))(t)
	worst := 0.0
	for index := range value.Data {
		worst = max(worst, math.Abs(float64(got[output].Data[index]-want[output].Data[index])))
	}
	if worst > 1e-5 {
		t.Fatalf("MADNorm graph CUDA/reference worst=%.3e", worst)
	}
	t.Logf("MADNorm graph CUDA/reference worst=%.3e", worst)
}
