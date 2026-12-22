//go:build cudatest

package executor

import (
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestSpatialGroupNormalization(t *testing.T) {
	cuda := newFixtureExecutor(t)
	b := tensor.NewBuilder()
	const channels, width, height = 32, 33, 19
	x := b.Input("image", dtype.F32, tensor.MustShape(channels, width*height))
	scale := b.Input("scale", dtype.F32, tensor.MustShape(channels))
	bias := b.Input("bias", dtype.F32, scale.Shape)
	norm := b.GroupNormNative(x, scale, bias, 8, 1e-6)
	feeds := map[*tensor.Tensor]reference.Value{
		x:     patternedValue(x.Shape, 1, 0.1, 0.3),
		scale: patternedValue(scale.Shape, 2, 0.07, 1),
		bias:  patternedValue(bias.Shape, 3, 0.02, -0.1),
	}
	// Without convolution scratch the standalone operation evaluates
	// the original group at a time, including its affine transform.
	want := testcheck.Must(cuda.Execute(t.Context(), []*tensor.Tensor{norm}, feeds))(t)
	w := b.Input("kernel", dtype.F32, tensor.MustShape(3, 3, channels, channels))
	conv := b.Conv2DWinogradF32(b.Reshape(norm, channels, width, height), w, nil)
	feeds[w] = patternedValue(w.Shape, 4, 0.1, 0)
	ctx, stages := processmeasure.WithStages(t.Context())
	var applied bool
	stages.Launches = func(l processmeasure.Launch) {
		applied = applied || l.Kernel == "group_norm_apply_f32"
	}
	got := testcheck.Must(cuda.Execute(ctx, []*tensor.Tensor{norm, conv}, feeds))(t)
	compareBits(t, got[norm].Data, want[norm].Data)
	if !applied {
		t.Fatal("spatial normalization still applies the transform one group at a time")
	}
}

func TestSpatialConvolutionBiasBits(t *testing.T) {
	cuda := newFixtureExecutor(t)
	// Exercise the tiled transpose and its scalar fallback for the RGB head.
	for _, channels := range []uint64{32, 3} {
		b := tensor.NewBuilder()
		x := b.Input("image", dtype.F32, tensor.MustShape(16, 24, 16))
		w := b.Input("filter", dtype.F32, tensor.MustShape(3, 3, 16, channels))
		bias := b.Input("bias", dtype.F32, tensor.MustShape(channels))
		separate := b.Add(b.Conv2DWinogradF32(x, w, nil), bias)
		fused := b.Conv2DWinogradF32(x, w, bias)
		testcheck.NoError(t, b.Err())
		feeds := map[*tensor.Tensor]reference.Value{
			x:    patternedValue(x.Shape, 1, 0.1, 0.3),
			w:    patternedValue(w.Shape, 2, 0.07, 0),
			bias: patternedValue(bias.Shape, 3, 0.02, -0.1),
		}
		got := testcheck.Must(cuda.Execute(t.Context(), []*tensor.Tensor{separate, fused}, feeds))(t)
		compareBits(t, got[fused].Data, got[separate].Data)
	}
}

func TestSpatialConvolutionResidency(t *testing.T) {
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	for _, width := range []uint64{7, 13, 7} {
		b := tensor.NewBuilder()
		x := b.Input("x", dtype.F32, tensor.MustShape(8, width, 5))
		w := b.Input("w", dtype.F32, tensor.MustShape(3, 3, 8, 8))
		out := b.Conv2DWinogradF32(x, w, nil)
		compiled, err := Compile(out)
		testcheck.NoError(t, err)
		if compiled.matmulStagingBytes != 0 {
			t.Fatal("Winograd retained unused im2col staging")
		}
		testcheck.NoError(t, cuda.CheckRetainedMemory(t.Context(), compiled, nil, nil, RetainedBuffers{}))
		feeds := map[*tensor.Tensor]reference.Value{x: patternedValue(x.Shape, 1, 0.1, 0), w: patternedValue(w.Shape, 2, 0.1, 0)}
		_, err = cuda.Execute(t.Context(), []*tensor.Tensor{out}, feeds)
		testcheck.NoError(t, err)
		testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
			plans := cuda.resources.blas.convolutionPlans
			if len(plans) != 1 {
				t.Errorf("retained %d convolution plans, want current shape only", len(plans))
			}
			for shape := range plans {
				if shape.Width != int(width) {
					t.Error("obsolete convolution plan retained")
				}
			}
			return nil
		}))
	}
	testcheck.NoError(t, cuda.Close())
	stats := testcheck.Must(worker.MemoryStats())(t)
	if stats.CurrentBytes != 0 {
		t.Fatalf("executor close retained %d device bytes", stats.CurrentBytes)
	}
}
