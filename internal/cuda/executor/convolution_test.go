package executor

import (
	"maps"
	"testing"

	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestSpatialConvolutionAddsBiasDuringTranspose(t *testing.T) {
	var functions functionSet
	for id := range functions {
		functions[id] = boundKernel{id: kernelFunctionID(id), argumentCount: kernelFunctionArgumentCounts[id]}
	}
	b := tensor.NewBuilder()
	x := b.Input("image", dtype.F32, tensor.MustShape(128, 64, 64))
	w := b.Input("filter", dtype.F32, tensor.MustShape(3, 3, 128, 128))
	bias := b.Input("bias", dtype.F32, tensor.MustShape(128))
	for _, add := range []*tensor.Tensor{nil, bias} {
		conv := b.Conv2DWinogradF32(x, w, add)
		testcheck.NoError(t, b.Err())
		blas := &blasState{convolutionLibrary: &cudnn.Library{}, convolutionPlans: map[cudnn.Shape]cudnn.Convolution{spatialConvolutionShape(conv): {}}}
		trace := &device.LaunchTrace{Probe: true, Census: make(map[string]int)}
		testcheck.NoError(t, launchSpatialConvolution(&device.State{Trace: trace}, functions, blas, conv, 1, 2, 3, 4))
		want := map[string]int{"transpose_2d_f32": 2}
		if add != nil {
			want = map[string]int{"transpose_2d_f32": 1, "transpose_bias_f32": 1}
		}
		if !maps.Equal(trace.Census, want) {
			t.Errorf("bias %t: launches %v, want %v", add != nil, trace.Census, want)
		}
	}
}

func TestMemoryEfficientAttentionAvoidsScoreStaging(t *testing.T) {
	b := tensor.NewBuilder()
	x := b.Input("x", dtype.F32, tensor.MustShape(384, 1, 257))
	out := b.AttentionWithOptions(x, x, x, tensor.AttentionOptions{Scale: 1, MemoryEfficientF32: true})
	compiled := testcheck.Must(Compile(out))(t)
	if compiled.attentionScoreBytes != 0 {
		t.Fatalf("retained %d unused score bytes", compiled.attentionScoreBytes)
	}
}
