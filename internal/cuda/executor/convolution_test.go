package executor

import (
	"bytes"
	"maps"
	"testing"

	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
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
		compiled := testcheck.Must(Compile(conv))(t)
		frame := compiled.nodes[compiled.orderIndexes[conv]]
		pointers := launchPointerFrame{values: []driver.DevicePtr{4, 1, 2, 3}, slots: []int{0, 1, 2, 3}}
		testcheck.NoError(t, frame.launcher(&device.State{Trace: trace}, functions, blas, nil, conv, conv.Attrs, pointers))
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

// The final upsample of a 1024-square spatial decoder has a GiB in each
// layout. A last-use image can hold the planar result after the input
// transpose. A residual branch still reading the image must keep it.
func TestSpatialConvolutionReusesOnlyDeadImages(t *testing.T) {
	const channels, width, height = 256, 1024, 1024
	const image = channels * width * height * 4
	b := tensor.NewBuilder()
	x := b.Input("x", dtype.F32, tensor.MustShape(channels, width*height))
	src := b.SiLUNative(x)
	view := b.Reshape(src, channels, width, height)
	w := b.Input("kernel", dtype.F32, tensor.MustShape(3, 3, channels, channels))
	conv := b.Conv2DWinogradF32(view, w, nil)
	sum := b.Add(conv, view)
	shape := spatialConvolutionShape(conv)
	const workspace = 4096
	blas := &blasState{staging: 1 << 36, convolutionLibrary: &cudnn.Library{}, convolutionPlans: map[cudnn.Shape]cudnn.Convolution{shape: {Workspace: workspace}}}
	var functions functionSet
	for id := range functions {
		functions[id] = boundKernel{id: kernelFunctionID(id), argumentCount: kernelFunctionArgumentCounts[id]}
	}
	for _, out := range []*tensor.Tensor{conv, sum} {
		g := testcheck.Must(Compile(out))(t)
		peak, result := uint64(2*image), uint64(0)
		if out == sum {
			peak, result = 3*image, 2*image
		}
		trace := &device.LaunchTrace{Probe: true, Census: map[string]int{}}
		state := &device.State{Trace: trace}
		staging := testcheck.Must(blas.convolutionStaging(state, g.convolutions))(t)
		if staging != workspace || g.memory.ArenaSize != peak || g.retainedMemory.ArenaSize != peak {
			t.Fatalf("%s: arena %d, retained %d, staging %d, want %d, %d, %d", out.Op, g.memory.ArenaSize, g.retainedMemory.ArenaSize, staging, peak, peak, workspace)
		}
		// Probe relative to arena base zero. Census leaves only the library call in Data.
		const filter = 1 << 35
		pointers := launchPointerFrame{values: []driver.DevicePtr{driver.DevicePtr(g.memory.Allocations[conv].Offset), driver.DevicePtr(g.memory.Allocations[view].Offset), filter}, slots: []int{0, 1, 2}}
		frame := g.nodes[g.orderIndexes[conv]]
		testcheck.NoError(t, frame.launcher(state, functions, blas, nil, conv, conv.Attrs, pointers))
		var want device.LaunchTrace
		want.Words(traceTagSpatialConvolution, image, filter, result, uint64(blas.staging), channels, channels, height, width)
		if !bytes.Equal(trace.Data, want.Data) || pointers.input(0) != 0 || pointers.output() != image {
			t.Fatalf("%s: unsafe spatial reuse, pointers %v, cuDNN trace %x", out.Op, pointers.values, trace.Data)
		}
	}
}

func TestSpatialSiLUOnlyForPrivatePlanes(t *testing.T) {
	b := tensor.NewBuilder()
	img := b.Input("image", dtype.F32, tensor.MustShape(32, 33, 19))
	w := b.Input("kernel", dtype.F32, tensor.MustShape(3, 3, 32, 32))
	scale := b.Input("scale", dtype.F32, tensor.MustShape(32))
	bias := b.Input("bias", dtype.F32, scale.Shape)
	before := b.Conv2DWinogradF32(img, w, bias)
	x := b.Reshape(before, 32, 33*19)
	norm := b.GroupNormNative(x, scale, bias, 8, 1e-6)
	act := b.SiLUNative(norm)
	view := b.Reshape(act, 32, 33, 19)
	conv := b.Conv2DWinogradF32(view, w, nil)
	testcheck.NoError(t, b.Err())
	for _, outputs := range [][]*tensor.Tensor{{conv}, {conv, norm}, {conv, act}, {conv, view}, {conv, b.Add(view, conv)}} {
		g := testcheck.Must(Compile(outputs...))(t)
		f := g.nodes[g.orderIndexes[act]].fusion
		want := len(outputs) == 1
		if (f != nil) != want || g.nodes[g.orderIndexes[norm]].skipped != want {
			t.Fatalf("outputs %v: expected planar fusion %t", outputs, want)
		}
	}
	var functions functionSet
	for id := range functions {
		functions[id] = boundKernel{id: kernelFunctionID(id), argumentCount: kernelFunctionArgumentCounts[id]}
	}
	blas := &blasState{convolutionLibrary: &cudnn.Library{}, convolutionPlans: map[cudnn.Shape]cudnn.Convolution{spatialConvolutionShape(before): {}}}
	for _, outputs := range [][]*tensor.Tensor{{conv}, {conv, before}, {conv, x}, {conv, b.Add(view, before)}, {conv, norm}} {
		g := testcheck.Must(Compile(outputs...))(t)
		trace := &device.LaunchTrace{Probe: true, Census: map[string]int{}}
		pointers := launchPointerFrame{values: []driver.DevicePtr{4, 1, 2, 3}, slots: []int{0, 1, 2, 3}}
		frame := g.nodes[g.orderIndexes[before]]
		testcheck.NoError(t, frame.launcher(&device.State{Trace: trace}, functions, blas, nil, before, before.Attrs, pointers))
		if (trace.Census["transpose_bias_f32"] == 0) != (len(outputs) == 1) {
			t.Fatalf("only private convolution results may skip the transpose: %v, %v", outputs, trace.Census)
		}
	}
}
