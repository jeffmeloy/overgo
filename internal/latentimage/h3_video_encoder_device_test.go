package latentimage

import (
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/planner"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestH3VideoDeviceWindows(t *testing.T) {
	// An asymmetric picture and distinct integer taps make axis swaps
	// visible without a tolerance for the order of the two reductions.
	const c, n, h, w = 3, 5, 4, 6
	input := h3Volume{make([]float32, c*n*h*w), c, n, h, w}
	for i := range input.data {
		input.data[i] = float32(i%37 - 18)
	}
	kernel := make([]float32, 2*c*27)
	for i := range kernel {
		kernel[i] = float32(i%13 - 6)
	}
	for _, stride := range [][2]int{{1, 1}, {2, 1}, {2, 2}} {
		e := h3VideoEncoder{ctx: t.Context(), weights: map[string][]float32{"c.weight": kernel, "c.bias": {7, -3}}}
		want := e.conv("c", input, 2, 3, stride[0], stride[1])
		testcheck.NoError(t, e.err)
		b := h3VideoBuilder{Builder: tensor.NewBuilder(), w: w, h: h}
		var weights tensor.WeightBindings
		b.bind = tensor.WeightInputs{Builder: b.Builder, Bindings: &weights}
		pixels := b.Input("pixels", dtype.F32, tensor.MustShape(n*h*w, c))
		rows := b.Transpose2D(pixels)
		x := make(h3Frames, n)
		for i := range x {
			x[i] = b.FlatSlice(rows, uint64(i*c*h*w), c, h*w)
		}
		y := b.conv("c", x, 2, 3, stride[0], stride[1])
		testcheck.NoError(t, b.Err())
		feeds := map[*tensor.Tensor]reference.Value{pixels: {Shape: pixels.Shape, Data: input.data}}
		for _, node := range weights {
			feeds[node] = reference.Value{Shape: node.Shape, Data: testcheck.Must(e.deviceWeight(node))(t)}
		}
		got := testcheck.Must(reference.Execute(y, feeds))(t)
		if len(y) != want.t || b.w != want.w || b.h != want.h {
			t.Fatalf("stride %v produced %dx%dx%d", stride, len(y), b.h, b.w)
		}
		for f, frame := range y {
			for i, v := range got[frame].Data {
				if ref := want.data[((i%2)*want.t+f)*want.h*want.w+i/2]; v != ref {
					t.Fatalf("stride %v frame %d element %d got %g want %g", stride, f, i, v, ref)
				}
			}
		}
	}
}

func TestH3VideoDevicePlan(t *testing.T) {
	var first tensor.WeightBindings
	var pending uint64
	for _, tc := range [][2]int{{17, 5}, {5, 2}} {
		p := testcheck.Must(h3VideoEncoderGraph(tc[0], 256, 256))(t)
		if want := tensor.MustShape(uint64(tc[1]*16*16), 24); p.output.Shape != want {
			t.Fatalf("output %v, want %v", p.output.Shape, want)
		}
		program := testcheck.Must(graphruntime.CompileResidentProgram("H3 video encoder", nil, []*tensor.Tensor{p.output}))(t)
		if first == nil {
			first = p.weights
		}
		for _, node := range p.weights {
			if w := first.Node(node.Name); w == nil || w.Shape != node.Shape || w.Type != node.Type {
				t.Fatalf("unshared encoder binding %q", node.Name)
			}
		}
		plan := testcheck.Must(planner.BuildReleasing([]*tensor.Tensor{p.output}, 256, nil, nil, nil))(t)
		need := testcheck.Must(h3VideoPendingBytes(p, program, tc[0] == 17))(t)
		pending += need
		t.Logf("%d frames, unfused arena %d bytes, pending %d bytes", tc[0], plan.ArenaSize, need)
		// Limit activation storage to a pair of full-resolution 128-channel
		// volumes. Materializing the whole three-frame expansion exceeds it.
		if plan.ArenaSize > 2*17*256*256*128*4 {
			t.Fatal("causal windows retained too many frames")
		}
	}
	// The first whole GiB above the encoder weights covers both sets of
	// row indices, uploads and outputs only when the weights are shared.
	if pending == 0 || pending > 1<<30 {
		t.Fatalf("pending device storage %d bytes", pending)
	}
}
