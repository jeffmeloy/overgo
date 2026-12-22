package latentimage

import (
	"bytes"
	"math"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestZImageDenoiserGraph(t *testing.T) {
	for _, tc := range []struct{ w, h, caption, patches, pads int }{
		{1024, 1024, 64, 4096, 0},
		{336, 272, 35, 357, 2},
	} {
		p := testcheck.Must(compileZImageDenoiser(tc.w, tc.h, tc.caption, false, false))(t)
		plan := testcheck.Must(executor.CompileIndexed(p.velocity))(t)
		shape := tensor.MustShape(64, uint64(tc.patches))
		if p.latent.Shape != shape || p.velocity.Shape != shape || p.text.Shape != tensor.MustShape(2560, uint64(tc.caption)) {
			t.Fatalf("unexpected input or output shape %v %v %v", p.latent.Shape, p.velocity.Shape, p.text.Shape)
		}
		count := map[dtype.Type]int{}
		for _, node := range p.weights {
			if _, ok := plan.Graph.InputSlot(node); !ok {
				t.Fatalf("missing input %s", node.Name)
			}
			count[node.Type]++
		}
		if count[dtype.F32] != 249+tc.pads || count[dtype.I8ConvRot] != 202 {
			t.Fatalf("wrong Z-Image checkpoint weight counts %v", count)
		}
	}
	for _, tc := range [][3]int{{-16, 16, 32}, {16, 17, 1}, {16, 16, 0}, {16, 16, math.MaxInt}, {1 << 30, 1 << 30, 1}} {
		if _, err := compileZImageDenoiser(tc[0], tc[1], tc[2], false, false); err == nil {
			t.Fatalf("accepted geometry %v", tc)
		}
	}
}

func TestZImageDenoiserInputs(t *testing.T) {
	p := testcheck.Must(compileZImageDenoiser(32, 16, 1, false, false))(t)
	text := make([]float32, 2560)
	latent := make([]float32, 16*2*4)
	for i := range latent {
		latent[i] = float32(i)
	}
	for sigma, step := range map[float32]float64{1: 0, 0.75: 250, 0: 1000} {
		in := testcheck.Must(p.inputs(text, latent, sigma))(t)
		time := in[p.time].Data
		if time[0] != float32(math.Cos(step)) || time[128] != float32(math.Sin(step)) {
			t.Fatalf("sigma %g: first timestep pair %g %g", sigma, time[0], time[128])
		}
		for i, v := range in[p.latent].Data {
			// Two adjacent 2x2 patches with the 16 channels innermost.
			pixel := []int{0, 1, 4, 5, 2, 3, 6, 7}[i/16]
			if v != float32((i%16)*8+pixel) {
				t.Fatalf("packed value %d got %g", i, v)
			}
		}
	}
	if _, err := p.inputs(text, latent, float32(math.NaN())); err == nil {
		t.Fatal("accepted non-finite timestep")
	}
}

// TestZImageRotary checks gen_z_image_ids at stable-diffusion.cpp 532d2c15c4.
func TestZImageRotary(t *testing.T) {
	b := tensor.NewBuilder()
	rotate := zImageRotary(b, 32, 2, 3, 32)
	x := b.Input("head", dtype.F32, tensor.MustShape(128, 1, 64))
	y := rotate(x, 0)
	testcheck.NoError(t, b.Err())
	data := make([]float32, 128*64)
	for i := 0; i < len(data); i += 2 {
		data[i] = 1
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: data}}))(t)
	for row, coords := range map[int][3]float64{0: {1, 0, 0}, 31: {32, 0, 0}, 32: {33, 0, 0}, 37: {33, 1, 2}, 38: {0, 0, 0}} {
		start := row * 128
		for axis, pairs := range []int{16, 24, 24} {
			for pair := range pairs {
				angle := coords[axis] / math.Pow(256, float64(pair)/float64(pairs))
				got := out[y].Data[start+pair*2:]
				limit := roundoff.F32Epsilon * (2*math.Abs(angle) + 1)
				if math.Abs(float64(got[0])-math.Cos(angle)) > limit || math.Abs(float64(got[1])-math.Sin(angle)) > limit {
					t.Fatalf("row %d axis %d pair %d: got %v at %g", row, axis, pair, got[:2], angle)
				}
			}
			start += 2 * pairs
		}
	}
}

func TestZImageWeightReader(t *testing.T) {
	const base = "layers.0.feed_forward.w2"
	p := testcheck.Must(compileZImageDenoiser(16, 16, 1, false, false))(t)
	p.weights = tensor.WeightBindings{p.weights.Node(base + ".weight"), p.weights.Node("x_embedder.bias")}
	src := &safetensors.Source{Tensors: make(map[string]safetensors.Tensor)}
	add := func(name, kind string, shape []uint64, data []byte) {
		size := testcheck.Must(safetensors.TensorBytes(kind, shape))(t)
		src.Tensors[name] = testcheck.Must(safetensors.NewTensor(name, kind, shape, bytes.NewReader(data), 0, int64(size)))(t)
	}
	record := []byte(`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`)
	add(base+".comfy_quant", "U8", []uint64{uint64(len(record))}, record)
	add(base+".weight_scale", "F32", []uint64{3840, 1}, nil)
	add("x_embedder.bias", "F32", []uint64{3840}, nil)
	add(base+".weight", "I8", []uint64{3840, 5120}, nil)
	if _, err := p.readers(src, nil); err == nil {
		t.Fatal("accepted half of the checkpoint projection")
	}
	add(base+".weight", "I8", []uint64{3840, 10240}, nil)
	reads := testcheck.Must(p.readers(src, nil))(t)
	if _, err := reads[0](); err == nil {
		t.Fatal("accepted truncated weight data")
	}
	add("x_embedder.bias", "F32", []uint64{1, 3840}, nil)
	if _, err := p.readers(src, nil); err == nil {
		t.Fatal("accepted a matrix as a bias vector")
	}
}

func TestZImageOffloadPreservesWeightAndActivationLayouts(t *testing.T) {
	full := testcheck.Must(compileZImageDenoiser(1344, 768, 16, false, false))(t)
	p := testcheck.Must(compileZImageDenoiser(1344, 768, 16, false, true))(t)
	if len(p.weights) != len(full.weights) || p.layer.Shape != p.joint.Shape || p.velocity.Shape != full.velocity.Shape {
		t.Fatal("staged graph changed the weight inventory or residual geometry")
	}
	last := p.first + zImageLayers*p.stride
	refine := testcheck.Must(executor.CompileIndexed(p.joint, p.embedding))(t)
	layer := testcheck.Must(executor.CompileIndexed(p.layer))(t)
	project := testcheck.Must(executor.CompileIndexed(p.velocity))(t)
	for i, weight := range p.weights {
		before := full.weights[i]
		if weight.Name != before.Name || weight.Shape != before.Shape || weight.Type != before.Type {
			t.Fatalf("weight %d differs from resident", i)
		}
		program := project
		if i < p.first {
			program = refine
		} else if i < last {
			program = layer
			slot := p.weights[p.first+(i-p.first)%p.stride]
			if weight.Shape != slot.Shape || weight.Type != slot.Type {
				t.Fatalf("%s cannot use slot of %s", weight.Name, slot.Name)
			}
			weight = slot
		}
		if _, ok := program.Graph.InputSlot(weight); !ok {
			t.Fatalf("missing %s", weight.Name)
		}
	}
	dynamic := append([]*tensor.Tensor{p.rows, p.condition}, p.weights[p.first:p.first+p.stride]...)
	pool := testcheck.Must(layer.Graph.RetainedPoolBytes(layer.Inputs, dynamic))(t)
	rows := testcheck.Must(p.layer.Shape.Bytes(p.layer.Type))(t)
	if pool < rows || pool >= 2*rows {
		t.Fatalf("layer reserved %d bytes for one %d-byte residual and rotary positions", pool, rows)
	}
}
