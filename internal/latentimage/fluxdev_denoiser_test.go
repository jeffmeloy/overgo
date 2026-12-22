package latentimage

import (
	"fmt"
	"image"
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

// fluxDevHeader reproduces the BookStudio matrices and vectors in file axis order.
func fluxDevHeader(vectorType string) *safetensors.Source {
	weights := make(map[string]safetensors.Tensor)
	linear := func(name string, out, in uint64) {
		weights[name+".weight"] = safetensors.Tensor{DType: "F8_E4M3", Shape: []uint64{out, in}}
		weights[name+".bias"] = safetensors.Tensor{DType: vectorType, Shape: []uint64{out}}
	}
	norm := func(name string) {
		for _, kind := range []string{"query", "key"} {
			weights[name+".norm."+kind+"_norm.scale"] = safetensors.Tensor{DType: vectorType, Shape: []uint64{128}}
		}
	}
	linear("txt_in", 3072, 4096)
	linear("img_in", 3072, 64)
	for name, in := range map[string]uint64{"guidance_in": 256, "time_in": 256, "vector_in": 768} {
		linear(name+".in_layer", 3072, in)
		linear(name+".out_layer", 3072, 3072)
	}
	for i := range 19 {
		for _, stream := range []string{"txt", "img"} {
			name := fmt.Sprintf("double_blocks.%d.%s", i, stream)
			linear(name+"_mod.lin", 18432, 3072)
			linear(name+"_attn.qkv", 9216, 3072)
			norm(name + "_attn")
			linear(name+"_attn.proj", 3072, 3072)
			linear(name+"_mlp.0", 12288, 3072)
			linear(name+"_mlp.2", 3072, 12288)
		}
	}
	for i := range 38 {
		name := fmt.Sprintf("single_blocks.%d", i)
		linear(name+".modulation.lin", 9216, 3072)
		linear(name+".linear1", 21504, 3072)
		norm(name)
		linear(name+".linear2", 3072, 15360)
	}
	linear("final_layer.adaLN_modulation.1", 6144, 3072)
	linear("final_layer.linear", 64, 3072)
	return &safetensors.Source{Tensors: weights}
}

func TestFluxDevDenoiserGraph(t *testing.T) {
	for kind, ref := range map[string]image.Point{"F16": {}, "BF16": {32, 48}} {
		p := testcheck.Must(compileFluxDevDenoiser(1024, 768, 256, ref, ref.X != 0))(t)
		plan := testcheck.Must(executor.CompileIndexed(p.velocity))(t)
		if p.velocity.Shape != tensor.MustShape(64, 3072) || p.latent.Shape != p.velocity.Shape ||
			p.text.Shape != tensor.MustShape(4096, 256) || p.pooled.Shape != tensor.MustShape(768, 1) ||
			p.time.Shape != tensor.MustShape(256, 1) || p.guidance.Shape != p.time.Shape ||
			(p.ref == nil) != (ref == image.Point{}) || p.ref != nil && p.ref.Shape != tensor.MustShape(64, 1536) {
			t.Fatalf("wrong FLUX.1 input/output geometry for %v", ref)
		}
		header := fluxDevHeader(kind)
		testcheck.NoError(t, p.checkWeights(header))
		if len(p.weights) != len(header.Tensors) {
			t.Fatalf("compiled %d of %d weights", len(p.weights), len(header.Tensors))
		}
		inputs := []*tensor.Tensor{p.text, p.pooled, p.time, p.guidance, p.latent}
		if p.ref != nil {
			inputs = append(inputs, p.ref)
		}
		for _, node := range append(inputs, p.weights...) {
			if _, ok := plan.Graph.InputSlot(node); !ok {
				t.Fatalf("unbound %s", node.Name)
			}
		}
		header.Tensors["single_blocks.37.linear1.weight"] = safetensors.Tensor{DType: "F8_E4M3", Shape: []uint64{3072, 21504}}
		if p.checkWeights(header) == nil {
			t.Fatal("accepted transposed fused projection")
		}
	}
	for _, ref := range []image.Point{{0, 4}, {-1, 1}, {math.MaxInt, 2}, {512, 512}} {
		if _, err := compileFluxDevDenoiser(16, 16, 1, ref, false); err == nil {
			t.Fatalf("accepted invalid reference grid %v", ref)
		}
	}
	for value, angle := range map[float32]float64{0.75: 750, 3.5: 3500} {
		v := testcheck.Must(fluxDevEmbedding(value))(t)
		if len(v) != 256 || v[0] != float32(math.Cos(angle)) || v[128] != float32(math.Sin(angle)) {
			t.Fatalf("wrong time or guidance embedding for %g", value)
		}
	}
}

// TestFluxDevRotary checks gen_flux_ids and rope at stable-diffusion.cpp 532d2c15c4.
func TestFluxDevRotary(t *testing.T) {
	b := tensor.NewBuilder()
	x := b.Input("head", dtype.F32, tensor.MustShape(128, 1, 10))
	y := fluxDevRotary(b, 2, 2, 3, image.Pt(1, 2))(x)
	testcheck.NoError(t, b.Err())
	data := make([]float32, 128*10)
	for i := 0; i < len(data); i += 2 {
		data[i] = 1
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: data}}))(t)
	for row, ids := range map[int][3]float64{1: {}, 2: {}, 7: {0, 1, 2}, 8: {1, 0, 0}, 9: {1, 1, 0}} {
		start := row * 128
		for axis, pairs := range []int{8, 28, 28} {
			for pair := range pairs {
				angle := ids[axis] / math.Pow(10000, float64(pair)/float64(pairs))
				got := out[y].Data[start+pair*2:]
				limit := roundoff.F32Epsilon * (2*math.Abs(angle) + 1)
				if math.Abs(float64(got[0])-math.Cos(angle)) > limit || math.Abs(float64(got[1])-math.Sin(angle)) > limit {
					t.Fatalf("row %d axis %d pair %d: %v for angle %g", row, axis, pair, got[:2], angle)
				}
			}
			start += 2 * pairs
		}
	}
}
