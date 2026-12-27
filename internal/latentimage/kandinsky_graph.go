package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/quant"
	"overgo/internal/representation"
	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// Original Q8_0 from kandinskylab/kandinsky-image-sr f8119222, baked_transformer.py.
// All scales share one 128 by 128 latent grid and the same 26 conditioning rows.
const (
	srTile   = 1024
	srSide   = srTile / zImageVAEStride
	srGrid   = srSide / 2
	srPatch  = 4 * zImageChannels
	srRows   = srGrid * srGrid
	srHidden = 2560
	srHead   = 128
	srSteps  = 26
)

type imageSRGraph struct {
	input, prediction *tensor.Tensor
	weights           tensor.WeightBindings
	program           *graphruntime.ResidentProgram
}

func compileImageSR(row int) (*imageSRGraph, error) {
	p := &imageSRGraph{}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.Q8_0}
	dense := flowDense(bind)
	small := bind
	small.MatrixType = dtype.F32
	project := flowDense(small)
	grid := representation.AxisGridPositions(0, srGrid, srGrid)
	table := func(name string, width uint64) *tensor.Tensor {
		t := small.Input(name, width, srSteps)
		return b.FlatSlice(t, uint64(row)*width, width, 1)
	}
	field := func(m *tensor.Tensor, i uint64) *tensor.Tensor { return b.FlatSlice(m, i*srHidden, srHidden) }
	modulate := func(x, m *tensor.Tensor, i uint64) *tensor.Tensor {
		return b.AdaptiveShiftScale(b.LayerNorm(x, 1e-5), field(m, i), field(m, i+1))
	}
	p.input = b.Input("image_sr_patches", dtype.F32, tensor.MustShape(srPatch, srRows))
	x := project("visual_embeddings.in_layer", p.input, srHidden)
	for i := range 50 {
		name := fmt.Sprintf("visual_transformer_blocks.%d.", i)
		m := table(name+"visual_modulation_table", 6*srHidden)
		h := modulate(x, m, 0)
		attn := name + "self_attention."
		heads := func(part string) *tensor.Tensor {
			y := dense(attn+"to_"+part, h, srHidden)
			y = b.Reshape(y, srHead, srHidden/srHead, srRows)
			if part == "value" {
				return y
			}
			// Diffusers 0.41.0 Kandinsky5Attention uses torch RMSNorm on float32 inputs.
			y = b.WeightedRMSNorm(y, bind.Input(attn+part+"_norm.weight", srHead), roundoff.F32Epsilon)
			return buildInterleavedRoPE(b, y, []uint64{32, 48, 48}, grid[:], 10000)
		}
		a := b.AttentionWithOptions(heads("query"), heads("key"), heads("value"), tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(srHead))})
		a = dense(attn+"out_layer", b.Reshape(a, srHidden, srRows), srHidden)
		x = b.Add(x, b.Multiply(a, field(m, 2)))
		x = b.Add(x, b.Reshape(table(name+"xattn_bias_table", srHidden), srHidden))
		ff := name + "feed_forward."
		h = b.MulMat(bind.Input(ff+"in_layer.weight", srHidden, 4*srHidden), modulate(x, m, 3))
		h = b.MulMat(bind.Input(ff+"out_layer.weight", 4*srHidden, srHidden), b.GELUErf(h))
		x = b.Add(x, b.Multiply(h, field(m, 5)))
	}
	time := table("time_embed_table", 512)
	m := project("out_layer.modulation.out_layer", b.SiLU(time), 2*srHidden)
	p.prediction = project("out_layer.out_layer", modulate(x, m, 0), srPatch)
	if err := b.Err(); err != nil {
		return nil, err
	}
	var err error
	p.program, err = graphruntime.CompileResidentProgram("Kandinsky ImageSR", nil, []*tensor.Tensor{p.prediction})
	return p, err
}

// Leave the 300 quantized projections packed. Widen only the smaller half
// precision inputs so the modulation and the residual streams stay in float.
func (p *imageSRGraph) bind(ctx context.Context, session *graphruntime.ResidentSession, path string) (err error) {
	f, err := gguf.Open(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	var buf weightBuffer
	for _, node := range p.weights {
		info, ok := f.Tensor(node.Name)
		if !ok || !slices.Equal(info.Extents(), node.Shape.Slice()) || (info.Type != node.Type && !(node.Type == dtype.F32 && info.Type == dtype.F16)) {
			return fmt.Errorf("image SR: incompatible tensor %s", node.Name)
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		data := buf.reserve(info.Size)
		if err := f.ReadTensorData(info, data); err != nil {
			return err
		}
		if info.Type == dtype.F16 {
			values, err := quant.Dequantize(info.Type, data, info.Size/2)
			if err != nil {
				return err
			}
			if err := session.BindF32(ctx, p.program, path, node, values); err != nil {
				return err
			}
		} else if err := session.Bind(ctx, p.program, path, node.Name, node, func() ([]byte, error) { return data, nil }); err != nil {
			return err
		}
	}
	return nil
}
