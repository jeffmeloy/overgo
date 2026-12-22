package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Only the four Q4_K matrices in each block move. Keep the small scales,
// LoRA factors, rotation table and both heads bound across Euler steps.
type fl2vaStream struct {
	blocks  *graphruntime.BlockStreamer
	joint   *tensor.Tensor
	layers  [fl2vaDiTLayers]*graphruntime.ResidentProgram
	outputs [fl2vaDiTLayers]*tensor.Tensor
	final   *graphruntime.ResidentProgram
}

func (d *fl2vaDiT) prepareStream(ctx context.Context, path string, file *gguf.File, text, keys []float32) error {
	g, s, p := d.graph, d.session, d.stream
	p.joint = g.embed(d.layout)
	front := g.weights
	residual := g.b.Input("residual", dtype.F32, p.joint.Shape)
	var packed, fixed [fl2vaDiTLayers]tensor.WeightBindings
	for i := range p.layers {
		first := len(g.weights)
		prefix := fmt.Sprintf("blocks.%d.", i)
		out, err := g.block(prefix, residual)
		if err != nil {
			return err
		}
		p.outputs[i] = out
		for _, w := range g.weights[first:] {
			if w.Type == dtype.Q4K {
				packed[i] = append(packed[i], w)
			} else {
				fixed[i] = append(fixed[i], w)
			}
		}
		if len(packed[i]) != 4 || !slices.EqualFunc(packed[0], packed[i], tensor.Compatible) {
			return fmt.Errorf("FL2VA: incompatible streamed block %d", i)
		}
	}
	last := len(g.weights)
	g.final(residual, d.layout)
	if err := g.validateWeights(file); err != nil {
		return err
	}
	var err error
	g.program, err = s.Compile(ctx, "FL2VA joint inputs", nil, p.joint)
	if err != nil {
		return err
	}
	if err := bindFL2VAWeights(ctx, s, path, file, g.program, front); err != nil {
		return err
	}
	for node, values := range map[*tensor.Tensor][]float32{g.text: text, g.refs: keys} {
		if node != nil {
			if err := s.BindF32(ctx, g.program, "FL2VA inputs", node, values); err != nil {
				return err
			}
		}
	}
	joint, err := g.program.Graph.RetainedPoolBytes(g.program.Inputs, nil)
	if err != nil {
		return err
	}
	for i, out := range p.outputs {
		dynamic := append([]*tensor.Tensor{residual}, packed[i]...)
		layer, err := s.Compile(ctx, "FL2VA layer", dynamic, out)
		if err != nil {
			return err
		}
		p.layers[i] = layer
		if err := bindFL2VAWeights(ctx, s, path, file, layer, fixed[i]); err != nil {
			return err
		}
		if err := s.BindF32(ctx, layer, "FL2VA inputs", g.rope, d.layout.rope); err != nil {
			return err
		}
	}
	if err := g.turbo.Bind(ctx, s, p.layers[:]...); err != nil {
		return err
	}
	var rows uint64
	for i, layer := range p.layers {
		need, err := layer.Graph.RetainedPoolBytes(layer.Inputs, append([]*tensor.Tensor{residual}, packed[i]...))
		if err != nil {
			return err
		}
		rows = max(rows, need)
	}
	p.final, err = s.Compile(ctx, "FL2VA heads", []*tensor.Tensor{residual}, g.videoOut, g.audioOut)
	if err != nil {
		return err
	}
	if err := bindFL2VAWeights(ctx, s, path, file, p.final, g.weights[last:]); err != nil {
		return err
	}
	// Retain alternates two output leases after the initial joint embedding.
	var raw []byte
	p.blocks, err = graphruntime.NewBlockStreamer(ctx, s, joint+2*rows, packed[0], len(packed), func(i, j int) ([]byte, error) {
		info, _ := file.Tensor(packed[i][j].Name)
		raw = slices.Grow(raw[:0], int(info.Size))[:info.Size]
		return raw, file.ReadTensorData(info, raw)
	})
	return err
}

func (d *fl2vaDiT) execute(ctx context.Context, inputs map[*tensor.Tensor]reference.Value) (_ map[*tensor.Tensor]reference.Value, err error) {
	g, s, p := d.graph, d.session, d.stream
	if p == nil {
		return s.Execute(ctx, g.program, inputs)
	}
	time := map[*tensor.Tensor]reference.Value{g.time: inputs[g.time]}
	delete(inputs, g.time)
	previous, err := s.Retain(ctx, g.program, inputs, nil)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, previous.Release(ctx)) }()
	row, ok := previous.Value(p.joint)
	if !ok {
		return nil, errors.New("FL2VA: missing joint embedding")
	}
	ptrs := []driver.DevicePtr{row.Pointer, 0, 0, 0, 0}
	err = p.blocks.ForEachBlock(ctx, func(i int, weights []driver.DevicePtr) error {
		copy(ptrs[1:], weights)
		next, runErr := s.Retain(ctx, p.layers[i], time, ptrs)
		releaseErr := previous.Release(ctx)
		previous = next
		if err := errors.Join(runErr, releaseErr); err != nil {
			return err
		}
		row, ok := next.Value(p.outputs[i])
		if !ok {
			return errors.New("FL2VA: missing block residual")
		}
		ptrs[0] = row.Pointer
		return nil
	})
	if err != nil {
		return nil, err
	}
	return s.ExecuteDevice(ctx, p.final, time, ptrs[:1])
}
