package latentimage

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// RotaryAttentionProjection names the first text block's attention output before its residual.
const RotaryAttentionProjection = "text_embedder.blocks.0.proj"

type projectionProbe struct {
	representation.ProjectionEdit
	reading representation.ProjectionReading
}

type projectionNodes struct {
	*projectionProbe
	input, weight, output, delta *tensor.Tensor
}

func (o *rotaryOptions) inspectProjection(site string, offset int, activation, weight []float32) error {
	if site != RotaryTextProjection && site != RotaryAttentionProjection || offset < 0 ||
		len(activation) != 0 && len(weight) != 0 || len(activation) == 0 && len(weight) == 0 && offset != 0 ||
		!checked.AllFinite32(activation) || !checked.AllFinite32(weight) {
		return errors.New("rotary text: expected one known projection and at most one finite edit")
	}
	o.probe = &projectionProbe{ProjectionEdit: representation.ProjectionEdit{Site: site, Offset: offset, Activation: slices.Clone(activation), Weight: slices.Clone(weight)}}
	return nil
}

func (n *projectionNodes) check() error {
	if n.input == nil || n.weight == nil || n.output == nil || n.weight.Name != n.Site+".weight" || n.weight.Type != dtype.BF16 ||
		n.input.Shape.RowCount() != n.output.Shape.RowCount() || n.input.Shape.ContiguousExtent() != n.weight.Shape.ContiguousExtent() || n.output.Shape.ContiguousExtent() != n.weight.Shape.RowCount() {
		return errors.New("rotary text: missing or inconsistent projection")
	}
	node, size := n.output, len(n.Activation)
	if len(n.Weight) > 0 {
		node, size = n.weight, len(n.Weight)
	}
	elements, err := node.Shape.Elements()
	end, ok := checked.AddInt(n.Offset, size)
	if err != nil || !ok || uint64(end) > elements {
		return errors.New("rotary text: edit outside projection")
	}
	return nil
}

func (p *rotaryTextProgram) projectionOutputs() []*tensor.Tensor {
	nodes := []*tensor.Tensor{p.output}
	if n := p.probe; n != nil {
		nodes = append(nodes, n.input, n.output)
	}
	return nodes
}

func (p *rotaryTextProgram) projectionFeeds(inputs map[*tensor.Tensor]reference.Value) {
	if n := p.probe; n != nil && n.delta != nil {
		size, _ := n.delta.Shape.Elements()
		data := make([]float32, size)
		copy(data[n.Offset:], n.Activation)
		inputs[n.delta] = reference.Value{Shape: n.delta.Shape, Data: data}
	}
}

// projectWeight edits a private checkpoint payload before the resident
// binding is made. The negative branch keeps the ordinary checkpoint key.
func (p *rotaryTextProgram) projectWeight(raw []byte) error {
	n := p.probe
	size, err := n.weight.Shape.Bytes(dtype.BF16)
	if err != nil || uint64(len(raw)) != size {
		return errors.New("rotary text: incomplete BF16 payload")
	}
	for i, delta := range n.Weight {
		at := raw[2*(n.Offset+i):]
		x := dtype.BF16ToFloat32(binary.LittleEndian.Uint16(at))
		bits := dtype.Float32ToBF16(x + delta)
		if !checked.Finite32(dtype.BF16ToFloat32(bits)) {
			return errors.New("rotary text: nonfinite edited weight")
		}
		binary.LittleEndian.PutUint16(at, bits)
	}
	return nil
}

// compileResident binds only the edited matrix under its own content identity.
func (p *rotaryTextProgram) compileResident(ctx context.Context, runtime *graphruntime.ResidentSession, label, root string) (*graphruntime.ResidentProgram, error) {
	path := filepath.Join(root, "transformer")
	weights := p.weightInputs
	n := p.probe
	edit := n != nil && len(n.Weight) > 0
	if edit {
		weights = slices.DeleteFunc(slices.Clone(weights), func(node *tensor.Tensor) bool { return node == n.weight })
	}
	program, err := compileResidentWeights(ctx, runtime, label, path, weights, nil, p.projectionOutputs()...)
	if err != nil || !edit {
		return program, err
	}
	if err = p.bindProjection(ctx, runtime, program, path); err != nil {
		return nil, errors.Join(err, runtime.Release(ctx, program))
	}
	return program, nil
}

func (p *rotaryTextProgram) bindProjection(ctx context.Context, runtime *graphruntime.ResidentSession, program *graphruntime.ResidentProgram, path string) (err error) {
	source, err := safetensors.OpenSource(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	node := p.probe.weight
	load, err := residentPayload(source, node)
	if err != nil {
		return err
	}
	raw, err := load()
	if err != nil {
		return err
	}
	if err = p.projectWeight(raw); err != nil {
		return err
	}
	id, err := artifact.IdentifyBytes(artifact.KindTensorSet, raw)
	if err != nil {
		return err
	}
	return runtime.Bind(ctx, program, id.String(), node.Name, node, func() ([]byte, error) { return raw, nil })
}

// projectionID binds the exact text graph, including its returned nodes.
// Record edges by node number so shared subgraphs are visited only once.
func (p *rotaryTextProgram) projectionID() (artifact.ID, error) {
	program, err := tensor.CompileProgram(p.projectionOutputs()...)
	if err != nil {
		return artifact.ID{}, err
	}
	type node struct {
		ID     uint64
		Name   string
		Type   dtype.Type
		Shape  tensor.Shape
		Op     tensor.Op
		Attrs  tensor.Attributes
		Inputs []uint64
	}
	var graph struct {
		Nodes   []node
		Outputs []uint64
	}
	for _, t := range program.Order() {
		item := node{ID: t.ID, Name: t.Name, Type: t.Type, Shape: t.Shape, Op: t.Op, Attrs: t.Attrs}
		for _, in := range t.Inputs {
			item.Inputs = append(item.Inputs, in.ID)
		}
		graph.Nodes = append(graph.Nodes, item)
	}
	for _, t := range program.Outputs() {
		graph.Outputs = append(graph.Outputs, t.ID)
	}
	return artifact.JSONID(artifact.KindProfile, graph)
}

func (p *rotaryTextProgram) readProjection(ctx context.Context, runtime *graphruntime.ResidentSession, program *graphruntime.ResidentProgram, out *executor.RetainedOutputs) error {
	n := p.probe
	slot, ok := program.Graph.InputSlot(n.weight)
	if !ok || program.Inputs.Pointers[slot] == 0 {
		return fmt.Errorf("rotary text: %s was not resident", n.Site)
	}
	size, err := n.weight.Shape.Bytes(dtype.BF16)
	if err != nil {
		return err
	}
	raw := make([]byte, size)
	if err = runtime.Do(ctx, func(state *device.State) error {
		return state.Driver.MemcpyDtoH(raw, program.Inputs.Pointers[slot])
	}); err != nil {
		return err
	}
	x, err := out.CopyToHost(ctx, n.input)
	if err != nil {
		return err
	}
	y, err := out.CopyToHost(ctx, n.output)
	if err != nil {
		return err
	}
	if !checked.AllFinite32(x.Data) || !checked.AllFinite32(y.Data) {
		return errors.New("rotary text: nonfinite projection")
	}
	id, err := p.projectionID()
	if err != nil {
		return err
	}
	n.reading = representation.ProjectionReading{Site: n.Site, Program: id, Rows: int(x.Shape.RowCount()), Inputs: int(x.Shape.ContiguousExtent()), Outputs: int(y.Shape.ContiguousExtent()), Input: x.Data, Output: y.Data, WeightBF16: raw}
	return nil
}
