package latentimage

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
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
	reading   representation.ProjectionReading
	positions []int
	donor     []float32
}

type projectionNodes struct {
	*projectionProbe
	input, weight, output, delta                        *tensor.Tensor
	donorContext, donorInput, donorOutput, nativeOutput *tensor.Tensor
	gather                                              []uint32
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

// transferProjection selects complete rows from the same site on another positive prompt matrix.
func (o *rotaryOptions) transferProjection(edit representation.ProjectionEdit, positions []int, native, negative, donor ProjectionRows) ([]ProjectionRows, error) {
	if edit.Offset != 0 || len(edit.Activation) != 0 || len(edit.Weight) != 0 ||
		!slices.Equal(native.IDs, donor.IDs) || len(native.Hidden) != len(donor.Hidden) || len(donor.Hidden) == 0 || !checked.AllFinite32(donor.Hidden) {
		return nil, errors.New("rotary text: transfer requires aligned conditioning without another edit")
	}
	if len(positions) == 0 {
		return nil, errors.New("rotary text: missing transfer rows")
	}
	for i, row := range positions {
		if row < 0 || row >= len(native.IDs) || i > 0 && row <= positions[i-1] {
			return nil, errors.New("rotary text: transfer rows must be distinct, ascending and inside the prompt")
		}
	}
	if err := o.inspectProjection(edit.Site, 0, nil, nil); err != nil {
		return nil, err
	}
	o.probe.positions = slices.Clone(positions)
	o.probe.donor = slices.Clone(donor.Hidden)
	return []ProjectionRows{native, negative}, nil
}

// transferSource builds only the dependencies of the donor projection into the
// executable graph. The native traversal reuses its bound weights and rotary rows.
func (n *projectionNodes) transferSource(g *rotaryGraph, spec TransformerSpec, shape tensor.Shape, image, text int) error {
	if text > math.MaxUint32/tensor.PairedExtent || n.positions[len(n.positions)-1] >= text || checked.Length(n.donor, text, spec.TextHidden) != nil {
		return errors.New("rotary text: transfer differs from conditioning geometry")
	}
	n.gather = make([]uint32, text)
	for i := range text {
		n.gather[i] = uint32(i)
	}
	for _, row := range n.positions {
		n.gather[row] += uint32(text)
	}
	n.donorContext = g.b.Input("donor_context", dtype.F32, shape)
	g.textRows(spec, n.donorContext, uint64(image), uint64(text))
	if err := g.b.Err(); err != nil {
		return err
	}
	if err := n.check(); err != nil {
		return err
	}
	n.donorInput, n.donorOutput = n.input, n.output
	n.input, n.output = nil, nil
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
		return errors.Join(err, errors.New("rotary text: edit outside projection"))
	}
	return nil
}

func (p *rotaryTextProgram) projectionOutputs() []*tensor.Tensor {
	nodes := []*tensor.Tensor{p.output}
	if n := p.probe; n != nil {
		nodes = append(nodes, n.input, n.output)
		if n.donorOutput != nil {
			nodes = append(nodes, n.nativeOutput, n.donorInput, n.donorOutput)
		}
	}
	return nodes
}

func (p *rotaryTextProgram) projectionFeeds(inputs map[*tensor.Tensor]reference.Value) {
	if n := p.probe; n != nil && n.donorContext != nil {
		inputs[n.donorContext] = reference.Value{Shape: n.donorContext.Shape, Data: n.donor}
	} else if n != nil && n.delta != nil {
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
		return errors.Join(err, errors.New("rotary text: incomplete BF16 payload"))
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
	if n.donorOutput != nil {
		return n.readTransfer(ctx, out)
	}
	return nil
}

// readTransfer verifies every executed row against the two pre-edit projections.
func (n *projectionNodes) readTransfer(ctx context.Context, out *executor.RetainedOutputs) error {
	r := &n.reading
	for _, source := range []struct {
		node *tensor.Tensor
		dst  *[]float32
	}{
		{n.nativeOutput, &r.NativeOutput}, {n.donorInput, &r.DonorInput}, {n.donorOutput, &r.DonorOutput},
	} {
		v, err := out.CopyToHost(ctx, source.node)
		if err != nil || !checked.AllFinite32(v.Data) {
			return errors.Join(err, errors.New("rotary text: invalid transfer source"))
		}
		*source.dst = v.Data
	}
	for row := range r.Rows {
		want := r.NativeOutput
		if _, selected := slices.BinarySearch(n.positions, row); selected {
			want = r.DonorOutput
		}
		at, end := row*r.Outputs, (row+1)*r.Outputs
		if !slices.Equal(r.Output[at:end], want[at:end]) {
			return fmt.Errorf("rotary text: executed transfer differs at row %d", row)
		}
	}
	return nil
}
