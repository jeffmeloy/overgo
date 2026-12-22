package executor

import (
	"cmp"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/planner"
)

func spatialConvolutionShape(node *tensor.Tensor) cudnn.Shape {
	input, weight := node.Inputs[0].Shape, node.Inputs[1].Shape
	attributes := node.Attrs.(tensor.Conv2DAttributes)
	return cudnn.Shape{In: int(input.Dims[0]), Out: int(node.Shape.Dims[0]), Frames: tensor.SingletonExtent, Height: int(input.Dims[tensor.PairedExtent]), Width: int(input.Dims[tensor.SingletonExtent]), Kernel: [tensor.TripleExtent]int{tensor.SingletonExtent, int(weight.Dims[tensor.SingletonExtent]), int(weight.Dims[0])}, Stride: [tensor.TripleExtent]int{tensor.SingletonExtent, int(attributes.StrideY), int(attributes.StrideX)}, Pad: [tensor.TripleExtent]int{0, int(attributes.PadTop), int(attributes.PadLeft)}}
}

func (b *blasState) convolutionStaging(state *device.State, shapes []cudnn.Shape) (uint64, error) {
	if len(shapes) == 0 {
		return 0, nil
	}
	if b.convolutionLibrary == nil {
		var err error
		b.convolutionLibrary, err = cudnn.Open(state.Stream)
		if err != nil {
			return 0, err
		}
		b.convolutionPlans = map[cudnn.Shape]cudnn.Convolution{}
	}
	for shape, plan := range b.convolutionPlans {
		if !slices.Contains(shapes, shape) {
			if err := b.convolutionLibrary.Release(plan); err != nil {
				return 0, err
			}
			delete(b.convolutionPlans, shape)
		}
	}
	var required uint64
	for _, shape := range shapes {
		plan, ok := b.convolutionPlans[shape]
		if !ok {
			var err error
			plan, err = b.convolutionLibrary.PlanSpatialWinograd(shape)
			if err != nil {
				return 0, err
			}
			b.convolutionPlans[shape] = plan
		}
		// Native group norm borrows a pair of affine coefficients per channel.
		required = max(required, plan.Workspace, uint64(max(shape.In, shape.Out))*2*f32ScalarBytes())
	}
	return required, nil
}

func (b *blasState) closeConvolutions() error {
	if b.convolutionLibrary == nil {
		return nil
	}
	var err error
	for shape, plan := range b.convolutionPlans {
		err = errors.Join(err, b.convolutionLibrary.Release(plan))
		delete(b.convolutionPlans, shape)
	}
	err = errors.Join(err, b.convolutionLibrary.Close())
	b.convolutionLibrary = nil
	return err
}

func (p spatialPlanes) launch(state *device.State, functions functionSet, blas *blasState, _ *q8InputState, node *tensor.Tensor, _ tensor.Attributes, pointers launchPointerFrame) error {
	input, weight, output := pointers.input(0), pointers.input(1), pointers.output()
	if blas == nil || blas.convolutionLibrary == nil {
		return errors.New("winograd convolution was not prepared")
	}
	shape := spatialConvolutionShape(node)
	plan, ok := blas.convolutionPlans[shape]
	if !ok {
		return fmt.Errorf("winograd convolution shape was not prepared: %v", shape)
	}
	positions := uint32(shape.Height * shape.Width)
	channels := uint32(shape.In)
	count := channels * positions
	planarInput, planarOutput := pointers.arena+p.input, pointers.arena+p.output
	channelsOut := uint32(shape.Out)
	outCount := channelsOut * positions
	workspace := blas.staging
	if err := launch1DABI(state, functions[kernelTranspose2dF32], count, &input, &planarInput, &channels, &positions, &count); err != nil {
		return err
	}
	if err := runExternalCall(state, traceTagSpatialConvolution, func() error {
		return blas.convolutionLibrary.Forward(plan, planarInput, weight, workspace, planarOutput)
	}, uint64(planarInput), uint64(weight), uint64(planarOutput), uint64(workspace), uint64(shape.In), uint64(shape.Out), uint64(shape.Height), uint64(shape.Width)); err != nil {
		return err
	}
	blas.stagedNode = nil
	if node.Attrs.(tensor.Conv2DAttributes).HasBias {
		bias := pointers.input(2)
		return launch1DABI(state, functions[kernelTransposeBiasF32], outCount, &planarOutput, &bias, &output, &positions, &channelsOut, &outCount)
	}
	return launch1DABI(state, functions[kernelTranspose2dF32], outCount, &planarOutput, &output, &positions, &channelsOut, &outCount)
}

// A spatial convolution transposes HWC to CHW, convolves, then transposes
// back. Its input can die after the first transpose and its result starts
// only at the last. Pack the two planar images with the graph's activations
// so cuDNN needs separate staging only for its own workspace.
type spatialPlanes struct {
	input, output driver.DevicePtr
}

func (c *CompiledGraph) packSpatial() error {
	const (
		read = iota
		convolve
		write
		phases
	)
	type span struct {
		first, last  int
		size, offset uint64
	}
	roots := make([]span, len(c.order))
	planes := make(map[int]*[2]span)
	var spans []*span
	for i, node := range c.order {
		if a, ok := c.memory.Allocations[node]; ok && a.First == i {
			roots[i] = span{first: i * phases, last: a.Last*phases + write, size: a.Size}
		}
		if attr, ok := node.Attrs.(tensor.Conv2DAttributes); ok && attr.WinogradF32 {
			roots[i].first = i*phases + write
			// A weight or bias sharing the image's storage must survive it.
			if a, ok := c.memory.Allocations[node.Inputs[0]]; ok && a.Last == i {
				roots[a.First].last = i*phases + read
				for _, other := range node.Inputs[1:] {
					if b, ok := c.memory.Allocations[other]; ok && b.First == a.First {
						roots[a.First].last = i*phases + write
					}
				}
			}
			p := &[2]span{
				{first: i*phases + read, last: i*phases + convolve},
				{first: i*phases + convolve, last: i*phases + write},
			}
			for j, t := range [2]*tensor.Tensor{node.Inputs[0], node} {
				size, err := t.Shape.Bytes(t.Type)
				if err != nil {
					return err
				}
				size, ok := checked.Align(size, c.memory.Alignment)
				if !ok {
					return errors.New("convolution plane size overflows")
				}
				p[j].size = size
				spans = append(spans, &p[j])
			}
			planes[i] = p
		}
		if roots[i].size != 0 {
			spans = append(spans, &roots[i])
		}
	}
	// Place the full-resolution images first. A forward best fit strands
	// gaps from the smaller levels between them.
	slices.SortStableFunc(spans, func(a, b *span) int { return cmp.Compare(b.size, a.size) })
	var placed []*span
	var peak uint64
	for _, s := range spans {
		for _, p := range placed {
			if p.last < s.first || s.last < p.first {
				continue
			}
			if p.offset >= s.offset && p.offset-s.offset >= s.size {
				break
			}
			s.offset = max(s.offset, p.offset+p.size)
		}
		end, err := addMemoryBytes(s.offset, s.size)
		if err != nil {
			return err
		}
		peak = max(peak, end)
		at, _ := slices.BinarySearchFunc(placed, s, func(a, b *span) int { return cmp.Compare(a.offset, b.offset) })
		placed = slices.Insert(placed, at, s)
	}
	// Bind one set of plane offsets. The full plan keeps every output live
	// and thus covers runs that move some outputs to retained storage.
	for _, plan := range []*planner.Plan{&c.memory, &c.retainedMemory, &c.retainedAliasMemory} {
		plan.ArenaSize = peak
		for n, a := range plan.Allocations {
			a.Offset = roots[a.First].offset
			plan.Allocations[n] = a
		}
	}
	for i, p := range planes {
		c.nodes[i].launcher = spatialPlanes{driver.DevicePtr(p[0].offset), driver.DevicePtr(p[1].offset)}.launch
	}
	return nil
}
