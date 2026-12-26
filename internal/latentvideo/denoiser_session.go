// CUDA denoiser: resident weights, branch K/V, compiled graphs.
package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/devicestats"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// DenoiserCUDASession: one program's resident execution state.
type DenoiserCUDASession struct {
	Program *DenoiserProgram

	denoiserDevice
	weightPtrs       map[string]driver.DevicePtr
	stepWeightInputs tensor.WeightBindings

	contextCompiled *executor.IndexedGraph
	stepCompiled    *executor.IndexedGraph
	stepCrossSlots  []crossInputSlots
	cameraBiasPtr   driver.DevicePtr
	skip            *sessionSkipGraph

	headTargets *executor.RetainedTargets

	branches []*sessionBranchContext
}

// sessionBranchContext: retained branch K/V and step feeds.
type sessionBranchContext struct {
	owner    *DenoiserCUDASession
	retained *executor.RetainedOutputs
	inputs   *executor.DeviceInputs
}

type crossInputSlots struct {
	key   executor.InputSlot
	value executor.InputSlot
}

// sessionSkipGraph caches one compiled skip-layer plan sharing the session's
// uploaded weights, headBuffer, and branch K/V projections. When the first
// skipped block is past layer 0, fullCompiled taps Blocks[firstSkip-1].Output
// into tapBuffer during the conditional pass and compiled runs only the suffix
// starting at firstSkip.
type sessionSkipGraph struct {
	blocks         []int
	firstSkip      int
	fullCompiled   *executor.IndexedGraph
	fullCrossSlots []crossInputSlots
	fullTargets    *executor.RetainedTargets
	fullInputs     *executor.DeviceInputs
	tapBuffer      *executor.DeviceBuffer
	spec           stepGraphSpec
	compiled       *executor.IndexedGraph
	crossSlots     []crossInputSlots
	headTargets    *executor.RetainedTargets
	inputs         *executor.DeviceInputs
}

// NewDenoiserCUDASession: compile, upload once, bind retained head.
func NewDenoiserCUDASession(program *DenoiserProgram, ordinal int) (session *DenoiserCUDASession, err error) {
	if program == nil {
		return nil, errors.New("denoiser session: program is nil")
	}
	core, err := newDenoiserDevice(ordinal)
	if err != nil {
		return nil, err
	}
	session = &DenoiserCUDASession{Program: program, denoiserDevice: core}
	defer closeOnError(&session, &err)
	session.contextCompiled, err = executor.CompileIndexed(contextOutputs(program.contextKeys, program.contextValues)...)
	if err != nil {
		return session, fmt.Errorf("denoiser session context graph: %w", err)
	}
	session.stepCompiled, err = executor.CompileIndexed(program.Head)
	if err != nil {
		return session, fmt.Errorf("denoiser session step graph: %w", err)
	}
	headSlot, headOK := session.stepCompiled.Graph.OutputSlot(program.Head)
	if !headOK {
		return session, errors.New("denoiser session head output is not compiled")
	}
	headBytes, err := program.Head.Shape.Bytes(dtype.F32)
	if err != nil {
		return session, err
	}
	// The constructor takes no caller context, so the load runs to its end.
	ctx := context.Background()
	buffers := executor.RetainedBuffers{Classed: []uint64{headBytes}}
	if err := session.cuda.CheckRetainedMemory(ctx, session.stepCompiled.Graph, session.stepCompiled.Inputs, []executor.OutputSlot{headSlot}, buffers); err != nil {
		return session, fmt.Errorf("denoiser session memory admission: %w", err)
	}
	session.weightPtrs, err = session.uploadWeights(ctx, program.weights,
		weightGraph{program.contextWeightInputs, session.contextCompiled},
		weightGraph{program.stepWeightInputs, session.stepCompiled})
	if err != nil {
		return session, err
	}
	if program.stepCameraBias != nil {
		camBytes, err := program.stepCameraBias.Shape.Bytes(dtype.F32)
		if err != nil {
			return session, err
		}
		ptr, err := session.weightAllocs.Upload(ctx, make([]byte, camBytes))
		if err != nil {
			return session, fmt.Errorf("denoiser session camera bias buffer: %w", err)
		}
		session.cameraBiasPtr = ptr
		if err := session.bindCameraBiasInput(session.stepCompiled, program.stepCameraBias); err != nil {
			return session, err
		}
	}
	session.stepCrossSlots, err = resolveCrossSlots(session.stepCompiled.Graph, program.stepCrossKeys, program.stepCrossValues)
	if err != nil {
		return session, err
	}
	session.headBuffer, err = session.cuda.AllocateDeviceBuffer(ctx, headBytes)
	if err != nil {
		return session, err
	}
	headValue, err := session.headBuffer.Value(program.Head.Shape)
	if err != nil {
		return session, err
	}
	session.headTargets = session.stepCompiled.Graph.NewRetainedTargets()
	if err = session.headTargets.Set(program.Head, headValue); err != nil {
		return session, err
	}
	program.weights = nil
	program.contextWeightInputs = nil
	session.stepWeightInputs = program.stepWeightInputs
	program.stepWeightInputs = nil
	return session, nil
}

func resolveCrossSlots(graph *executor.CompiledGraph, keys, values []*tensor.Tensor) ([]crossInputSlots, error) {
	slots := make([]crossInputSlots, len(keys))
	for layer := range keys {
		key, keyOK := graph.InputSlot(keys[layer])
		value, valueOK := graph.InputSlot(values[layer])
		if !keyOK || !valueOK {
			return nil, fmt.Errorf("denoiser session cross input layer %d is not compiled", layer)
		}
		slots[layer] = crossInputSlots{key: key, value: value}
	}
	return slots, nil
}

func contextOutputs(keys, values []*tensor.Tensor) []*tensor.Tensor {
	outputs := make([]*tensor.Tensor, 0, len(keys)+len(values))
	outputs = append(outputs, keys...)
	outputs = append(outputs, values...)
	return outputs
}

// denoiserDevice owns the weights and output buffer common to full clips
// and chunked edits. Each session owns its own projections and history.
type denoiserDevice struct {
	worker       *device.Worker
	cuda         *executor.Executor
	weightAllocs *device.AllocationSet
	headBuffer   *executor.DeviceBuffer
	WeightBytes  uint64
}

func newDenoiserDevice(ordinal int) (denoiserDevice, error) {
	worker, err := device.New(ordinal)
	if err != nil {
		return denoiserDevice{}, err
	}
	cuda, err := executor.NewWithWorker(worker)
	if err != nil {
		return denoiserDevice{}, errors.Join(err, worker.Close())
	}
	weights := device.NewAllocationSet(worker)
	return denoiserDevice{worker: worker, cuda: cuda, weightAllocs: &weights}, nil
}

func (s *denoiserDevice) releaseStorage() error {
	err := errors.Join(s.headBuffer.Release(), closeField(&s.weightAllocs))
	s.headBuffer = nil
	return err
}

func (s *denoiserDevice) close() error {
	return errors.Join(closeField(&s.cuda), closeField(&s.worker))
}

type weightGraph struct {
	weights tensor.WeightBindings
	graph   *executor.IndexedGraph
}

// Index every graph's slots before opening the first payload. A weight is
// decoded and uploaded once, in checkpoint order, even across history graphs.
func (s *denoiserDevice) uploadWeights(ctx context.Context, weights *DenoiserWeights, graphs ...weightGraph) (map[string]driver.DevicePtr, error) {
	type binding struct {
		node  *tensor.Tensor
		slots []*driver.DevicePtr
	}
	bindings := make(map[string]binding)
	for _, g := range graphs {
		for _, node := range g.weights {
			b := bindings[node.Name]
			if b.node != nil && !tensor.Compatible(b.node, node) {
				return nil, fmt.Errorf("denoiser session weight %s: graphs disagree on storage", node.Name)
			}
			slot, ok := g.graph.Graph.InputSlot(node)
			if !ok {
				return nil, fmt.Errorf("denoiser session weight %s is not compiled", node.Name)
			}
			b.node = node
			b.slots = append(b.slots, &g.graph.Inputs.Pointers[slot])
			bindings[node.Name] = b
		}
	}
	uploaded := make(map[string]driver.DevicePtr, len(bindings))
	err := weights.each(func(name string, data []float32) error {
		b, ok := bindings[name]
		if !ok {
			return nil
		}
		elements, err := b.node.Shape.Elements()
		if err != nil || uint64(len(data)) != elements {
			return errors.Join(err, fmt.Errorf("denoiser session weight %s: have %d elements, need %d", name, len(data), elements))
		}
		payload, err := encodeWeightPayload(data, b.node.Type)
		if err != nil {
			return fmt.Errorf("denoiser session weight %s: %w", name, err)
		}
		pointer, err := s.weightAllocs.Upload(ctx, payload)
		if err != nil {
			return fmt.Errorf("denoiser session upload %s: %w", name, err)
		}
		s.WeightBytes += uint64(len(payload))
		uploaded[name] = pointer
		for _, slot := range b.slots {
			*slot = pointer
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(uploaded) != len(bindings) {
		return nil, fmt.Errorf("denoiser session bound %d weights, need %d", len(uploaded), len(bindings))
	}
	return uploaded, nil
}

func encodeWeightPayload(data []float32, storage dtype.Type) ([]byte, error) {
	switch storage {
	case dtype.F32:
		return driver.Bytes(data), nil
	case dtype.BF16:
		payload := make([]uint16, len(data))
		for i, value := range data {
			payload[i] = dtype.Float32ToBF16(value)
		}
		return driver.Bytes(payload), nil
	default:
		return nil, fmt.Errorf("weight storage %s is unsupported", storage)
	}
}

// ProjectBranchContexts prepares one guidance pair. Its retained values remain
// live until the next pair is prepared or request resources are released.
func (s *DenoiserCUDASession) ProjectBranchContexts(ctx context.Context, conditional, unconditional []float32) (any, any, error) {
	if err := s.ReleaseRequestResources(); err != nil {
		return nil, nil, err
	}
	cond, err := s.projectBranchContext(ctx, conditional)
	if err != nil {
		return nil, nil, err
	}
	uncond, err := s.projectBranchContext(ctx, unconditional)
	if err != nil {
		return nil, nil, errors.Join(err, s.ReleaseRequestResources())
	}
	return cond, uncond, err
}

// projectBranchContext runs one projection and retains its per-block K/V.
func (s *DenoiserCUDASession) projectBranchContext(ctx context.Context, values []float32) (any, error) {
	hostFeeds, err := s.Program.buildContextHostFeeds(s.Program.contextInput, s.Program.imageContextInput, values)
	if err != nil {
		return nil, err
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(ctx, s.contextCompiled.Graph, hostFeeds, s.contextCompiled.Inputs, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("denoiser session context projection: %w", err)
	}
	branch := &sessionBranchContext{
		owner:    s,
		retained: retained,
		inputs:   s.stepCompiled.Graph.NewDeviceInputs(),
	}
	copy(branch.inputs.Pointers, s.stepCompiled.Inputs.Pointers)
	for layer := range s.Program.stepCrossKeys {
		key, keyOK := retained.Value(s.Program.contextKeys[layer])
		val, valueOK := retained.Value(s.Program.contextValues[layer])
		if !keyOK || !valueOK {
			return nil, errors.Join(fmt.Errorf("denoiser session context layer %d is not retained", layer), retained.Release())
		}
		slots := s.stepCrossSlots[layer]
		branch.inputs.Pointers[slots.key] = key.Pointer
		branch.inputs.Pointers[slots.value] = val.Pointer
	}
	s.branches = append(s.branches, branch)
	return branch, nil
}

func (s *DenoiserCUDASession) branchContext(branchContext any) (*sessionBranchContext, error) {
	branch, ok := branchContext.(*sessionBranchContext)
	if !ok || branch == nil {
		return nil, fmt.Errorf("denoiser session forward: branch context is %T", branchContext)
	}
	if branch.owner != s {
		return nil, errors.New("denoiser session forward: branch context belongs to another session")
	}
	if branch.retained != nil {
		key, ok := checked.First(s.Program.contextKeys)
		if !ok {
			return nil, errors.New("denoiser session forward: context graph is unavailable")
		}
		if _, live := branch.retained.Value(key); !live {
			return nil, errors.New("denoiser session forward: branch context was released")
		}
		return branch, nil
	}
	return nil, errors.New("denoiser session forward: branch context was released")
}

// ForwardHead: one step-graph execution into the stable retained head
// target; returns the host head patches.
func (s *DenoiserCUDASession) ForwardHead(ctx context.Context, patchTokens, blockE, headE []float32, handle any) ([]float32, error) {
	if s == nil || s.Program == nil || s.cuda == nil || s.stepCompiled == nil || s.headBuffer == nil {
		return nil, errors.New("denoiser session forward: closed")
	}
	branch, err := s.branchContext(handle)
	if err != nil {
		return nil, err
	}
	hostFeeds := make(map[*tensor.Tensor]reference.Value, tensor.TripleExtent)
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{s.Program.stepPatch, patchTokens, "patch tokens"},
		{s.Program.stepBlockE, blockE, "block conditioning"},
		{s.Program.stepHeadE, headE, "head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, err
		}
		hostFeeds[feed.node] = value
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(
		ctx, s.stepCompiled.Graph, hostFeeds, branch.inputs, s.headTargets, nil,
	)
	if err != nil {
		return nil, fmt.Errorf("denoiser session step execution: %w", err)
	}
	value, err := retained.CopyToHost(ctx, s.Program.Head)
	if releaseErr := retained.Release(); releaseErr != nil {
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return nil, err
	}
	return value.Data, nil
}

func (s *DenoiserCUDASession) bindWeights(compiled *executor.IndexedGraph, weights tensor.WeightBindings, what string) error {
	for _, node := range weights {
		pointer, ok := s.weightPtrs[node.Name]
		if !ok {
			return fmt.Errorf("denoiser session %s weight %s is not uploaded", what, node.Name)
		}
		slot, ok := compiled.Graph.InputSlot(node)
		if !ok {
			return fmt.Errorf("denoiser session %s weight %s is not compiled", what, node.Name)
		}
		compiled.Inputs.Pointers[slot] = pointer
	}
	return nil
}

func (s *DenoiserCUDASession) ensureSkipGraph(ctx context.Context, skipBlocks []int) (*sessionSkipGraph, error) {
	if s.skip != nil && slices.Equal(s.skip.blocks, skipBlocks) {
		return s.skip, nil
	}
	firstSkip := slices.Min(skipBlocks)
	spec, err := s.Program.buildStepGraph(firstSkip, skipBlocks)
	if err != nil {
		return nil, err
	}
	compiled, err := executor.CompileIndexed(spec.head)
	if err != nil {
		return nil, fmt.Errorf("denoiser session skip graph: %w", err)
	}
	if err := s.bindWeights(compiled, spec.weightInputs, "skip"); err != nil {
		return nil, err
	}
	if err := s.bindCameraBiasInput(compiled, spec.cameraBias); err != nil {
		return nil, err
	}
	crossSlots, err := resolveCrossSlots(compiled.Graph, spec.crossKeys, spec.crossValues)
	if err != nil {
		return nil, err
	}
	headValue, err := s.headBuffer.Value(spec.head.Shape)
	if err != nil {
		return nil, err
	}
	headTargets := compiled.Graph.NewRetainedTargets()
	if err := headTargets.Set(spec.head, headValue); err != nil {
		return nil, err
	}
	next := &sessionSkipGraph{
		blocks:      append([]int(nil), skipBlocks...),
		firstSkip:   firstSkip,
		spec:        spec,
		compiled:    compiled,
		crossSlots:  crossSlots,
		headTargets: headTargets,
		inputs:      compiled.Graph.NewDeviceInputs(),
	}
	if firstSkip > 0 {
		tapNode := s.Program.Blocks[firstSkip-1].Output
		tapBytes, err := tapNode.Shape.Bytes(dtype.F32)
		if err != nil {
			return nil, err
		}
		fullCompiled, err := executor.CompileIndexed(s.Program.Head, tapNode)
		if err != nil {
			return nil, fmt.Errorf("denoiser session skip tap graph: %w", err)
		}
		if err := s.bindWeights(fullCompiled, s.stepWeightInputs, "skip tap"); err != nil {
			return nil, err
		}
		if err := s.bindCameraBiasInput(fullCompiled, s.Program.stepCameraBias); err != nil {
			return nil, err
		}
		fullCrossSlots, err := resolveCrossSlots(fullCompiled.Graph, s.Program.stepCrossKeys, s.Program.stepCrossValues)
		if err != nil {
			return nil, err
		}
		tapBuffer, err := s.cuda.AllocateFixedDeviceBuffer(ctx, tapBytes)
		if err != nil {
			return nil, fmt.Errorf("denoiser session skip tap buffer: %w", err)
		}
		tapValue, err := tapBuffer.Value(tapNode.Shape)
		if err != nil {
			return nil, errors.Join(err, tapBuffer.Release())
		}
		fullHeadValue, err := s.headBuffer.Value(s.Program.Head.Shape)
		if err != nil {
			return nil, errors.Join(err, tapBuffer.Release())
		}
		fullTargets := fullCompiled.Graph.NewRetainedTargets()
		if err := fullTargets.Set(s.Program.Head, fullHeadValue); err != nil {
			return nil, errors.Join(err, tapBuffer.Release())
		}
		if err := fullTargets.Set(tapNode, tapValue); err != nil {
			return nil, errors.Join(err, tapBuffer.Release())
		}
		hiddenSlot, ok := compiled.Graph.InputSlot(spec.hiddenIn)
		if !ok {
			return nil, errors.Join(errors.New("denoiser session skip hidden input is not compiled"), tapBuffer.Release())
		}
		compiled.Inputs.Pointers[hiddenSlot] = tapValue.Pointer
		next.fullCompiled = fullCompiled
		next.fullCrossSlots = fullCrossSlots
		next.fullTargets = fullTargets
		next.fullInputs = fullCompiled.Graph.NewDeviceInputs()
		next.tapBuffer = tapBuffer
	}
	if s.skip != nil && s.skip.tapBuffer != nil {
		if err := s.skip.tapBuffer.Release(); err != nil {
			if next.tapBuffer != nil {
				err = errors.Join(err, next.tapBuffer.Release())
			}
			return nil, err
		}
	}
	s.skip = next
	return s.skip, nil
}

// SetCameraBias uploads the [Seq * Dim] additive token bias produced by
// WanCamAdapter into the resident device buffer bound to the single, paired,
// and skip-layer step graphs.
func (s *DenoiserCUDASession) SetCameraBias(ctx context.Context, bias []float32) error {
	if s == nil || s.Program == nil || s.worker == nil {
		return errors.New("denoiser session camera bias: closed")
	}
	if s.Program.stepCameraBias == nil {
		if len(bias) > 0 {
			return errors.New("denoiser session camera bias: checkpoint has no control_adapter")
		}
		return nil
	}
	need := s.Program.Geometry.Seq * s.Program.Config.Dim
	if len(bias) == 0 {
		bias = make([]float32, need)
	}
	if len(bias) != need {
		return fmt.Errorf("denoiser session camera bias: have %d elements, need %d", len(bias), need)
	}
	return s.worker.Do(ctx, func(state *device.State) error {
		return state.Driver.MemcpyHtoD(s.cameraBiasPtr, driver.Bytes(bias))
	})
}

func (s *DenoiserCUDASession) bindCameraBiasInput(compiled *executor.IndexedGraph, node *tensor.Tensor) error {
	if node == nil {
		return nil
	}
	slot, ok := compiled.Graph.InputSlot(node)
	if !ok {
		return errors.New("denoiser session camera bias input is not compiled")
	}
	compiled.Inputs.Pointers[slot] = s.cameraBiasPtr
	return nil
}

// ForwardHeadWithSkip executes the full conditional pass and its skip-layer
// variant sharing resident weights, headBuffer, and branch K/V projections.
// When the first skipped layer is past block 0, the prefix hidden state is
// retained on device during the full pass so the skip pass runs only the tail.
func (s *DenoiserCUDASession) ForwardHeadWithSkip(ctx context.Context, patchTokens, blockE, headE []float32, handle any, skipBlocks []int) ([]float32, []float32, error) {
	if s == nil || s.Program == nil || s.cuda == nil || s.stepCompiled == nil || s.headBuffer == nil {
		return nil, nil, errors.New("denoiser session skip forward: closed")
	}
	branch, err := s.branchContext(handle)
	if err != nil {
		return nil, nil, err
	}
	sg, err := s.ensureSkipGraph(ctx, skipBlocks)
	if err != nil {
		return nil, nil, err
	}
	var fullOut []float32
	if sg.firstSkip > 0 {
		copy(sg.fullInputs.Pointers, sg.fullCompiled.Inputs.Pointers)
		for i, dst := range sg.fullCrossSlots {
			src := s.stepCrossSlots[i]
			sg.fullInputs.Pointers[dst.key] = branch.inputs.Pointers[src.key]
			sg.fullInputs.Pointers[dst.value] = branch.inputs.Pointers[src.value]
		}
		fullFeeds := make(map[*tensor.Tensor]reference.Value, tensor.TripleExtent)
		for _, feed := range []struct {
			node *tensor.Tensor
			data []float32
			what string
		}{
			{s.Program.stepPatch, patchTokens, "patch tokens"},
			{s.Program.stepBlockE, blockE, "block conditioning"},
			{s.Program.stepHeadE, headE, "head conditioning"},
		} {
			value, err := feedValue(feed.node, feed.data, feed.what)
			if err != nil {
				return nil, nil, err
			}
			fullFeeds[feed.node] = value
		}
		retained, err := s.cuda.ExecuteRetainedCompiled(
			ctx, sg.fullCompiled.Graph, fullFeeds, sg.fullInputs, sg.fullTargets, nil,
		)
		if err != nil {
			return nil, nil, fmt.Errorf("denoiser session step tap execution: %w", err)
		}
		value, err := retained.CopyToHost(ctx, s.Program.Head)
		if releaseErr := retained.Release(); releaseErr != nil {
			err = errors.Join(err, releaseErr)
		}
		if err != nil {
			return nil, nil, err
		}
		fullOut = value.Data
	} else {
		fullOut, err = s.ForwardHead(ctx, patchTokens, blockE, headE, handle)
		if err != nil {
			return nil, nil, err
		}
	}
	copy(sg.inputs.Pointers, sg.compiled.Inputs.Pointers)
	for i, srcIdx := range sg.spec.crossSourceIndices {
		src := s.stepCrossSlots[srcIdx]
		dst := sg.crossSlots[i]
		sg.inputs.Pointers[dst.key] = branch.inputs.Pointers[src.key]
		sg.inputs.Pointers[dst.value] = branch.inputs.Pointers[src.value]
	}
	hostFeeds := make(map[*tensor.Tensor]reference.Value, tensor.TripleExtent)
	if sg.spec.patch != nil {
		value, err := feedValue(sg.spec.patch, patchTokens, "skip patch tokens")
		if err != nil {
			return nil, nil, err
		}
		hostFeeds[sg.spec.patch] = value
	}
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{sg.spec.blockE, blockE, "skip block conditioning"},
		{sg.spec.headE, headE, "skip head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, nil, err
		}
		hostFeeds[feed.node] = value
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(
		ctx, sg.compiled.Graph, hostFeeds, sg.inputs, sg.headTargets, nil,
	)
	if err != nil {
		return nil, nil, fmt.Errorf("denoiser session skip step execution: %w", err)
	}
	value, err := retained.CopyToHost(ctx, sg.spec.head)
	if releaseErr := retained.Release(); releaseErr != nil {
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return nil, nil, err
	}
	return fullOut, value.Data, nil
}

// MemoryStats: runtime-owned device allocation accounting, read alike after the request that set the session's
// context ended (device.Worker.MemoryStats takes none).
func (s *denoiserDevice) MemoryStats() (devicestats.MemoryStats, error) {
	return s.worker.MemoryStats()
}

// ExecutionStats: launch/copy/graph counters for replay evidence, read as MemoryStats is.
func (s *denoiserDevice) ExecutionStats() (devicestats.ExecutionStats, error) {
	return s.worker.ExecutionStats()
}

// ReleaseRequestResources: drop prompt projections; retain model and graphs.
func (s *DenoiserCUDASession) ReleaseRequestResources() error {
	var errs []error
	for _, branch := range s.branches {
		if branch.retained != nil {
			errs = append(errs, branch.retained.Release())
		}
	}
	s.branches = nil
	return errors.Join(errs...)
}

// ReleaseDenoiseResources: release branch, head, and weight storage.
func (s *DenoiserCUDASession) ReleaseDenoiseResources() error {
	var errs []error
	errs = append(errs, s.ReleaseRequestResources())
	errs = append(errs, s.releaseStorage())
	if s.contextCompiled != nil {
		s.contextCompiled.Inputs = nil
	}
	if s.stepCompiled != nil {
		s.stepCompiled.Inputs = nil
	}
	if s.skip != nil && s.skip.tapBuffer != nil {
		errs = append(errs, s.skip.tapBuffer.Release())
	}
	s.stepCrossSlots = nil
	s.weightPtrs = nil
	s.stepWeightInputs = nil
	s.skip = nil
	return errors.Join(errs...)
}

// Close: release resources, executor, worker.
func (s *DenoiserCUDASession) Close() error {
	if s == nil {
		return nil
	}
	return errors.Join(s.ReleaseDenoiseResources(), s.close())
}
