// CUDA denoiser: resident weights, branch K/V, compiled graphs.
package latentvideo

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// DenoiserCUDASession: one program's resident execution state.
type DenoiserCUDASession struct {
	Program *DenoiserProgram

	worker *device.Worker
	cuda   *executor.Executor

	weightAllocs device.AllocationSet
	weightPtrs   map[string]driver.DevicePtr
	WeightBytes  uint64

	contextCompiled *executor.IndexedGraph
	stepCompiled    *executor.IndexedGraph
	stepCrossSlots  []crossInputSlots
	cameraBiasPtr   driver.DevicePtr
	skip            *sessionSkipGraph

	headBuffer  *executor.DeviceBuffer
	headTargets *executor.RetainedTargets

	// Paired CFG execution graphs (batch=2) sharing weightAllocs with the
	// single-branch graphs; nil when live free VRAM does not fit both passes.
	pairContextCompiled *executor.IndexedGraph
	pairCompiled        *executor.IndexedGraph
	pairCrossSlots      []crossInputSlots
	pairHeadBuffer      *executor.DeviceBuffer
	pairHeadTargets     *executor.RetainedTargets

	branches   []*sessionBranchContext
	pairBranch *sessionPairBranchContext

	ctx context.Context
}

// sessionBranchContext: retained branch K/V and step feeds.
type sessionBranchContext struct {
	owner    *DenoiserCUDASession
	retained *executor.RetainedOutputs
	inputs   *executor.DeviceInputs
}

// sessionPairBranchContext: one paired K/V retention shared by the paired step
// graph and both individual branch handles (at offset 0 and +singleKVBytes).
type sessionPairBranchContext struct {
	cond, uncond *sessionBranchContext
	retained     *executor.RetainedOutputs
	inputs       *executor.DeviceInputs
}

type crossInputSlots struct {
	key   executor.InputSlot
	value executor.InputSlot
}

// sessionSkipGraph caches one compiled skip-layer step graph sharing the
// session's uploaded weights, headBuffer, and branch K/V projections.
type sessionSkipGraph struct {
	blocks      []int
	spec        stepGraphSpec
	compiled    *executor.IndexedGraph
	crossSlots  []crossInputSlots
	headTargets *executor.RetainedTargets
	inputs      *executor.DeviceInputs
}

// NewDenoiserCUDASession: compile, upload once, bind retained head.
func NewDenoiserCUDASession(program *DenoiserProgram, ordinal int) (session *DenoiserCUDASession, err error) {
	if program == nil {
		return nil, errors.New("denoiser session: program is nil")
	}
	worker, err := device.New(ordinal)
	if err != nil {
		return nil, err
	}
	cuda, err := executor.NewWithWorker(worker)
	if err != nil {
		return nil, errors.Join(err, worker.Close())
	}
	session = &DenoiserCUDASession{
		Program:      program,
		worker:       worker,
		cuda:         cuda,
		weightAllocs: device.NewAllocationSet(worker),
		ctx:          context.Background(),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, session.Close())
			session = nil
		}
	}()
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
	if err := cuda.CheckRetainedMemory(session.ctx, session.stepCompiled.Graph, session.stepCompiled.Inputs, []executor.OutputSlot{headSlot}, []uint64{headBytes}); err != nil {
		return session, fmt.Errorf("denoiser session memory admission: %w", err)
	}
	uploaded, err := session.uploadWeights()
	if err != nil {
		return session, err
	}
	session.weightPtrs = uploaded
	if program.stepCameraBias != nil {
		camBytes, err := program.stepCameraBias.Shape.Bytes(dtype.F32)
		if err != nil {
			return session, err
		}
		ptr, err := session.weightAllocs.Upload(session.ctx, make([]byte, camBytes))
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
	session.headBuffer, err = cuda.AllocateDeviceBuffer(session.ctx, headBytes)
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
	if err = session.tryEnablePaired(uploaded); err != nil {
		return session, err
	}
	program.weights = nil
	program.contextWeightInputs = nil
	program.stepWeightInputs = nil
	program.pairContextWeightInputs = nil
	program.pairStepWeightInputs = nil
	return session, nil
}

// PairedReady reports whether this session admitted the batched CFG step graph
// under live free device memory. When false, guided steps run sequentially.
func (s *DenoiserCUDASession) PairedReady() bool {
	return s != nil && s.pairCompiled != nil && s.pairContextCompiled != nil && s.pairHeadBuffer != nil
}

func (s *DenoiserCUDASession) tryEnablePaired(uploaded map[string]driver.DevicePtr) error {
	if s.Program.PairHead == nil || len(s.Program.pairContextKeys) == 0 {
		return nil
	}
	pairContextCompiled, err := executor.CompileIndexed(contextOutputs(s.Program.pairContextKeys, s.Program.pairContextValues)...)
	if err != nil {
		return fmt.Errorf("denoiser session paired context graph: %w", err)
	}
	pairCompiled, err := executor.CompileIndexed(s.Program.PairHead)
	if err != nil {
		return fmt.Errorf("denoiser session paired step graph: %w", err)
	}
	for _, binding := range [...]struct {
		program *executor.IndexedGraph
		inputs  tensor.WeightBindings
	}{
		{pairContextCompiled, s.Program.pairContextWeightInputs},
		{pairCompiled, s.Program.pairStepWeightInputs},
	} {
		for _, node := range binding.inputs {
			pointer, ok := uploaded[node.Name]
			if !ok {
				return fmt.Errorf("denoiser session paired weight %s is not uploaded", node.Name)
			}
			slot, ok := binding.program.Graph.InputSlot(node)
			if !ok {
				return fmt.Errorf("denoiser session paired weight %s is not compiled", node.Name)
			}
			binding.program.Inputs.Pointers[slot] = pointer
		}
	}
	if err := s.bindCameraBiasInput(pairCompiled, s.Program.pairStepCameraBias); err != nil {
		return err
	}
	pairHeadSlot, ok := pairCompiled.Graph.OutputSlot(s.Program.PairHead)
	if !ok {
		return errors.New("denoiser session paired head output is not compiled")
	}
	pairHeadBytes, err := s.Program.PairHead.Shape.Bytes(dtype.F32)
	if err != nil {
		return err
	}
	var pairContextBytes uint64
	for _, key := range s.Program.pairContextKeys {
		keyBytes, err := key.Shape.Bytes(dtype.F32)
		if err != nil {
			return err
		}
		pairContextBytes += 2 * keyBytes
	}
	// Check whether live remaining VRAM (after weights and single-branch head)
	// fits the paired step graph's working set plus its head and paired K/V.
	if err := s.cuda.CheckRetainedMemory(
		s.ctx, pairCompiled.Graph, pairCompiled.Inputs,
		[]executor.OutputSlot{pairHeadSlot}, []uint64{pairHeadBytes, pairContextBytes},
	); err != nil {
		if _, capacityErr := errors.AsType[*executor.MemoryCapacityError](err); capacityErr {
			return nil
		}
		return fmt.Errorf("denoiser session paired memory admission: %w", err)
	}
	crossSlots, err := resolveCrossSlots(pairCompiled.Graph, s.Program.pairStepCrossKeys, s.Program.pairStepCrossValues)
	if err != nil {
		return err
	}
	pairHeadBuffer, err := s.cuda.AllocateDeviceBuffer(s.ctx, pairHeadBytes)
	if err != nil {
		return err
	}
	headValue, err := pairHeadBuffer.Value(s.Program.PairHead.Shape)
	if err != nil {
		return errors.Join(err, pairHeadBuffer.Release(context.WithoutCancel(s.ctx)))
	}
	pairHeadTargets := pairCompiled.Graph.NewRetainedTargets()
	if err := pairHeadTargets.Set(s.Program.PairHead, headValue); err != nil {
		return errors.Join(err, pairHeadBuffer.Release(context.WithoutCancel(s.ctx)))
	}
	s.pairContextCompiled = pairContextCompiled
	s.pairCompiled = pairCompiled
	s.pairCrossSlots = crossSlots
	s.pairHeadBuffer = pairHeadBuffer
	s.pairHeadTargets = pairHeadTargets
	return nil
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

// uploadWeights binds each loaded tensor once across both programs and returns
// the uploaded device pointers by tensor name for optional paired graph binding.
func (s *DenoiserCUDASession) uploadWeights() (map[string]driver.DevicePtr, error) {
	want := len(s.Program.stepWeightInputs)
	for _, node := range s.Program.contextWeightInputs {
		if s.Program.stepWeightInputs.Node(node.Name) == nil {
			want++
		}
	}
	uploaded := make(map[string]driver.DevicePtr, want)
	bound := 0
	// An opened set decodes each tensor as it is taken, so the host holds one at a time.
	err := s.Program.weights.each(func(name string, data []float32) error {
		contextNode := s.Program.contextWeightInputs.Node(name)
		stepNode := s.Program.stepWeightInputs.Node(name)
		node := stepNode
		node = cmp.Or(node, contextNode)
		if node == nil {
			return nil
		}
		bound++
		if contextNode != nil && !tensor.Compatible(contextNode, node) {
			return fmt.Errorf("denoiser session weight %s: graphs disagree on storage", name)
		}
		elements, err := node.Shape.Elements()
		if err != nil || uint64(len(data)) != elements {
			return fmt.Errorf("denoiser session weight %s: have %d elements, need %d", name, len(data), elements)
		}
		payload, err := encodeWeightPayload(data, node.Type)
		if err != nil {
			return fmt.Errorf("denoiser session weight %s: %w", name, err)
		}
		pointer, err := s.weightAllocs.Upload(s.ctx, payload)
		if err != nil {
			return fmt.Errorf("denoiser session upload %s: %w", name, err)
		}
		s.WeightBytes += uint64(len(payload))
		uploaded[name] = pointer
		for _, binding := range [...]struct {
			program *executor.IndexedGraph
			node    *tensor.Tensor
		}{
			{s.contextCompiled, contextNode},
			{s.stepCompiled, stepNode},
		} {
			if binding.node == nil {
				continue
			}
			slot, ok := binding.program.Graph.InputSlot(binding.node)
			if !ok {
				return fmt.Errorf("denoiser session weight %s is not compiled", name)
			}
			binding.program.Inputs.Pointers[slot] = pointer
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if bound != want {
		return nil, fmt.Errorf("denoiser session bound %d weights, need %d", bound, want)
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
func (s *DenoiserCUDASession) ProjectBranchContexts(conditional, unconditional []float32) (any, any, error) {
	if err := s.ReleaseRequestResources(); err != nil {
		return nil, nil, err
	}
	if s.PairedReady() {
		return s.projectPairedBranchContexts(conditional, unconditional)
	}
	cond, err := s.projectBranchContext(conditional)
	if err != nil {
		return nil, nil, err
	}
	uncond, err := s.projectBranchContext(unconditional)
	if err != nil {
		return nil, nil, errors.Join(err, s.ReleaseRequestResources())
	}
	return cond, uncond, err
}

func (s *DenoiserCUDASession) projectPairedBranchContexts(conditional, unconditional []float32) (any, any, error) {
	hostFeeds, err := s.Program.buildContextHostFeeds(s.Program.pairContextInput, s.Program.pairImageContextInput, conditional, unconditional)
	if err != nil {
		return nil, nil, err
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(s.ctx, s.pairContextCompiled.Graph, hostFeeds, s.pairContextCompiled.Inputs, nil, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("denoiser session paired context projection: %w", err)
	}
	pairInputs := s.pairCompiled.Graph.NewDeviceInputs()
	copy(pairInputs.Pointers, s.pairCompiled.Inputs.Pointers)
	condBranch := &sessionBranchContext{owner: s, inputs: s.stepCompiled.Graph.NewDeviceInputs()}
	uncondBranch := &sessionBranchContext{owner: s, inputs: s.stepCompiled.Graph.NewDeviceInputs()}
	copy(condBranch.inputs.Pointers, s.stepCompiled.Inputs.Pointers)
	copy(uncondBranch.inputs.Pointers, s.stepCompiled.Inputs.Pointers)
	for layer := range s.Program.pairStepCrossKeys {
		singleKVBytes, err := s.Program.contextKeys[layer].Shape.Bytes(dtype.F32)
		if err != nil {
			return nil, nil, errors.Join(err, retained.Release(context.WithoutCancel(s.ctx)))
		}
		key, keyOK := retained.Value(s.Program.pairContextKeys[layer])
		val, valueOK := retained.Value(s.Program.pairContextValues[layer])
		if !keyOK || !valueOK {
			return nil, nil, errors.Join(fmt.Errorf("denoiser session paired context layer %d is not retained", layer), retained.Release(context.WithoutCancel(s.ctx)))
		}
		pSlots := s.pairCrossSlots[layer]
		pairInputs.Pointers[pSlots.key] = key.Pointer
		pairInputs.Pointers[pSlots.value] = val.Pointer
		sSlots := s.stepCrossSlots[layer]
		condBranch.inputs.Pointers[sSlots.key] = key.Pointer
		condBranch.inputs.Pointers[sSlots.value] = val.Pointer
		uncondBranch.inputs.Pointers[sSlots.key] = key.Pointer + driver.DevicePtr(singleKVBytes)
		uncondBranch.inputs.Pointers[sSlots.value] = val.Pointer + driver.DevicePtr(singleKVBytes)
	}
	s.pairBranch = &sessionPairBranchContext{
		cond:     condBranch,
		uncond:   uncondBranch,
		retained: retained,
		inputs:   pairInputs,
	}
	return condBranch, uncondBranch, nil
}

// projectBranchContext runs one projection and retains its per-block K/V.
func (s *DenoiserCUDASession) projectBranchContext(values []float32) (any, error) {
	hostFeeds, err := s.Program.buildContextHostFeeds(s.Program.contextInput, s.Program.imageContextInput, values)
	if err != nil {
		return nil, err
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(s.ctx, s.contextCompiled.Graph, hostFeeds, s.contextCompiled.Inputs, nil, nil)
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
			return nil, errors.Join(fmt.Errorf("denoiser session context layer %d is not retained", layer), retained.Release(context.WithoutCancel(s.ctx)))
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
	if s.pairBranch != nil && (branch == s.pairBranch.cond || branch == s.pairBranch.uncond) {
		key, ok := checked.First(s.Program.pairContextKeys)
		if !ok || s.pairBranch.retained == nil {
			return nil, errors.New("denoiser session forward: paired branch context was released")
		}
		if _, live := s.pairBranch.retained.Value(key); !live {
			return nil, errors.New("denoiser session forward: paired branch context was released")
		}
		return branch, nil
	}
	return nil, errors.New("denoiser session forward: branch context was released")
}

// ForwardHeadPair executes the conditional and unconditional branches together
// in one batched step-graph launch when live device memory admitted the paired
// graph, returning paired=false to fall back to sequential ForwardHead calls.
func (s *DenoiserCUDASession) ForwardHeadPair(patchTokens, blockE, headE []float32, condHandle, uncondHandle any) ([]float32, []float32, bool, error) {
	if !s.PairedReady() || s.pairBranch == nil {
		return nil, nil, false, nil
	}
	if condHandle != s.pairBranch.cond || uncondHandle != s.pairBranch.uncond {
		return nil, nil, false, nil
	}
	if _, err := s.branchContext(condHandle); err != nil {
		return nil, nil, false, err
	}
	pairPatch := make([]float32, 2*len(patchTokens))
	copy(pairPatch, patchTokens)
	copy(pairPatch[len(patchTokens):], patchTokens)
	hostFeeds := make(map[*tensor.Tensor]reference.Value, tensor.TripleExtent)
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{s.Program.pairStepPatch, pairPatch, "paired patch tokens"},
		{s.Program.pairStepBlockE, blockE, "block conditioning"},
		{s.Program.pairStepHeadE, headE, "head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, nil, false, err
		}
		hostFeeds[feed.node] = value
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(
		s.ctx, s.pairCompiled.Graph, hostFeeds, s.pairBranch.inputs, s.pairHeadTargets, nil,
	)
	if err != nil {
		return nil, nil, false, fmt.Errorf("denoiser session paired step execution: %w", err)
	}
	value, err := retained.CopyToHost(s.ctx, s.Program.PairHead)
	if releaseErr := retained.Release(context.WithoutCancel(s.ctx)); releaseErr != nil {
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return nil, nil, false, err
	}
	half := len(value.Data) / 2
	return value.Data[:half], value.Data[half:], true, nil
}

// ForwardHead: one step-graph execution into the stable retained head
// target; returns the host head patches.
func (s *DenoiserCUDASession) ForwardHead(patchTokens, blockE, headE []float32, handle any) ([]float32, error) {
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
		s.ctx, s.stepCompiled.Graph, hostFeeds, branch.inputs, s.headTargets, nil,
	)
	if err != nil {
		return nil, fmt.Errorf("denoiser session step execution: %w", err)
	}
	value, err := retained.CopyToHost(s.ctx, s.Program.Head)
	if releaseErr := retained.Release(context.WithoutCancel(s.ctx)); releaseErr != nil {
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return nil, err
	}
	return value.Data, nil
}

func (s *DenoiserCUDASession) ensureSkipGraph(skipBlocks []int) (*sessionSkipGraph, error) {
	if s.skip != nil && slices.Equal(s.skip.blocks, skipBlocks) {
		return s.skip, nil
	}
	spec, err := s.Program.buildStepGraph(1, skipBlocks)
	if err != nil {
		return nil, err
	}
	compiled, err := executor.CompileIndexed(spec.head)
	if err != nil {
		return nil, fmt.Errorf("denoiser session skip graph: %w", err)
	}
	for _, node := range spec.weightInputs {
		pointer, ok := s.weightPtrs[node.Name]
		if !ok {
			return nil, fmt.Errorf("denoiser session skip weight %s is not uploaded", node.Name)
		}
		slot, ok := compiled.Graph.InputSlot(node)
		if !ok {
			return nil, fmt.Errorf("denoiser session skip weight %s is not compiled", node.Name)
		}
		compiled.Inputs.Pointers[slot] = pointer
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
	s.skip = &sessionSkipGraph{
		blocks:      append([]int(nil), skipBlocks...),
		spec:        spec,
		compiled:    compiled,
		crossSlots:  crossSlots,
		headTargets: headTargets,
		inputs:      compiled.Graph.NewDeviceInputs(),
	}
	return s.skip, nil
}

// SetCameraBias uploads the [Seq * Dim] additive token bias produced by
// WanCamAdapter into the resident device buffer bound to the single, paired,
// and skip-layer step graphs.
func (s *DenoiserCUDASession) SetCameraBias(bias []float32) error {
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
	return s.worker.Do(s.ctx, func(state *device.State) error {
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

// ForwardHeadSkip executes one single-branch step pass with skipBlocks set to
// identity, sharing the session's resident weights, retained headBuffer, and
// branch K/V projections.
func (s *DenoiserCUDASession) ForwardHeadSkip(patchTokens, blockE, headE []float32, handle any, skipBlocks []int) ([]float32, error) {
	if s == nil || s.Program == nil || s.cuda == nil || s.stepCompiled == nil || s.headBuffer == nil {
		return nil, errors.New("denoiser session skip forward: closed")
	}
	branch, err := s.branchContext(handle)
	if err != nil {
		return nil, err
	}
	sg, err := s.ensureSkipGraph(skipBlocks)
	if err != nil {
		return nil, err
	}
	copy(sg.inputs.Pointers, sg.compiled.Inputs.Pointers)
	for i, srcIdx := range sg.spec.crossSourceIndices {
		src := s.stepCrossSlots[srcIdx]
		dst := sg.crossSlots[i]
		sg.inputs.Pointers[dst.key] = branch.inputs.Pointers[src.key]
		sg.inputs.Pointers[dst.value] = branch.inputs.Pointers[src.value]
	}
	hostFeeds := make(map[*tensor.Tensor]reference.Value, tensor.TripleExtent)
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{sg.spec.patch, patchTokens, "skip patch tokens"},
		{sg.spec.blockE, blockE, "skip block conditioning"},
		{sg.spec.headE, headE, "skip head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, err
		}
		hostFeeds[feed.node] = value
	}
	retained, err := s.cuda.ExecuteRetainedCompiled(
		s.ctx, sg.compiled.Graph, hostFeeds, sg.inputs, sg.headTargets, nil,
	)
	if err != nil {
		return nil, fmt.Errorf("denoiser session skip step execution: %w", err)
	}
	value, err := retained.CopyToHost(s.ctx, sg.spec.head)
	if releaseErr := retained.Release(context.WithoutCancel(s.ctx)); releaseErr != nil {
		err = errors.Join(err, releaseErr)
	}
	if err != nil {
		return nil, err
	}
	return value.Data, nil
}

// Denoise: the shared guided UniPC loop over this session.
func (s *DenoiserCUDASession) Denoise(ctx context.Context, request DenoiseRequest) (denoiseResult, error) {
	if ctx != nil {
		s.ctx = ctx
	}
	return s.Program.DenoiseWithBackend(s, request)
}

// MemoryStats: runtime-owned device allocation accounting.
func (s *DenoiserCUDASession) MemoryStats() (driver.MemoryStats, error) {
	return s.worker.MemoryStats(s.ctx)
}

// ExecutionStats: launch/copy/graph counters for replay evidence.
func (s *DenoiserCUDASession) ExecutionStats() (driver.ExecutionStats, error) {
	return s.worker.ExecutionStats(s.ctx)
}

// ReleaseRequestResources: drop prompt projections; retain model and graphs.
func (s *DenoiserCUDASession) ReleaseRequestResources() error {
	var errs []error
	for _, branch := range s.branches {
		if branch.retained != nil {
			errs = append(errs, branch.retained.Release(context.WithoutCancel(s.ctx)))
		}
	}
	s.branches = nil
	if s.pairBranch != nil {
		if s.pairBranch.retained != nil {
			errs = append(errs, s.pairBranch.retained.Release(context.WithoutCancel(s.ctx)))
		}
		s.pairBranch = nil
	}
	return errors.Join(errs...)
}

// ReleaseDenoiseResources: release branch, head, and weight storage.
func (s *DenoiserCUDASession) ReleaseDenoiseResources() error {
	var errs []error
	errs = append(errs, s.ReleaseRequestResources())
	if s.headBuffer != nil {
		errs = append(errs, s.headBuffer.Release(context.WithoutCancel(s.ctx)))
		s.headBuffer = nil
	}
	if s.pairHeadBuffer != nil {
		errs = append(errs, s.pairHeadBuffer.Release(context.WithoutCancel(s.ctx)))
		s.pairHeadBuffer = nil
	}
	errs = append(errs, s.weightAllocs.Close(context.WithoutCancel(s.ctx)))
	if s.contextCompiled != nil {
		s.contextCompiled.Inputs = nil
	}
	if s.stepCompiled != nil {
		s.stepCompiled.Inputs = nil
	}
	if s.pairContextCompiled != nil {
		s.pairContextCompiled.Inputs = nil
	}
	if s.pairCompiled != nil {
		s.pairCompiled.Inputs = nil
	}
	s.stepCrossSlots = nil
	s.pairCrossSlots = nil
	s.weightPtrs = nil
	s.skip = nil
	return errors.Join(errs...)
}

// Close: release resources, executor, worker.
func (s *DenoiserCUDASession) Close() error {
	if s == nil {
		return nil
	}
	var errs []error
	errs = append(errs, s.ReleaseDenoiseResources())
	if s.cuda != nil {
		errs = append(errs, s.cuda.Close())
		s.cuda = nil
	}
	if s.worker != nil {
		errs = append(errs, s.worker.Close())
		s.worker = nil
	}
	return errors.Join(errs...)
}
