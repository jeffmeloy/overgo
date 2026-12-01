// CUDA denoiser: resident weights, branch K/V, compiled graphs.
package latentvideo

import (
	"cmp"
	"context"
	"errors"
	"fmt"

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
	WeightBytes  uint64

	contextCompiled *executor.IndexedGraph
	stepCompiled    *executor.IndexedGraph
	stepCrossSlots  []crossInputSlots

	headBuffer  *executor.DeviceBuffer
	headTargets *executor.RetainedTargets

	branches []*sessionBranchContext

	ctx context.Context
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
	session.contextCompiled, err = executor.CompileIndexed(contextGraphOutputs(program)...)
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
	if err = session.uploadWeights(); err != nil {
		return session, err
	}
	session.stepCrossSlots = make([]crossInputSlots, len(program.stepCrossKeys))
	for layer := range program.stepCrossKeys {
		key, keyOK := session.stepCompiled.Graph.InputSlot(program.stepCrossKeys[layer])
		value, valueOK := session.stepCompiled.Graph.InputSlot(program.stepCrossValues[layer])
		if !keyOK || !valueOK {
			return session, fmt.Errorf("denoiser session cross input layer %d is not compiled", layer)
		}
		session.stepCrossSlots[layer] = crossInputSlots{key: key, value: value}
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
	program.weights = nil
	program.contextWeightInputs = nil
	program.stepWeightInputs = nil
	return session, nil
}

func contextGraphOutputs(program *DenoiserProgram) []*tensor.Tensor {
	outputs := make([]*tensor.Tensor, 0, 2*len(program.contextKeys))
	outputs = append(outputs, program.contextKeys...)
	outputs = append(outputs, program.contextValues...)
	return outputs
}

// uploadWeights binds each loaded tensor once across both programs.
func (s *DenoiserCUDASession) uploadWeights() error {
	want := len(s.Program.stepWeightInputs)
	for _, node := range s.Program.contextWeightInputs {
		if s.Program.stepWeightInputs.Node(node.Name) == nil {
			want++
		}
	}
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
		return err
	}
	if bound != want {
		return fmt.Errorf("denoiser session bound %d weights, need %d", bound, want)
	}
	return nil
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

// projectBranchContext runs one projection and retains its per-block K/V.
func (s *DenoiserCUDASession) projectBranchContext(values []float32) (any, error) {
	value, err := feedValue(s.Program.contextInput, values, "context")
	if err != nil {
		return nil, err
	}
	hostFeeds := map[*tensor.Tensor]reference.Value{s.Program.contextInput: value}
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
	key, ok := checked.First(s.Program.contextKeys)
	if !ok {
		return nil, errors.New("denoiser session forward: context graph is unavailable")
	}
	if _, live := branch.retained.Value(key); !live {
		return nil, errors.New("denoiser session forward: branch context was released")
	}
	return branch, nil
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
	errs = append(errs, s.weightAllocs.Close(context.WithoutCancel(s.ctx)))
	if s.contextCompiled != nil {
		s.contextCompiled.Inputs = nil
	}
	if s.stepCompiled != nil {
		s.stepCompiled.Inputs = nil
	}
	s.stepCrossSlots = nil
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
