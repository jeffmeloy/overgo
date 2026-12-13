package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"time"

	"overgo/internal/devicestats"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

func (w *DenoiserWeights) decoded(name string) ([]float32, error) {
	if values, held := w.values[name]; held || w.open == nil {
		return values, nil
	}
	return w.open(name)
}

func (p *DenoiserProgram) weightFeeds(inputs tensor.WeightBindings, feeds map[*tensor.Tensor]reference.Value) error {
	if p.weights == nil {
		return fmt.Errorf("denoiser host weights released to resident session")
	}
	for _, node := range inputs {
		if node.Type != dtype.F32 {
			return fmt.Errorf("weight %s: host feed requires F32 storage, compiled %s", node.Name, node.Type)
		}
		data, err := p.weights.decoded(node.Name)
		if err != nil {
			return err
		}
		elements, err := node.Shape.Elements()
		if err != nil || uint64(len(data)) != elements {
			return fmt.Errorf("weight %s: have %d elements, need %d", node.Name, len(data), elements)
		}
		feeds[node] = reference.Value{Shape: node.Shape, Data: data}
	}
	return nil
}

type contextProjection struct {
	Keys, Values [][]float32
}

func (p *DenoiserProgram) ProjectContext(run graphruntime.Runner, context []float32) (contextProjection, error) {
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.contextWeightInputs)+2)
	if err := p.weightFeeds(p.contextWeightInputs, feeds); err != nil {
		return contextProjection{}, err
	}
	hostFeeds, err := p.buildContextHostFeeds(p.contextInput, p.imageContextInput, context)
	if err != nil {
		return contextProjection{}, err
	}
	maps.Copy(feeds, hostFeeds)
	outputs := make([]*tensor.Tensor, 0, 2*len(p.contextKeys))
	outputs = append(outputs, p.contextKeys...)
	outputs = append(outputs, p.contextValues...)
	results, err := run(outputs, feeds)
	if err != nil {
		return contextProjection{}, fmt.Errorf("denoiser context projection: %w", err)
	}
	projection := contextProjection{}
	for layer := range p.contextKeys {
		projection.Keys = append(projection.Keys, results[p.contextKeys[layer]].Data)
		projection.Values = append(projection.Values, results[p.contextValues[layer]].Data)
	}
	return projection, nil
}

func (p *DenoiserProgram) Forward(
	run graphruntime.Runner,
	patchTokens, blockE, headE []float32,
	context contextProjection,
	outputs []*tensor.Tensor,
) (map[*tensor.Tensor]reference.Value, error) {
	if len(context.Keys) != len(p.stepCrossKeys) || len(context.Values) != len(p.stepCrossValues) {
		return nil, fmt.Errorf("denoiser forward: context projection has %d/%d layers, need %d", len(context.Keys), len(context.Values), len(p.stepCrossKeys))
	}
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.stepWeightInputs)+3+2*len(p.stepCrossKeys))
	if err := p.weightFeeds(p.stepWeightInputs, feeds); err != nil {
		return nil, err
	}
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{p.stepPatch, patchTokens, "patch tokens"},
		{p.stepBlockE, blockE, "block conditioning"},
		{p.stepHeadE, headE, "head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, err
		}
		feeds[feed.node] = value
	}
	for layer := range p.stepCrossKeys {
		key, err := feedValue(p.stepCrossKeys[layer], context.Keys[layer], "cross key")
		if err != nil {
			return nil, err
		}
		value, err := feedValue(p.stepCrossValues[layer], context.Values[layer], "cross value")
		if err != nil {
			return nil, err
		}
		feeds[p.stepCrossKeys[layer]] = key
		feeds[p.stepCrossValues[layer]] = value
	}
	return run(outputs, feeds)
}

type graphRunnerBackend struct {
	program *DenoiserProgram
	run     graphruntime.Runner
}

func (b graphRunnerBackend) ProjectBranchContexts(conditional, unconditional []float32) (any, any, error) {
	cond, err := b.program.ProjectContext(b.run, conditional)
	if err != nil {
		return nil, nil, err
	}
	uncond, err := b.program.ProjectContext(b.run, unconditional)
	return cond, uncond, err
}

func (b graphRunnerBackend) ForwardHead(patchTokens, blockE, headE []float32, branchContext any) ([]float32, error) {
	projection, ok := branchContext.(contextProjection)
	if !ok {
		return nil, fmt.Errorf("denoise forward: branch context is %T, need ContextProjection", branchContext)
	}
	values, err := b.program.Forward(b.run, patchTokens, blockE, headE, projection, []*tensor.Tensor{b.program.Head})
	if err != nil {
		return nil, err
	}
	return values[b.program.Head].Data, nil
}

func (p *DenoiserProgram) Denoise(run graphruntime.Runner, request DenoiseRequest) (denoiseResult, error) {
	return p.DenoiseWithBackend(graphRunnerBackend{program: p, run: run}, request)
}

func (s *DenoiserCUDASession) Denoise(ctx context.Context, request DenoiseRequest) (denoiseResult, error) {
	if ctx != nil {
		s.ctx = ctx
	}
	return s.Program.DenoiseWithBackend(s, request)
}

func (s *referenceEditDenoiserCUDASession) ExecutionStats() (devicestats.ExecutionStats, error) {
	if s == nil || s.worker == nil {
		return devicestats.ExecutionStats{}, errors.New("reference edit denoiser: closed")
	}
	return s.worker.ExecutionStats(s.ctx)
}

func (s *vaeDecoderCUDASession) Profile() map[string]time.Duration {
	return s.profile
}

func (g *Generator) ContextElements() int { return g.contextElements }
