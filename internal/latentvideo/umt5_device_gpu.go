package latentvideo

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/pytorchzip"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// umt5Device shares one weight placement across programs for different prompt
// lengths. Under a device cap only the prefix and upload slots stay on the card.
type umt5Device struct {
	session    *graphruntime.ResidentSession
	checkpoint string
	plan       encoderPlan
	byName     map[string]pytorchzip.TensorBinding
	programs   map[int]umt5Resident
	budget     uint64
	blocks     *graphruntime.BlockStreamer
}

// umt5Resident is one sequence length's compiled program and the graph it was compiled from.
type umt5Resident struct {
	program *graphruntime.ResidentProgram
	block   *graphruntime.ResidentProgram
	graph   *umt5Program
}

// openUMT5Device opens the encoder of the checkpoint, under its validated plan, on the card of ordinal.
func openUMT5Device(ctx context.Context, checkpoint string, plan encoderPlan, ordinal int) (*umt5Device, error) {
	byName, err := encoderBindingsByName(plan)
	if err != nil {
		return nil, err
	}
	session, err := graphruntime.NewResidentSession(ordinal)
	if err != nil {
		return nil, err
	}
	d := &umt5Device{session: session, checkpoint: checkpoint, plan: plan, byName: byName, programs: map[int]umt5Resident{}}
	if err := session.Do(ctx, func(state *device.State) error {
		info, err := state.Driver.DeviceInfo(ordinal)
		d.budget = info.BudgetBytes
		return err
	}); err != nil {
		return nil, errors.Join(err, d.Close(ctx))
	}
	return d, nil
}

// encode gives a sequence's final rows, a row of Dim values for each token, rounded to BF16 as the host encoder's are
// (encodeSequencesStreamed).
func (d *umt5Device) encode(ctx context.Context, tokens []int) ([]float32, error) {
	if d == nil || d.session == nil || len(tokens) == 0 {
		return nil, errors.New("umt5 device: no encoder or no tokens")
	}
	reader, err := openWanCheckpoint(d.checkpoint)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	resident, err := d.programFor(ctx, reader, len(tokens))
	if err != nil {
		return nil, err
	}
	embed, err := reader.ReadTensorRows(d.byName["token_embedding.weight"], tokens, d.plan.Config.Dim)
	if err != nil {
		return nil, err
	}
	outputs, err := d.execute(ctx, resident, map[*tensor.Tensor]reference.Value{
		resident.graph.Embed: {Shape: resident.graph.Embed.Shape, Data: embed},
	})
	if err != nil {
		return nil, fmt.Errorf("umt5 device: %w", err)
	}
	rows, held := outputs[resident.graph.Output]
	if !held {
		return nil, errors.New("umt5 device: the encoder's rows are unavailable")
	}
	dtype.RoundBF16Slice(rows.Data)
	return rows.Data, nil
}

// programFor is the program of seq tokens: the one compiled before, or one compiled now, its weights bound from the
// checkpoint where the session holds none of that name yet.
func (d *umt5Device) programFor(ctx context.Context, reader wanCheckpoint, seq int) (umt5Resident, error) {
	if resident, held := d.programs[seq]; held {
		return resident, nil
	}
	matrixType := dtype.BF16
	if fp8, ok := reader.(fp8WanCheckpoint); ok && fp8.IsFP8("blocks.0.attn.q.weight") {
		matrixType = dtype.F8E4M3
	}
	graph, err := compileUMT5Program(d.plan.Config, seq, matrixType, d.budget != 0)
	if err != nil {
		return umt5Resident{}, err
	}
	var dynamic []*tensor.Tensor
	if graph.block != nil {
		dynamic = []*tensor.Tensor{graph.Embed}
	}
	program, err := d.session.Compile(ctx, "umt5 encoder", dynamic, graph.Output)
	if err != nil {
		return umt5Resident{}, err
	}
	for _, node := range graph.weights {
		binding, named := d.byName[node.Name]
		if !named {
			return umt5Resident{}, errors.Join(fmt.Errorf("umt5 device: the checkpoint binds no %s", node.Name), d.session.Release(ctx, program))
		}
		if err := d.session.Bind(ctx, program, d.checkpoint, node.Name, node, func() ([]byte, error) { return umt5Payload(reader, binding, node.Type) }); err != nil {
			return umt5Resident{}, errors.Join(fmt.Errorf("umt5 device: %s: %w", node.Name, err), d.session.Release(ctx, program))
		}
	}
	resident := umt5Resident{program: program, graph: graph}
	if graph.block != nil {
		resident.block, err = d.session.Compile(ctx, "umt5 block", graph.blockWeights, graph.block)
		if err == nil && d.blocks == nil {
			err = d.placeBlocks(ctx, reader, resident)
		}
		if err != nil {
			return umt5Resident{}, errors.Join(err, d.session.Release(ctx, program, resident.block))
		}
	}
	d.programs[seq] = resident
	return d.programs[seq], nil
}

// The first block leases a feed and a result. Each later block holds the
// previous result until its own is ready, reusing those two equal-sized leases.
// Both guidance branches share one placement even at different token counts.
func (d *umt5Device) placeBlocks(ctx context.Context, reader wanCheckpoint, r umt5Resident) error {
	weights := r.graph.blockWeights
	reserve, err := r.block.Graph.RetainedPoolBytes(r.block.Inputs, weights)
	if err != nil {
		return err
	}
	d.blocks, err = graphruntime.NewBlockStreamer(ctx, d.session, reserve, weights, d.plan.Config.Layers, func(i, j int) ([]byte, error) {
		// The embedding precedes the block bindings, the final norm follows them.
		return umt5Payload(reader, d.plan.bindings[1+i*blockTensorCount+j], weights[j].Type)
	})
	return err
}

func (d *umt5Device) execute(ctx context.Context, r umt5Resident, host map[*tensor.Tensor]reference.Value) (_ map[*tensor.Tensor]reference.Value, err error) {
	if r.block == nil {
		return d.session.Execute(ctx, r.program, host)
	}
	var previous *executor.RetainedOutputs
	defer func() {
		err = errors.Join(err, previous.Release(ctx), r.block.Inputs.Set(r.graph.Embed, 0))
	}()
	var rows driver.DevicePtr
	err = d.blocks.ForEachBlock(ctx, func(_ int, weights []driver.DevicePtr) error {
		if err := r.block.Inputs.Set(r.graph.Embed, rows); err != nil {
			return err
		}
		next, runErr := d.session.Retain(ctx, r.block, host, weights)
		releaseErr := previous.Release(ctx)
		previous, host = next, nil
		if err := errors.Join(runErr, releaseErr); err != nil {
			return err
		}
		out, ok := next.Value(r.graph.block)
		if !ok {
			return errors.New("umt5 device: missing block rows")
		}
		rows = out.Pointer
		return nil
	})
	if err != nil {
		return nil, err
	}
	return d.session.ExecuteDevice(ctx, r.program, nil, []driver.DevicePtr{rows})
}

// umt5Payload is a tensor's bytes in the storage its graph input reads: a
// matrix's native F8E4M3 or BF16 as stored, anything else as F32. The bytes are
// the values the reader returned, as the card reads them (driver.Bytes, as the
// denoiser's weights upload): a copy of them, word by word, had cost the host
// 2.0 s of the 5.6 s each load spent on the encoder's 11 GB before its upload.
func umt5Payload(reader wanCheckpoint, binding pytorchzip.TensorBinding, storage dtype.Type) ([]byte, error) {
	if storage == dtype.F8E4M3 {
		fp8, ok := reader.(fp8WanCheckpoint)
		if !ok {
			return nil, fmt.Errorf("umt5 device: checkpoint does not support F8E4M3 reads for %s", binding.Meta.Name)
		}
		return fp8.ReadF8E4M3(binding)
	}
	if storage == dtype.BF16 {
		values, err := reader.ReadBF16(binding, nil)
		return driver.Bytes(values), err
	}
	values, err := reader.ReadBinding(binding)
	return driver.Bytes(values), err
}

// Close gives the encoder's programs and weights back to the card.
func (d *umt5Device) Close(ctx context.Context) error {
	if d == nil || d.session == nil {
		return nil
	}
	err := errors.Join(d.blocks.Close(), d.session.Close(ctx))
	d.session, d.programs = nil, nil
	return err
}
