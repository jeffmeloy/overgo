// Package sequencebatch runs benchmark prompts on independent continuous sequences.
package sequencebatch

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/inference"
	"overgo/internal/model"
	"overgo/internal/tokenizer"
)

// Batch holds the step selected by -batch-sequences and its cache lifetime.
type Batch struct {
	Step         func(context.Context, []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error)
	Close        func() error
	DeviceGreedy bool
}

// Open uses the same output path for a single sequence and for its concurrent peers.
func Open(r *inference.Runner, options inference.ContinuousBatchOptions, greedy bool, deviceTopK int) (Batch, error) {
	options.Device = r.DeviceResident()
	b, err := r.NewContinuousBatch(options)
	if err != nil {
		return Batch{}, err
	}
	batch := Batch{Step: b.Step, Close: b.Close}
	if options.Device && greedy && r.Spec().Profile().Attention == model.AttentionGatedDelta {
		batch.DeviceGreedy, batch.Step = true, b.StepGreedy
	} else if deviceTopK != 0 {
		batch.Step = func(ctx context.Context, inputs []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error) {
			return b.StepTopK(ctx, inputs, uint32(deviceTopK))
		}
	}
	return batch, nil
}

// Run feeds back one token per live prompt at each step. A failed
// transaction has advanced no sequence. Retry those appends separately so
// healthy peers finish, but never publish the degraded run as a measurement.
func Run(ctx context.Context, prompts [][]tokenizer.TokenID, tokens int,
	step func(context.Context, []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error),
	selectToken func(int, inference.SequenceBatchOutput) (tokenizer.TokenID, error),
	tick func() error,
) error {
	inputs := make([]inference.SequenceBatchInput, len(prompts))
	feedback := make([]tokenizer.TokenID, len(prompts))
	for i, p := range prompts {
		inputs[i] = inference.SequenceBatchInput{ID: inference.SequenceID(i + 1), Tokens: p}
	}
	var failed error
	for generation := 0; generation < tokens && len(inputs) > 0; generation++ {
		outputs, err := step(ctx, inputs)
		if err != nil {
			failed = errors.Join(failed, fmt.Errorf("batch step %d: %w", generation, err))
			if len(inputs) == 1 || ctx.Err() != nil {
				return failed
			}
			outputs = nil
			live := inputs[:0]
			for i, in := range inputs {
				if ctx.Err() != nil {
					return errors.Join(failed, ctx.Err())
				}
				row, retryErr := step(ctx, inputs[i:i+1])
				if retryErr != nil {
					failed = errors.Join(failed, fmt.Errorf("sequence %d: %w", in.ID, retryErr))
					continue
				}
				live = append(live, in)
				outputs = append(outputs, row...)
			}
			inputs = live
		}
		if len(outputs) != len(inputs) {
			return errors.Join(failed, errors.New("benchmark: incomplete batch output"))
		}
		live := inputs[:0]
		for i, out := range outputs {
			if out.ID != inputs[i].ID {
				return errors.Join(failed, errors.New("benchmark: out-of-order sequence"))
			}
			token, err := selectToken(generation, out)
			if err != nil {
				failed = errors.Join(failed, fmt.Errorf("sequence %d: %w", out.ID, err))
				continue
			}
			slot := int(out.ID) - 1
			feedback[slot] = token
			live = append(live, inference.SequenceBatchInput{ID: out.ID, Tokens: feedback[slot : slot+1]})
		}
		inputs = live
		if err := tick(); err != nil {
			return errors.Join(failed, err)
		}
	}
	return failed
}
