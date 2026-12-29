package latentmusic

import (
	"context"
	"errors"

	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
)

// generate follows the fixed-metadata recipe. Only the tied audio section
// of the vocabulary participates in the choice at each 5 Hz step.
func (m *textModel) generate(ctx context.Context, s *graphruntime.ResidentSession, p Blueprint, mode Planner, seed int64) (codes []int, err error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := p.validate(); err != nil {
		return nil, err
	}
	emb, ids, err := m.embed(p.codePrompt())
	if err != nil {
		return nil, err
	}
	start, ok := m.tokenizer.SpecialID("<|audio_code_0|>")
	end, ok2 := m.tokenizer.SpecialID("<|audio_code_63999|>")
	table := m.source.Tensors["embed_tokens.weight"]
	width := int(m.plan.Spec().EmbeddingLength)
	if !ok || !ok2 || start < 0 || end-start+1 != semanticCodes || table.DType != "BF16" ||
		len(table.Shape) != 2 || table.Shape[0] <= uint64(end) || table.Shape[1] != uint64(width) {
		return nil, errors.New("invalid audio vocabulary")
	}
	if p.Duration > (int(m.plan.Spec().ContextLength)-len(ids)+1)/codesPerSecond {
		return nil, errors.New("duration outside model context")
	}
	config := sampling.Config{Seed: seed}
	if mode == Sampled {
		// ACE-Step 2e59c9d0, generate_with_stop_condition. Greedy selection
		// can repeat the same silence code across the entire vocal.
		config.Temperature = 0.85
	}
	sampler, err := sampling.New(config)
	if err != nil {
		return nil, err
	}
	state := codeCache{firstCode: start}
	defer func() {
		if state.past != nil {
			err = errors.Join(err, state.past.Release())
		}
		err = errors.Join(err, s.Release(state.held))
	}()
	for i := range p.Duration * codesPerSecond {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		if i > 0 {
			row, e := safetensors.TensorRowsF32(table, width, []int{start + codes[i-1]})
			if e != nil {
				return nil, e
			}
			emb = row
		}
		logits, e := m.hidden(ctx, s, emb, len(emb)/width, &state)
		if e != nil {
			return nil, e
		}
		code, e := sampler.Sample(logits)
		if e != nil {
			return nil, e
		}
		codes = append(codes, code)
	}
	return codes, nil
}
