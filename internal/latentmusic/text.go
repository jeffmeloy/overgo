// Package latentmusic runs the components of the pinned ACE-Step recipe.
package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/hfbpe"
	"overgo/internal/jsonfile"
	"overgo/internal/model"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Blueprint carries the metadata shared by the semantic planner and the DiT.
type Blueprint struct {
	Caption, Lyrics, KeyScale, Language string
	BPM, TimeSignature, Duration        int
}

func (p Blueprint) prompts() (string, string) {
	text := fmt.Sprintf("# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n%s\n\n# Metas\n- bpm: %d\n- timesignature: %d\n- keyscale: %s\n- duration: %d seconds\n<|endoftext|>\n", p.Caption, p.BPM, p.TimeSignature, p.KeyScale, p.Duration)
	lyric := fmt.Sprintf("# Languages\n%s\n\n# Lyric\n%s<|endoftext|>", p.Language, p.Lyrics)
	return text, lyric
}

type textModel struct {
	dir       string
	source    *safetensors.Source
	tokenizer *hfbpe.Tokenizer
	plan      model.ModelPlan
}

func textPlan(dir string) (model.ModelPlan, error) {
	var cfg struct {
		Model   string  `json:"model_type"`
		Width   uint32  `json:"hidden_size"`
		Inner   uint32  `json:"intermediate_size"`
		Heads   uint32  `json:"num_attention_heads"`
		KV      uint32  `json:"num_key_value_heads"`
		Head    uint32  `json:"head_dim"`
		Layers  uint32  `json:"num_hidden_layers"`
		Context uint32  `json:"max_position_embeddings"`
		Vocab   uint32  `json:"vocab_size"`
		Eps     float32 `json:"rms_norm_eps"`
		Theta   float32 `json:"rope_theta"`
	}
	if err := jsonfile.Decode(filepath.Join(dir, "config.json"), &cfg); err != nil {
		return model.ModelPlan{}, err
	}
	if cfg.Model != "qwen3" || min(cfg.Width, cfg.Inner, cfg.Heads, cfg.KV, cfg.Head, cfg.Layers, cfg.Context, cfg.Vocab) == 0 || cfg.Heads%cfg.KV != 0 || cfg.Eps <= 0 || cfg.Theta <= 0 {
		return model.ModelPlan{}, errors.New("invalid ACE-Step Qwen3 configuration")
	}
	spec := model.Spec{
		CommonSpec: model.CommonSpec{Architecture: cfg.Model, Arithmetic: model.ArithmeticPreScaleBF16, BlockCount: cfg.Layers,
			ContextLength: cfg.Context, EmbeddingLength: cfg.Width, FeedForwardLength: cfg.Inner,
			VocabularySize: cfg.Vocab, RMSNormEpsilon: cfg.Eps},
		AttentionSpec: model.AttentionSpec{HeadCount: cfg.Heads, HeadCountKV: cfg.KV, KeyLength: cfg.Head, ValueLength: cfg.Head,
			RopeDimensionCount: cfg.Head, RopeFrequencyBase: cfg.Theta}}
	profile, ok := model.LookupArchitecture(cfg.Model)
	if !ok {
		return model.ModelPlan{}, fmt.Errorf("unknown model architecture %q", cfg.Model)
	}
	return model.CompileModelPlanWithProfile(spec, model.Weights{}, profile)
}

// openText binds an admitted ACE-Step Qwen3Model directory. The two bases
// use the same projections and different widths, vocabularies and BPEs.
func openText(dir string) (*textModel, error) {
	plan, err := textPlan(dir)
	if err != nil {
		return nil, err
	}
	tok, err := hfbpe.Load(dir)
	if err != nil {
		return nil, err
	}
	src, err := safetensors.OpenSource(dir)
	if err != nil {
		return nil, err
	}
	return &textModel{dir, src, tok, plan}, nil
}

func (m *textModel) embed(prompt string) ([]float32, []int, error) {
	ids, err := m.tokenizer.Encode(prompt)
	if err != nil {
		return nil, nil, err
	}
	if len(ids) == 0 || len(ids) > int(m.plan.Spec().ContextLength) {
		return nil, nil, fmt.Errorf("ACE-Step prompt length %d outside context", len(ids))
	}
	values, err := safetensors.TensorRowsF32(m.source.Tensors["embed_tokens.weight"], int(m.plan.Spec().EmbeddingLength), ids)
	return values, ids, err
}

// Only the caption passes through the transformer. ACE-Step supplies the
// raw embedding rows of the separately tokenized lyrics to its lyric tower.
func (m *textModel) encode(ctx context.Context, s *graphruntime.ResidentSession, p Blueprint) (caption, lyrics []float32, err error) {
	if err = ctx.Err(); err != nil {
		return nil, nil, err
	}
	text, lyric := p.prompts()
	lyrics, _, err = m.embed(lyric)
	if err != nil {
		return nil, nil, err
	}
	embed, ids, err := m.embed(text)
	if err != nil {
		return nil, nil, err
	}
	caption, err = m.hidden(ctx, s, embed, len(ids), nil)
	return caption, lyrics, err
}

// Keep the prompt's program alive so successive one-row graphs share
// its weights. Each append retains just the new K/V and releases its predecessor.
type codeCache struct {
	firstCode       int
	held            *graphruntime.ResidentProgram
	past            *executor.RetainedOutputs
	inputs, outputs []*tensor.Tensor
	pointers        []driver.DevicePtr
	pos             int
}

func (m *textModel) graph(rows int, state *codeCache) (input, x *tensor.Tensor, weights tensor.WeightBindings, err error) {
	b := tensor.NewBuilder()
	spec := m.plan.Spec()
	bind := tensor.WeightInputs{Builder: b, Bindings: &weights, MatrixType: dtype.BF16}
	width, head := uint64(spec.EmbeddingLength), uint64(spec.KeyLength)
	q, kv, ff := head*uint64(spec.HeadCount), head*uint64(spec.HeadCountKV), uint64(spec.FeedForwardLength)
	input = b.Input("embedding", dtype.F32, tensor.MustShape(width, uint64(rows)))
	positions := make([]uint32, rows)
	for i := range positions {
		positions[i] = uint32(i)
		if state != nil {
			positions[i] += uint32(state.pos)
		}
	}
	x = input
	for i := range spec.BlockCount {
		layer, err := m.plan.LayerProgram(i)
		if err != nil {
			return nil, nil, nil, err
		}
		weight := func(name string, dims ...uint64) *tensor.Tensor {
			return bind.Input(fmt.Sprintf("layers.%d.%s.weight", i, name), dims...)
		}
		w := model.LayerGraphWeights{
			AttentionNorm:   weight("input_layernorm", width),
			AttentionQ:      weight("self_attn.q_proj", width, q),
			AttentionK:      weight("self_attn.k_proj", width, kv),
			AttentionV:      weight("self_attn.v_proj", width, kv),
			AttentionQNorm:  weight("self_attn.q_norm", head),
			AttentionKNorm:  weight("self_attn.k_norm", head),
			AttentionOutput: weight("self_attn.o_proj", q, width),
			FeedForwardNorm: weight("post_attention_layernorm", width),
			FeedForwardGate: weight("mlp.gate_proj", width, ff),
			FeedForwardUp:   weight("mlp.up_proj", width, ff),
			FeedForwardDown: weight("mlp.down_proj", ff, width),
		}
		context := model.CachedBlockContext{Builder: b, Input: x, Positions: positions, Layer: i, CacheWrite: tensor.CacheWriteConcat, CausalBF16: true}
		if state != nil && state.pos > 0 {
			shape := tensor.MustShape(head, uint64(spec.HeadCountKV), uint64(state.pos))
			context.PastKey = b.Input(fmt.Sprintf("key.%d", i), dtype.F32, shape)
			context.PastValue = b.Input(fmt.Sprintf("value.%d", i), dtype.F32, shape)
			state.inputs = append(state.inputs, context.PastKey, context.PastValue)
		}
		result, err := layer.Build(context, w)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("ACE-Step layer %d: %w", i, err)
		}
		if state != nil {
			state.outputs = append(state.outputs, result.Key, result.Value)
		}
		x = result.Output
	}
	x = m.plan.Normalization().Apply(b, x, bind.Input("norm.weight", width), nil)
	if state != nil {
		x = b.FlatSlice(x, width*uint64(rows-1), width, 1)
		head := bind.Input("audio_head", width, semanticCodes)
		x = b.TopK(b.BF16RoundNative(b.MulMatWithCompute(head, x, tensor.MulMatComputeNativeTensorCore)), 1)
	}
	return input, x, weights, b.Err()
}

func (m *textModel) hidden(ctx context.Context, s *graphruntime.ResidentSession, embed []float32, rows int, state *codeCache) (out []float32, err error) {
	input, x, weights, err := m.graph(rows, state)
	if err != nil {
		return nil, err
	}
	var inputs []*tensor.Tensor
	outputs := []*tensor.Tensor{x}
	if state != nil {
		inputs = state.inputs
		outputs = append(outputs, state.outputs...)
	}
	prog, err := s.Compile(ctx, "ACE-Step Qwen3", inputs, outputs...)
	if err != nil {
		return nil, err
	}
	defer func() {
		if state != nil && state.held == nil && err == nil {
			state.held = prog
			return
		}
		err = errors.Join(err, s.Release(prog))
	}()
	var buf []byte
	for _, node := range weights {
		if node.Name == "audio_head" {
			err = s.Bind(ctx, prog, m.dir, node.Name, node, func() ([]byte, error) {
				table := m.source.Tensors["embed_tokens.weight"]
				rowBytes := uint64(m.plan.Spec().EmbeddingLength) * 2
				data := make([]byte, semanticCodes*rowBytes)
				return data, table.ReadPayload(data, uint64(state.firstCode)*rowBytes)
			})
			if err != nil {
				return nil, err
			}
			continue
		}
		t := m.source.Tensors[node.Name]
		err = s.Bind(ctx, prog, m.dir, node.Name, node, func() ([]byte, error) {
			return aceWeight(node, t, &buf)
		})
		if err != nil {
			return nil, err
		}
	}
	if state != nil {
		retained, e := s.RetainOnce(ctx, prog, map[*tensor.Tensor]reference.Value{input: {Shape: input.Shape, Data: embed}}, state.pointers)
		if e != nil {
			return nil, e
		}
		old := state.past
		state.past = retained
		if old != nil {
			if e := old.Release(); e != nil {
				return nil, e
			}
		}
		state.pointers = state.pointers[:0]
		for _, node := range state.outputs {
			dv, ok := retained.Value(node)
			if !ok {
				return nil, errors.New("missing cache")
			}
			state.pointers = append(state.pointers, dv.Pointer)
		}
		state.pos += rows
		state.inputs = nil
		state.outputs = nil
		pick, e := retained.CopyToHost(ctx, x)
		return pick.Data, e
	}
	result, err := s.Execute(ctx, prog, map[*tensor.Tensor]reference.Value{input: {Shape: input.Shape, Data: embed}})
	if err != nil {
		return nil, err
	}
	return result[x].Data, nil
}

func aceWeight(node *tensor.Tensor, t safetensors.Tensor, buf *[]byte) ([]byte, error) {
	dims := node.Shape.Slice()
	slices.Reverse(dims)
	if t.DType != "BF16" || !slices.Equal(dims, t.Shape) {
		return nil, fmt.Errorf("ACE-Step expected %s BF16 %v, got %s %v", node.Name, dims, t.DType, t.Shape)
	}
	if node.Type == dtype.F32 {
		r, err := safetensors.F32Reader(t)
		if err != nil {
			return nil, err
		}
		return io.ReadAll(r)
	}
	if int64(cap(*buf)) < t.Size() {
		*buf = make([]byte, t.Size())
	}
	data := (*buf)[:t.Size()]
	return data, t.ReadPayload(data, 0)
}
