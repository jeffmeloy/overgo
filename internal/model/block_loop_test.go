package model

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func loopFixture() *gguf.File {
	file := &gguf.File{Metadata: archMetadata("dory2",
		".block_count", 5, ".context_length", 16, ".embedding_length", 4, ".vocab_size", 8,
		".feed_forward_length", 6, ".attention.head_count", 2, ".attention.head_count_kv", 1,
		".attention.key_length", 2, ".attention.value_length", 2, ".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3, ".ssm.inner_size", 4, ".ssm.state_size", 2,
		".ssm.time_step_rank", 4, ".ssm.group_count", 2, ".ssm.householder_count", 3,
		".input_layer_count", 1, ".recurrent_layer_count", 3, ".output_layer_count", 1,
		".num_loops", 4, ".layer_pattern", "M-*M-", ".recurrent_kv_cache_mode", "per_loop",
		".loop_conditioning.hidden_size", 2, ".loop_conditioning.max_loops", 4,
		".loop_adapter_rank", 1, ".loop_input_mixing", true,
	), Tensors: tensorInfos("token_embd.weight", 4, 8, "output_norm.weight", 4,
		"state_alpha.weight", 4, "loop_entry_norm.weight", 4)}
	add := func(entries ...any) { file.Tensors = append(file.Tensors, tensorInfos(entries...)...) }
	linear := func(name string, in, out int) { add(name+".weight", in, out, name+".bias", out) }
	linear("loop_cond_up", 4, 2)
	linear("loop_cond_down", 2, 2)
	linear("state_update", 4, 4)
	for _, name := range []string{"loop_entry_gamma", "loop_entry_beta", "loop_input_mix", "loop_exit_gate"} {
		linear(name, 2, 4)
	}
	for i, kind := range "M-*M-" {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_norm.weight", 4)
		if i > 0 {
			for _, name := range []string{"loop_gamma", "loop_beta", "loop_gate"} {
				linear(p+name, 2, 4)
			}
			linear(p+"loop_adapter_gate", 2, 1)
			add(p+"loop_adapter_down.weight", 4, 1, p+"loop_adapter_up.weight", 1, 4)
		}
		switch kind {
		case 'M':
			add(p+"attn_q.weight", 4, 4, p+"attn_k.weight", 4, 12, p+"attn_v.weight", 4, 12,
				p+"attn_gate.weight", 4, 4, p+"ssm_alpha.weight", 4, 4, p+"ssm_beta.weight", 4, 12,
				p+"ssm_conv1d.weight", 3, 28, p+"ssm_dt.bias", 4, p+"ssm_a", 4,
				p+"ssm_norm.weight", 4, p+"ssm_out.weight", 4, 4)
		case '*':
			add(p+"attn_q.weight", 4, 4, p+"attn_k.weight", 4, 2,
				p+"attn_v.weight", 4, 2, p+"attn_output.weight", 4, 4)
		case '-':
			add(p+"ffn_up.weight", 4, 6, p+"ffn_down.weight", 6, 4)
		}
	}
	return file
}

type loopRun struct {
	output, input, delta []float32
	states, conditions   [][]float32
	cache                []CachePair[reference.Value]
}

func bindLoopLayers(t *testing.T, weights Weights, g *LoopContext) []LayerGraphWeights {
	t.Helper()
	layers := make([]LayerGraphWeights, len(weights.Layers))
	for i := range layers {
		testcheck.NoError(t, BindLayerGraphInventory(&weights.Layers[i], &layers[i], func(_ LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
			return g.Bind(*info)
		}))
	}
	return layers
}

func runLoop(t *testing.T, plan ModelPlan, weights Weights, count uint32, active bool, data []float32, past []CachePair[reference.Value]) loopRun {
	t.Helper()
	b := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]reference.Value{}
	input := fedInput(b, feeds)
	bind := func(info gguf.TensorInfo) (*tensor.Tensor, error) {
		shape := tensor.MustShape(info.Shape[:info.Dimensions]...)
		v := make([]float32, testcheck.Must(shape.Elements())(t))
		for i := range v {
			v[i] = float32((i*7+len(info.Name))%13-6) / 32
		}
		switch {
		case strings.HasSuffix(info.Name, "norm.weight"):
			for i := range v {
				v[i] = 1
			}
		case info.Name == "loop_cond_up.weight":
			v = []float32{1, 0, 0, 1, 0, 1, 1, 0}
		case info.Name == "loop_cond_down.weight":
			v = []float32{1, 0, 0, 1}
		case strings.HasPrefix(info.Name, "loop_cond_"):
			clear(v)
		case !active && strings.Contains(info.Name, "loop_"):
			clear(v)
		}
		return input(info.Name, reference.Value{Shape: shape, Data: v}), nil
	}
	g := &LoopContext{Count: count, Bind: bind}
	layers := bindLoopLayers(t, weights, g)
	positions := make([]uint32, len(data)/4)
	for i := range positions {
		positions[i] = uint32(i)
		if past != nil {
			positions[i] += uint32(past[2].Key.Shape.Dims[2])
		}
	}
	x := input("x", reference.Value{Shape: tensor.MustShape(4, uint64(len(positions))), Data: data})
	order := plan.Spec().Loop.Schedule(count)
	var outputs []*tensor.Tensor
	for i, layer := range order {
		program := testcheck.Must(plan.LayerProgram(layer))(t)
		c := CachedBlockContext{Builder: b, Input: x, Layer: layer, Recurrent: program.Layer().Recurrent, Loop: g, Positions: positions}
		var pair CachePair[reference.Value]
		if past != nil {
			pair = past[i]
		} else if c.Recurrent {
			schema := testcheck.Must(plan.CacheSchema(layer, 1))(t).Primary
			pair = NewCachePair(reference.ZeroValue(schema.Key.Value.Shape), reference.ZeroValue(schema.Value.Value.Shape))
		}
		if pair.Key.Shape.Rank != 0 {
			c.PastKey = input(fmt.Sprintf("k%d", i), pair.Key)
			c.PastValue = input(fmt.Sprintf("v%d", i), pair.Value)
		}
		r := testcheck.Must(program.Build(c, layers[layer]))(t)
		x = r.Output
		outputs = append(outputs, r.Key, r.Value)
	}
	outputs = append(outputs, x, g.Input, g.DeltaInput, g.DeltaOutput)
	outputs = append(outputs, g.States...)
	outputs = append(outputs, g.Conditions...)
	values := testcheck.Must(reference.Execute(outputs, feeds))(t)
	result := loopRun{output: values[x].Data, input: values[g.Input].Data, delta: values[g.DeltaOutput].Data}
	for i := range order {
		result.cache = append(result.cache, NewCachePair(values[outputs[2*i]], values[outputs[2*i+1]]))
	}
	for _, state := range g.States {
		result.states = append(result.states, values[state].Data)
	}
	for _, condition := range g.Conditions {
		result.conditions = append(result.conditions, values[condition].Data)
	}
	return result
}

func TestLoopedBlockBuildsFromItsProfile(t *testing.T) {
	file := loopFixture()
	spec := testcheck.Must(ReadSpec(file))(t)
	weights := testcheck.Must(ReadWeights(file, spec))(t)
	plan := testcheck.Must(CompileModelPlanWithProfile(spec, weights, spec.Profile()))(t)
	t.Run("refuse-inconsistent-metadata", func(t *testing.T) {
		for key, value := range map[string]any{
			"loop_conditioning.hidden_size": uint32(3), "loop_adapter_rank": uint32(5),
			"layer_pattern": "M-*?-", "num_loops": uint32(0), "recurrent_kv_cache_mode": "unknown",
			"ssm.householder_count": uint32(0), "ssm.inner_size": uint32(3), "ssm.group_count": uint32(3),
			"input_layer_count": uint32(2), "recurrent_layer_count": uint32(0), "loop_input_mixing": "yes",
		} {
			bad := loopFixture()
			for i := range bad.Metadata {
				if bad.Metadata[i].Key == spec.Architecture+"."+key {
					bad.Metadata[i].Value.Data = value
				}
			}
			if _, err := ReadSpec(bad); err == nil {
				t.Errorf("accepted invalid %s", key)
			}
		}
	})
	if !slices.Equal(spec.Loop.Schedule(2), []uint32{0, 1, 2, 3, 1, 2, 3, 4}) || spec.Loop.Schedule(5) != nil ||
		!slices.Equal(spec.Loop.Schedule(0), spec.Loop.Schedule(4)) {
		t.Fatal("unexpected shared-weight traversal")
	}
	data := []float32{.5, -.125, .25, 1, -.25, .75, -1, .5}
	one := runLoop(t, plan, weights, 1, false, data, nil)
	t.Run("mixed-projection-precision", func(t *testing.T) {
		// Host graph inputs materialize as F32. Only the up projection
		// was stored as BF16, so only its input should be rounded.
		mixed := testcheck.Must(ReadWeights(file, spec))(t)
		mixed.Loop.CondUp.Type = dtype.BF16
		mixedPlan := testcheck.Must(CompileModelPlanWithProfile(spec, mixed, spec.Profile()))(t)
		got := runLoop(t, mixedPlan, mixed, 1, false, data, nil)
		x := float64(dtype.RoundBF16(float32(math.Cos(100))) + dtype.RoundBF16(float32(math.Sin(25))))
		// The two rounded inputs sum exactly. SiLU takes an exp, add and divide.
		testcheck.RequireRounded(t, "BF16 condition", got.conditions[0][:1], []float64{x / (1 + math.Exp(-x))}, 3, 3, 2)
		if !slices.Equal(got.output, one.output) || slices.Equal(got.conditions[0], one.conditions[0]) {
			t.Fatal("projection rounding crossed into unconditioned weights or did not take effect")
		}
	})
	if slices.Equal(data, one.input) || slices.Equal(one.input, one.states[0]) || slices.Equal(one.states[0], one.output) {
		t.Fatal("fixture must exercise all three blocks")
	}
	for _, count := range []uint32{1, 2, 3, 4} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			initial := runLoop(t, plan, weights, count, false, data, nil)
			if !slices.Equal(initial.output, one.output) || len(initial.states) != int(count) || len(initial.conditions) != int(count) {
				t.Fatal("initial conditioning lost the single-pass identity")
			}
			for pass, state := range initial.states {
				if !slices.Equal(state, one.states[0]) {
					t.Fatalf("initial state changed after pass %d", pass)
				}
				progress, budget := float32(pass+1)/float32(count)*100, float32(count)/4*100
				silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
				want := []float64{silu(math.Cos(float64(progress)) + math.Sin(float64(budget))), silu(math.Sin(float64(progress)) + math.Cos(float64(budget)))}
				// Two trig results, sum and SiLU (exp, add, divide), on terms of magnitude at most two.
				testcheck.RequireRounded(t, "condition", initial.conditions[pass], want, 6, 6, 2)
			}
			full := runLoop(t, plan, weights, count, true, data, nil)
			if slices.Equal(initial.output, full.output) || !slices.Equal(initial.delta, full.delta) || !slices.Equal(initial.input, full.input) {
				t.Fatal("conditioning must affect only the recurrent and output blocks")
			}
			for i := 1; i < int(count); i++ {
				if slices.Equal(full.states[i-1], full.states[i]) || slices.Equal(full.cache[3].Value.Data, full.cache[3+3*i].Value.Data) {
					t.Fatal("active pass did not advance independently")
				}
			}
			first := runLoop(t, plan, weights, count, true, data[:4], nil)
			last := runLoop(t, plan, weights, count, true, data[4:], first.cache)
			if !slices.Equal(full.output, append(first.output, last.output...)) {
				t.Fatalf("cached decode differs: %v vs %v, %v", full.output, first.output, last.output)
			}
			for i, pair := range full.cache {
				if !slices.Equal(pair.Key.Data, last.cache[i].Key.Data) || !slices.Equal(pair.Value.Data, last.cache[i].Value.Data) {
					t.Fatalf("cache %d differs across chunking", i)
				}
			}
		})
	}
}
