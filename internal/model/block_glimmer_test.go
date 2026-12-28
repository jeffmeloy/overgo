package model

import (
	"math"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestMuseGlimmerProfileBuildsItsLayers(t *testing.T) {
	pin := testcheck.Must(lookupPinnedRecipe("muse-glimmer"))(t)
	root := layOutRecipe(t, t.TempDir(), "base", pin, readHeaders(t, "testdata/muse-glimmer_headers.json"), nil)
	bound := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
	file := testcheck.Must(gguf.Open(bound.Paths()[0]))(t)
	defer func() { testcheck.NoError(t, file.Close()) }()
	full := testcheck.Must(ReadSpec(file))(t)
	weights := testcheck.Must(ReadWeights(file, full))(t)
	trunk := testcheck.Must(CompileModelPlanWithProfile(full, weights, full.Profile()))(t)
	if file.Tensors[0].Dimensions != 4 || weights.TokenEmbedding.Dimensions != 2 || weights.OutputNorm.Dimensions != 1 {
		t.Fatal("expected an unchanged padded directory and logical matrix and vector ranks")
	}
	file.Tensors[0].Shape[3] = 2
	if _, err := ReadWeights(file, full); err == nil {
		t.Fatal("accepted a non-singleton fourth axis")
	}
	if full.OutputLogitMultiplier() != 0.19611613 || full.FinalLogitSoftcap != 20 || full.SlidingWindow != 2048 || full.RopeFrequencySWA != 500000 {
		t.Fatalf("header multiplier %g cap %g window %d base %g", full.OutputLogitMultiplier(), full.FinalLogitSoftcap, full.SlidingWindow, full.RopeFrequencySWA)
	}
	for i := range full.BlockCount {
		layer := testcheck.Must(trunk.LayerProgram(i))(t)
		heads, width, window := layer.AttentionCells()
		if !layer.HoldsAttentionCells() || heads != 2 || width != 128 || (window == 2048) != (i%4 != 3) {
			t.Fatalf("layer %d cells admitted=%t KV=%d width=%d window=%d", i, layer.HoldsAttentionCells(), heads, width, window)
		}
		if full.UsesRoPE(i) != (i%4 != 3) || full.IsSlidingLayer(i) != (i%4 != 3) {
			t.Fatalf("wrong schedule at %d", i)
		}
	}

	// Exercise the default period too. Two adjacent pairs carry the two KV groups.
	spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: archMetadata("muse-glimmer",
		".block_count", 5, ".context_length", 3, ".embedding_length", 4, ".feed_forward_length", 2, ".vocab_size", 8,
		".attention.head_count", 32, ".attention.head_count_kv", 2, ".attention.key_length", 2, ".attention.value_length", 2,
		".attention.layer_norm_rms_epsilon", 1e-5, ".rope.freq_base", 500000.0, ".attention.sliding_window", 2, ".logit_scale", 0.5,
	)}))(t)
	plan := testcheck.Must(CompileModelPlanWithProfile(spec, Weights{Layers: make([]LayerWeights, spec.BlockCount)}, spec.Profile()))(t)
	if !plan.Normalization().EmbeddingRMS || spec.OutputLogitMultiplier() != 0.5 {
		t.Fatal("lost embedding normalization or logit scale")
	}
	rows := []float32{1, -2, 3, 4, -3, 1, 2, -1, 2, 3, -1, 1}
	for i := range spec.BlockCount {
		b := tensor.NewBuilder()
		feeds := map[*tensor.Tensor]reference.Value{}
		input := fedInput(b, feeds)
		x := input("input", reference.Value{Shape: tensor.MustShape(4, 3), Data: rows})
		if i == 0 {
			x = b.RMSNorm(x, spec.RMSNormEpsilon)
		}
		program := testcheck.Must(plan.LayerProgram(i))(t)
		result := testcheck.Must(program.Build(CachedBlockContext{Builder: b, Input: x, Layer: i, Positions: []uint32{0, 1, 2}}, glimmerWeights(b, feeds)))(t)
		values := testcheck.Must(reference.Execute([]*tensor.Tensor{result.Output}, feeds))(t)
		got := values[result.Output].Data
		want := glimmerLayer(rows, i == 0, i != 3)
		// Per layer from identical boundary values. Five four-wide RMS norms
		// (2n+6 operations), two two-wide Q/K norms, two rotations (two
		// trig evaluations and six arithmetic ops each), three scores and
		// softmax reductions (12 each), two sigmoid paths (six each),
		// eight one-term projections and two residual adds. Each normalized
		// four-vector has max norm 2, plus the two normalized residuals.
		const ops = 5*14 + 2*10 + 2*8 + 3*12 + 2*6 + 8 + 2
		limit := checked.MixedRoundingBound(ops, ops, 6)
		for j, v := range got {
			if !(math.Abs(float64(v)-want[j]) <= limit) {
				t.Fatalf("layer %d component %d got %g want %g bound %g", i, j, v, want[j], limit)
			}
		}
		rows = got
	}
}

// One nonzero per projection row. Read the last query of the first
// group and the first of the next to catch a misplaced GQA boundary.
func glimmerWeights(b *tensor.Builder, feeds map[*tensor.Tensor]reference.Value) LayerGraphWeights {
	in := fedInput(b, feeds)
	vec := func(name string, data ...float32) *tensor.Tensor {
		return in(name, reference.Value{Shape: tensor.MustShape(uint64(len(data))), Data: data})
	}
	project := func(name string, width, outputs int, scale float32, col func(int) int) *tensor.Tensor {
		data := make([]float32, width*outputs)
		for i := range outputs {
			data[i*width+col(i)] = scale
		}
		return in(name, reference.Value{Shape: tensor.MustShape(uint64(width), uint64(outputs)), Data: data})
	}
	same := func(i int) int { return i }
	pair := func(i int) int { return 2*(i/32) + i%2 }
	return LayerGraphWeights{
		AttentionNorm: vec("pre", 1, 1, 1, 1), AttentionQNorm: vec("qnorm", 0.5, 1), AttentionKNorm: vec("knorm", 1, 0.75),
		AttentionQ: project("q", 4, 64, 1, pair), AttentionK: project("k", 4, 4, 1, same), AttentionV: project("v", 4, 4, 1, same),
		AttentionOutputGate: project("gate", 4, 64, 1, pair),
		AttentionOutput:     project("out", 64, 4, 1.0/8192, func(i int) int { return i + 30 }),
		AttentionPostNorm:   vec("post", 1, 1, 1, 1), FeedForwardNorm: vec("ffn", 1, 1, 1, 1),
		FeedForwardGate: project("fg", 4, 2, 1, same), FeedForwardUp: project("up", 4, 2, 1, func(i int) int { return i + 2 }),
		FeedForwardDown: project("down", 2, 4, 1.0/8192, func(i int) int { return i % 2 }), FeedForwardPostNorm: vec("ffpost", 1, 1, 1, 1),
	}
}

// Scalar equations from muse-glimmer.cpp. Small output projections make
// both post-norm epsilons observable on the residual stream.
func glimmerLayer(rows []float32, first, local bool) []float64 {
	rms := func(x []float64, eps float64) []float64 {
		var sum float64
		for _, v := range x {
			sum += v * v
		}
		y := make([]float64, len(x))
		for i, v := range x {
			y[i] = v / math.Sqrt(sum/float64(len(x))+eps)
		}
		return y
	}
	head := func(x []float64, pos int, q bool) (float64, float64) {
		v := rms(x, 1e-5)
		if q {
			v[0] *= 0.5
		} else {
			v[1] *= 0.75
		}
		if !local {
			return v[0], v[1]
		}
		s, c := math.Sincos(float64(pos))
		return c*v[0] - s*v[1], s*v[0] + c*v[1]
	}
	var normalized [][]float64
	var result []float64
	for token := range len(rows) / 4 {
		var residual []float64
		for _, v := range rows[4*token : 4*token+4] {
			residual = append(residual, float64(v))
		}
		if first {
			residual = rms(residual, 1e-5)
		}
		x := rms(residual, 1e-5)
		normalized = append(normalized, x)
		out := make([]float64, 4)
		for j := range out {
			start := j - j%2
			a, b := head(x[start:start+2], token, true)
			var total, weighted float64
			for k, y := range normalized {
				if local && token-k >= 2 {
					continue
				}
				c, d := head(y[start:start+2], k, false)
				w := math.Exp((a*c + b*d) / math.Sqrt2)
				total += w
				weighted += w * y[j]
			}
			out[j] = weighted / total / (1 + math.Exp(-x[j])) / 8192
		}
		for j, v := range rms(out, 1e-8) {
			residual[j] += v
		}
		ff := rms(residual, 1e-5)
		for j := range out {
			k := j % 2
			out[j] = ff[k] / (1 + math.Exp(-ff[k])) * ff[k+2] / 8192
		}
		for j, v := range rms(out, 1e-8) {
			result = append(result, residual[j]+v)
		}
	}
	return result
}
