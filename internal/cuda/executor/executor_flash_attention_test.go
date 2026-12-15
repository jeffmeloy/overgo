//go:build cudatest

package executor

import (
	"cmp"
	"context"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// flashAttentionTolerance bounds the tensor-core kernel's distance from the f32 reference: its queries, keys, values
// and probabilities are each split into an FP16 rounding and its remainder before their f32-accumulated products, which
// moves these outputs (values up to 0.63) by up to 4.84e-6 (the softcap case), where one FP16 rounding of each moved
// them by up to 1.74e-4.
const flashAttentionTolerance = 1e-5

// prefillAttentionTolerance bounds the f32 path's distance from the reference: its strided-batched SGEMM sums in
// another order.
const prefillAttentionTolerance = 5e-5

// TestExecutorFlashAttentionMatchesReference holds a prompt's dense attention on tensor cores to the reference across
// the head widths the kernel takes: plain and grouped heads (groups of 7 and 8, the 0.5B and 1B models' shapes), a past
// context, a causal window, a softcap, a logical key count below the cache's capacity, a key bias and two sequences.
// The graph reserves no score staging, and a replay reproduces every bit. The f32 path's rows hold the strided-batched
// SGEMM prefill to it as well, at head widths the tensor-core kernel does not take, every row at or above the SGEMM
// query floor and its graph requesting BLAS. A non-causal attention, an encoder's, keeps the f32 paths and the
// staging they read.
func TestExecutorFlashAttentionMatchesReference(t *testing.T) {
	cases := []struct {
		name                    string
		width                   uint64
		queryHeads, keyValHeads uint64
		queryTokens, pastTokens uint64
		capacity, sequences     uint64
		window                  uint32
		softcap                 float32
		causal, keyBias         bool
		// f32 runs the row on the f32 path, not tensor cores.
		f32 bool
	}{
		{name: "causal_mha_64", width: 64, queryHeads: 4, keyValHeads: 4, queryTokens: 96, causal: true},
		{name: "causal_group7_64", width: 64, queryHeads: 14, keyValHeads: 2, queryTokens: 100, causal: true},
		{name: "causal_group8_128", width: 128, queryHeads: 16, keyValHeads: 2, queryTokens: 70, causal: true},
		{name: "causal_gqa_256", width: 256, queryHeads: 8, keyValHeads: 2, queryTokens: 100, causal: true},
		{name: "causal_past_128", width: 128, queryHeads: 6, keyValHeads: 3, queryTokens: 64, pastTokens: 40, causal: true},
		{name: "causal_window_256", width: 256, queryHeads: 4, keyValHeads: 2, queryTokens: 100, window: 48, causal: true},
		{name: "causal_window_past_64", width: 64, queryHeads: 4, keyValHeads: 1, queryTokens: 40, pastTokens: 70, window: 32, causal: true},
		{name: "causal_softcap_128", width: 128, queryHeads: 4, keyValHeads: 4, queryTokens: 96, softcap: 50, causal: true},
		{name: "causal_capacity_256", width: 256, queryHeads: 4, keyValHeads: 2, queryTokens: 64, pastTokens: 40, capacity: 160, causal: true},
		{name: "causal_window_capacity_64", width: 64, queryHeads: 8, keyValHeads: 2, queryTokens: 48, pastTokens: 100, capacity: 256, window: 64, softcap: 30, causal: true},
		{name: "key_bias_128", width: 128, queryHeads: 12, keyValHeads: 12, queryTokens: 64, pastTokens: 448, keyBias: true, causal: true},
		{name: "sequences_128", width: 128, queryHeads: 4, keyValHeads: 2, queryTokens: 40, pastTokens: 30, sequences: 2, causal: true},
		{name: "f32_causal_mha_96", width: 96, queryHeads: 4, keyValHeads: 4, queryTokens: 96, causal: true, f32: true},
		{name: "f32_causal_gqa_96", width: 96, queryHeads: 4, keyValHeads: 2, queryTokens: 100, causal: true, f32: true},
		{name: "f32_causal_past_80", width: 80, queryHeads: 6, keyValHeads: 3, queryTokens: 64, pastTokens: 40, causal: true, f32: true},
		{name: "f32_causal_window_96", width: 96, queryHeads: 4, keyValHeads: 2, queryTokens: 100, window: 48, causal: true, f32: true},
		{name: "f32_causal_window_past_80", width: 80, queryHeads: 4, keyValHeads: 1, queryTokens: 40, pastTokens: 70, window: 32, causal: true, f32: true},
		{name: "f32_causal_softcap_96", width: 96, queryHeads: 4, keyValHeads: 4, queryTokens: 96, softcap: 50, causal: true, f32: true},
		{name: "f32_causal_capacity_96", width: 96, queryHeads: 4, keyValHeads: 2, queryTokens: 64, pastTokens: 40, capacity: 160, causal: true, f32: true},
		{name: "f32_causal_window_capacity_80", width: 80, queryHeads: 8, keyValHeads: 2, queryTokens: 48, pastTokens: 100, capacity: 256, window: 64, softcap: 30, causal: true, f32: true},
	}
	cuda := newFixtureExecutor(t)
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			logical := testCase.pastTokens + testCase.queryTokens
			capacity := cmp.Or(testCase.capacity, logical)
			shape := func(heads, tokens uint64) tensor.Shape {
				if testCase.sequences != 0 {
					return tensor.MustShape(testCase.width, heads, tokens, testCase.sequences)
				}
				return tensor.MustShape(testCase.width, heads, tokens)
			}
			query := builder.Input("q", dtype.F32, shape(testCase.queryHeads, testCase.queryTokens))
			feeds := map[*tensor.Tensor]reference.Value{query: patternedValue(query.Shape, 1, 0.11, 0)}
			var key, value *tensor.Tensor
			if testCase.capacity == 0 {
				key = builder.Input("k", dtype.F32, shape(testCase.keyValHeads, logical))
				value = builder.Input("v", dtype.F32, shape(testCase.keyValHeads, logical))
				feeds[key] = patternedValue(key.Shape, 2, 0.09, 0)
				feeds[value] = patternedValue(value.Shape, 3, 0.07, 0)
			} else {
				builder.SetCacheAppendPlan(tensor.CacheAppendPlan{
					CapacityTokens: uint32(capacity), ActiveTokens: uint32(testCase.pastTokens),
				})
				pastKey := builder.Input("past_k", dtype.F32, shape(testCase.keyValHeads, capacity))
				newKey := builder.Input("new_k", dtype.F32, shape(testCase.keyValHeads, testCase.queryTokens))
				pastValue := builder.Input("past_v", dtype.F32, shape(testCase.keyValHeads, capacity))
				newValue := builder.Input("new_v", dtype.F32, shape(testCase.keyValHeads, testCase.queryTokens))
				key = builder.AppendCache(pastKey, newKey, 2)
				value = builder.AppendCache(pastValue, newValue, 2)
				feeds[pastKey] = patternedValue(pastKey.Shape, 2, 0.09, 0)
				feeds[newKey] = patternedValue(newKey.Shape, 4, 0.09, 0)
				feeds[pastValue] = patternedValue(pastValue.Shape, 3, 0.07, 0)
				feeds[newValue] = patternedValue(newValue.Shape, 5, 0.07, 0)
			}
			options := tensor.AttentionOptions{Scale: 0.0883883, Causal: testCase.causal, Window: testCase.window, Softcap: testCase.softcap, TensorCores: !testCase.f32}
			if testCase.causal {
				options.QueryStart = uint32(testCase.pastTokens)
			}
			if testCase.keyBias {
				options.KeyBias = builder.Input("key_bias", dtype.F32, tensor.MustShape(logical))
				bias := make([]float32, logical)
				for index := logical / 3; index < logical; index++ {
					bias[index] = -3.402823466e38
				}
				feeds[options.KeyBias] = reference.Value{Shape: options.KeyBias.Shape, Data: bias}
			}
			attention := builder.AttentionWithOptions(query, key, value, options)
			testcheck.NoError(t, builder.Err())
			compiled := testcheck.Must(Compile(attention))(t)
			if testCase.f32 && !compiled.needBlas {
				t.Fatal("causal prefill attention did not request BLAS")
			}
			if !testCase.f32 && compiled.attentionScoreBytes != 0 {
				t.Fatalf("prompt attention on tensor cores reserved %d bytes of score staging", compiled.attentionScoreBytes)
			}
			want := testcheck.Must(reference.Execute([]*tensor.Tensor{attention}, feeds))(t)
			got := testcheck.Must(cuda.ExecuteCompiled(context.WithoutCancel(t.Context()), compiled, feeds, nil))(t)
			tolerance := prefillAttentionTolerance
			if !testCase.f32 {
				tolerance = flashAttentionTolerance
				replay := testcheck.Must(cuda.ExecuteCompiled(context.WithoutCancel(t.Context()), compiled, feeds, nil))(t)
				if worst, at := maxAbsDifference(t, replay[attention].Data, got[attention].Data); worst != 0 {
					t.Fatalf("replay max abs diff %.6g at=%d", worst, at)
				}
			}
			worst, at := maxAbsDifference(t, got[attention].Data, want[attention].Data)
			t.Logf("%s max_abs_diff=%.6g at=%d", testCase.name, worst, at)
			if worst > tolerance {
				t.Fatalf("max abs diff %.6g > %.6g", worst, tolerance)
			}
		})
	}
	builder := tensor.NewBuilder()
	query := builder.Input("q", dtype.F32, tensor.MustShape(128, 4, 96))
	key := builder.Input("k", dtype.F32, tensor.MustShape(128, 4, 96))
	value := builder.Input("v", dtype.F32, tensor.MustShape(128, 4, 96))
	encoder, err := Compile(builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.0883883}))
	if err != nil || encoder.attentionScoreBytes == 0 {
		t.Fatalf("an encoder's attention reserved no score staging (%v), so the tensor-core kernel read it", err)
	}
}

// TestProfiledAttentionKeepsOutputAndScope times a real attention kernel
// between two ordinary executions of the same compiled graph.
func TestProfiledAttentionKeepsOutputAndScope(t *testing.T) {
	cuda := newFixtureExecutor(t)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(64, 4, 96)
	query := builder.Input("q", dtype.F32, shape)
	key := builder.Input("k", dtype.F32, shape)
	value := builder.Input("v", dtype.F32, shape)
	attention := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.125, Causal: true})
	output := builder.Add(attention, query)
	testcheck.NoError(t, builder.Err())
	compiled := testcheck.Must(Compile(output))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(shape, 1, 0.11, 0),
		key:   patternedValue(shape, 2, 0.09, 0),
		value: patternedValue(shape, 3, 0.07, 0),
	}
	run := func(ctx context.Context) []float32 {
		return testcheck.Must(cuda.ExecuteCompiled(ctx, compiled, feeds, nil))(t)[output].Data
	}
	ctx := t.Context()
	before := run(ctx)
	var launches []processmeasure.Launch
	profiledCtx, stages := processmeasure.WithStages(ctx)
	stages.Launches = func(launch processmeasure.Launch) {
		launches = append(launches, launch)
	}
	during := run(profiledCtx)
	count := len(launches)
	after := run(ctx)
	if count == 0 || len(launches) != count {
		t.Fatalf("profile recorded %d launches, then %d after leaving the section", count, len(launches))
	}
	for _, got := range [][]float32{during, after} {
		if worst, at := maxAbsDifference(t, got, before); worst != 0 {
			t.Fatalf("profiling changed attention at %d by %g", at, worst)
		}
	}
	want := processmeasure.AttentionShape{Width: 64, QueryHeads: 4, KeyValueHeads: 4, QueryTokens: 96, KeyTokens: 96, Sequences: 1, Causal: true}
	var profiled, host, stream bool
	for _, launch := range launches {
		host = host || launch.Phase == processmeasure.LaunchPhaseHostGap
		stream = stream || launch.Phase == processmeasure.LaunchPhaseStreamGap
		if launch.Attention != nil && *launch.Attention == want && launch.Kernel != "" && launch.Phase == processmeasure.LaunchPhaseKernel && launch.Milliseconds > 0 {
			profiled = true
		}
	}
	if !profiled || !host || !stream {
		t.Fatalf("want timed attention of shape %+v and both host and stream gaps in %+v", want, launches)
	}
}

// TestProfiledLibraryCallsKeepTheirOperation checks the edges of the stream
// and three projections sharing one staged activation before attention.
func TestProfiledLibraryCallsKeepTheirOperation(t *testing.T) {
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	b := tensor.NewBuilder()
	shape := tensor.MustShape(128, 128)
	w := b.Input("w", dtype.F32, shape)
	x := b.Input("x", dtype.F32, shape)
	feeds := map[*tensor.Tensor]reference.Value{
		w: patternedValue(shape, 1, 0.01, 0),
		x: patternedValue(shape, 2, 0.01, 0),
	}
	held := map[*tensor.Tensor]driver.DevicePtr{}
	first := b.MulMat(w, x)
	project := func(name string) *tensor.Tensor {
		weight := b.Input(name, dtype.BF16, shape)
		raw := testcheck.Must(quant.Quantize(dtype.BF16, feeds[w].Data))(t)
		held[weight] = copyFixtureDeviceBytes(t, worker, raw)
		product := b.MulMatWithCompute(weight, first, tensor.MulMatComputeBF16TensorCore)
		return b.Reshape(product, 64, 2, 128)
	}
	a := b.AttentionWithOptions(project("q"), project("k"), project("v"), tensor.AttentionOptions{Scale: 0.125, Causal: true, NativeMath: true})
	attention := processmeasure.AttentionShape{Width: 64, QueryHeads: 2, KeyValueHeads: 2, QueryTokens: 128, KeyTokens: 128, Sequences: 1, Causal: true}
	last := b.MulMat(w, b.Reshape(a, 128, 128))
	testcheck.NoError(t, b.Err())
	for _, output := range []*tensor.Tensor{first, last} {
		run := func(ctx context.Context) []float32 {
			devices := held
			if output == first {
				devices = nil
			}
			return testcheck.Must(cuda.executeWithDeviceFeeds(ctx, []*tensor.Tensor{output}, feeds, devices))(t)[output].Data
		}
		before := run(t.Context())
		ctx, stages := processmeasure.WithStages(t.Context())
		var launches []processmeasure.Launch
		stages.Launches = func(l processmeasure.Launch) { launches = append(launches, l) }
		compare(t, run(ctx), before, accuracyExact)
		var calls []string
		var host, stream, timed int
		for _, l := range launches {
			switch l.Phase {
			case processmeasure.LaunchPhaseHostGap:
				host += l.Launches
			case processmeasure.LaunchPhaseStreamGap:
				stream += l.Launches
			default:
				timed += l.Launches
				if l.Phase == processmeasure.LaunchPhaseLibrary {
					bound := l.Part == tensor.OpMulMat.String() && l.Attention == nil
					if l.Kernel == "cublas_sgemm_strided" {
						bound = l.Part == tensor.OpAttention.String() && l.Attention != nil && *l.Attention == attention
					}
					if !bound || l.Milliseconds <= 0 || l.Launches != 1 {
						t.Fatalf("misattributed library call %+v", l)
					}
					calls = append(calls, l.Kernel)
				}
			}
		}
		want := []string{"cublas_sgemm"}
		if output == last {
			want = append(want, "cublas_gemm_ex", "cublas_gemm_ex", "cublas_gemm_ex", "cublas_sgemm_strided", "cublas_sgemm_strided", "cublas_sgemm")
		}
		if !slices.Equal(calls, want) || host != timed-1 || stream != host {
			t.Fatalf("got calls %v and %d host, %d stream gaps for %d launches, want %v and one gap per adjacent pair: %+v", calls, host, stream, timed, want, launches)
		}
	}
}

// TestProfiledFusedCrossAttentionKeepsBothBranches checks the two context
// lengths in a summed cross-attention, including the branch folded into Add.
func TestProfiledFusedCrossAttentionKeepsBothBranches(t *testing.T) {
	cuda := newFixtureExecutor(t)
	builder := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]reference.Value{}
	input := func(name string, tokens uint64) *tensor.Tensor {
		shape := tensor.MustShape(128, 2, tokens)
		node := builder.Input(name, dtype.F32, shape)
		feeds[node] = patternedValue(shape, len(feeds)+1, 0.1, 0)
		return node
	}
	query := input("q", 64)
	branch := func(name string, keys uint64) *tensor.Tensor {
		attention := builder.AttentionWithOptions(
			builder.BF16Round(query), builder.BF16Round(input("k"+name, keys)), builder.BF16Round(input("v"+name, keys)),
			tensor.AttentionOptions{Scale: 0.0883883, ScoresInRegisters: true})
		return builder.Reshape(attention, 256, 64)
	}
	output := builder.Add(branch("text", 48), branch("image", 32))
	testcheck.NoError(t, builder.Err())
	graph := testcheck.Must(Compile(output))(t)
	if f := graph.nodes[graph.orderIndexes[output]].fusion; f == nil || f.kind != compiledFusionBF16Attention || f.bf16Attention.addInput == nil {
		t.Fatal("the addition did not absorb a cross-attention")
	}
	run := func(ctx context.Context) []float32 {
		return testcheck.Must(cuda.ExecuteCompiled(ctx, graph, feeds, nil))(t)[output].Data
	}
	before := run(t.Context())
	ctx, stages := processmeasure.WithStages(t.Context())
	var launches []processmeasure.Launch
	stages.Launches = func(l processmeasure.Launch) { launches = append(launches, l) }
	during := run(ctx)
	if worst, at := maxAbsDifference(t, before, during); worst != 0 {
		t.Fatalf("profiling changed the sum at %d by %g", at, worst)
	}
	for _, keys := range []uint32{48, 32} {
		want := processmeasure.AttentionShape{QueryTokens: 64, KeyTokens: keys, QueryHeads: 2, KeyValueHeads: 2, Width: 128, Sequences: 1}
		packs, kernels := 0, 0
		for _, l := range launches {
			if l.Part != tensor.OpAttention.String() || l.Attention == nil || *l.Attention != want {
				continue
			}
			switch l.Phase {
			case processmeasure.LaunchPhasePreparation:
				packs += l.Launches
			case processmeasure.LaunchPhaseKernel:
				kernels += l.Launches
			}
		}
		if packs != 2 || kernels != 1 {
			t.Errorf("%+v: got %d preparation and %d attention launches, want two packs and one kernel", want, packs, kernels)
		}
	}
}
