//go:build cudatest

package executor

import (
	"cmp"
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"overgo/internal/cuda/device"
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
// query floor and its graph requesting BLAS. Bidirectional heads read every key on tensor cores only by opt-in. The
// routed rows hold the routed attention (tensor.RoutedAttention), the same kernel reading the key tiles a query block
// routes and a term a pooled key block, to its definition: with and without sinks, whole blocks and a ragged last one,
// and over heads the graph rounds to BF16 first, which a dense attention would take fused and a routed one must not.
// On these inputs the definition moves by 1e-2 or more for a threshold 0.3 spreads either way, a sink dropped or every
// key read, a thousand tolerances. The int8 row routes the int8 attention (tensor.AttentionAttributes.Int8) on the
// ragged row's heads and routing and holds it to the routed definition by the RMS of its difference, within a dense
// int8 attention's on the same heads from the dense definition. A routed attention's int8 terms are some of the dense
// one's and its pooled terms are F32, so it is no noisier: 1.12e-3 within 1.36e-3, and between 0.98e-3 and 1.18e-3 for
// thresholds from 0.5 to 1000 spreads, with the sinks and without. Their largest differences, 5.3e-3 and 4.6e-3, are a
// few BF16 steps of single outputs in other rows, where the RMS weighs every row. By that measure the routed definition
// moves by 1.0e-2 and 8.7e-3 for a threshold 0.3 spreads either way, 7.7e-3 for either sink dropped and 4.1e-2 for
// every key read, five bars or more.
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
		f32    bool
		routed tensor.RoutedAttention
		// rounded rounds the heads to BF16 in the graph.
		rounded bool
		// int8 runs the row in the int8 attention, beside a dense one on the same heads that gives its bar.
		int8 bool
	}{
		{name: "noncausal_mha_64", width: 64, queryHeads: 4, keyValHeads: 4, queryTokens: 69},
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
		{name: "routed_sinks_ragged_128", width: 128, queryHeads: 2, keyValHeads: 2, queryTokens: 1288,
			routed: tensor.RoutedAttention{Tau: 1.3, SinkKeyBlocks: 1, SinkQueryBlocks: [2]uint32{1, 2}}},
		{name: "routed_rounded_128", width: 128, queryHeads: 3, keyValHeads: 3, queryTokens: 1024, routed: tensor.RoutedAttention{Tau: 1}, rounded: true},
		{name: "int8_routed_sinks_ragged_128", width: 128, queryHeads: 2, keyValHeads: 2, queryTokens: 1288,
			routed: tensor.RoutedAttention{Tau: 1.3, SinkKeyBlocks: 1, SinkQueryBlocks: [2]uint32{1, 2}}, int8: true},
		{name: "f32_causal_mha_96", width: 96, queryHeads: 4, keyValHeads: 4, queryTokens: 96, causal: true, f32: true},
		{name: "f32_causal_gqa_96", width: 96, queryHeads: 4, keyValHeads: 2, queryTokens: 100, causal: true, f32: true},
		{name: "f32_media_suffix", width: 256, queryHeads: 4, keyValHeads: 1, queryTokens: 11, pastTokens: 285, capacity: 512, window: 128, causal: true, f32: true},
		{name: "f32_long_media_suffix", width: 512, queryHeads: 4, keyValHeads: 1, queryTokens: 17, pastTokens: 2067, causal: true, f32: true},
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
			options := tensor.AttentionOptions{Scale: 0.0883883, Causal: testCase.causal, Window: testCase.window, Softcap: testCase.softcap,
				Routed: testCase.routed, Int8: testCase.int8}
			routed := testCase.routed != (tensor.RoutedAttention{})
			if testCase.causal {
				options.QueryStart = uint32(testCase.pastTokens)
				options.TensorCores = !testCase.f32
			} else {
				options.Scale = 0.125
				options.NonCausalFlash = !testCase.f32 && !routed
			}
			if testCase.keyBias {
				options.KeyBias = floatInput(builder, "key_bias", logical)
				bias := make([]float32, logical)
				for index := logical / 3; index < logical; index++ {
					bias[index] = -3.402823466e38
				}
				feeds[options.KeyBias] = reference.Value{Shape: options.KeyBias.Shape, Data: bias}
			}
			if testCase.rounded {
				query, key, value = builder.BF16RoundNative(query), builder.BF16RoundNative(key), builder.BF16RoundNative(value)
			}
			attention := builder.AttentionWithOptions(query, key, value, options)
			outputs := []*tensor.Tensor{attention}
			if testCase.int8 {
				dense := options
				dense.Routed = tensor.RoutedAttention{}
				outputs = append(outputs, builder.AttentionWithOptions(query, key, value, dense))
			}
			testcheck.NoError(t, builder.Err())
			compiled := testcheck.Must(Compile(outputs...))(t)
			if testCase.f32 && !compiled.needBlas {
				t.Fatal("causal prefill attention did not request BLAS")
			}
			if !testCase.f32 && (compiled.attentionScoreBytes != 0) != routed {
				t.Fatalf("attention on tensor cores reserved %d bytes of score staging; only a routed one keeps its key blocks there", compiled.attentionScoreBytes)
			}
			want := testcheck.Must(reference.Execute(outputs, feeds))(t)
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
			if testCase.int8 {
				// The int8 kernel writes BF16 values, where the routed F32 kernel would not.
				if index := slices.IndexFunc(got[attention].Data, notBF16); index >= 0 {
					t.Fatalf("output element %d holds %v, no BF16 value", index, got[attention].Data[index])
				}
				// noise is the RMS of an output's difference from its definition.
				noise := func(output *tensor.Tensor) float64 {
					squares := 0.0
					for index, value := range got[output].Data {
						squares += math.Pow(float64(value)-float64(want[output].Data[index]), 2)
					}
					return math.Sqrt(squares / float64(len(got[output].Data)))
				}
				distance, bar := noise(attention), noise(outputs[1])
				t.Logf("%s RMS difference %.6g, the dense int8 attention's %.6g", testCase.name, distance, bar)
				if !(distance <= bar) {
					t.Fatalf("RMS difference %.6g > the dense int8 attention's %.6g", distance, bar)
				}
				return
			}
			if worst > tolerance {
				t.Fatalf("max abs diff %.6g > %.6g", worst, tolerance)
			}
		})
	}
	builder := tensor.NewBuilder()
	query := floatInput(builder, "q", 128, 4, 96)
	key := floatInput(builder, "k", 128, 4, 96)
	value := floatInput(builder, "v", 128, 4, 96)
	encoder, err := Compile(builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.0883883}))
	if err != nil || encoder.attentionScoreBytes == 0 {
		t.Fatalf("an encoder's attention reserved no score staging (%v), so the tensor-core kernel read it", err)
	}
}

// requireWindowRead checks the windowed cases below. Their small multiples
// of 1/16 give exact QK dots and power-of-two scales. Charge each visible
// key for exponentiation and rescaling, two value products (high and
// residual on tensor cores) and the probability and weighted sums. The
// normalized sum of absolute terms is bounded by the largest absolute V.
func requireWindowRead(t *testing.T, node *tensor.Tensor, values, got, want []float32) {
	t.Helper()
	window := int(node.Attrs.(tensor.AttentionAttributes).Window)
	magnitude := max(slices.Max(values), -slices.Min(values))
	// The final reciprocal and product round on device, as does the
	// reference's output store after its two wide reductions.
	testcheck.RequireRounded(t, "windowed attention", got, want, 6*window+3, 2*window+1, float64(magnitude))
}

// TestAttentionTileChoiceByGeometry checks the launched entry and its
// result on partial panels. The data fit exactly in both cache types.
func TestAttentionTileChoiceByGeometry(t *testing.T) {
	cuda := newFixtureExecutor(t)
	for _, tc := range []struct {
		width        uint64
		full, narrow kernelFunctionID
	}{
		{64, kernelAttentionFlash64F32, kernelAttentionFlash64Bf16CacheF32},
		{128, kernelAttentionFlash128F32, kernelAttentionFlash128Bf16CacheF32},
		{256, kernelAttentionFlash256F32, kernelAttentionFlash256Bf16CacheF32},
	} {
		var full []float32
		for _, storage := range []dtype.Type{dtype.F32, dtype.BF16} {
			b := tensor.NewBuilder()
			q := floatInput(b, "q", tc.width, 4, 33)
			k := b.Input("k", storage, tensor.MustShape(tc.width, 2, 65))
			v := b.Input("v", storage, k.Shape)
			node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{
				Scale: 0.0625, Causal: true, QueryStart: 32, Window: 31, TensorCores: true,
			})
			testcheck.NoError(t, b.Err())
			graph := testcheck.Must(Compile(node))(t)
			feeds := map[*tensor.Tensor]reference.Value{q: patternedValue(q.Shape, 1, 0.0625, 0)}
			inputs := graph.NewDeviceInputs()
			want := tc.full
			for i, cache := range []*tensor.Tensor{k, v} {
				values := patternedValue(cache.Shape, i+2, 0.0625, 0)
				if storage == dtype.F32 {
					feeds[cache] = values
					continue
				}
				want = tc.narrow
				data := testcheck.Must(quant.Quantize(storage, values.Data))(t)
				testcheck.NoError(t, inputs.Set(cache, copyFixtureDeviceBytes(t, cuda.worker, data)))
			}
			ctx, stages := processmeasure.WithStages(t.Context())
			var calls []string
			stages.Launches = func(l processmeasure.Launch) {
				if l.Attention != nil && l.Phase == processmeasure.LaunchPhaseKernel {
					calls = append(calls, l.Kernel)
				}
			}
			got := testcheck.Must(cuda.ExecuteCompiled(ctx, graph, feeds, inputs))(t)[node].Data
			if !slices.Equal(calls, []string{kernelFunctionNames[want]}) || graph.attentionScoreBytes != 0 {
				t.Fatalf("width %d cache %v: launches %v, reserved %d bytes", tc.width, storage, calls, graph.attentionScoreBytes)
			}
			if storage == dtype.F32 {
				full = got
				oracle := testcheck.Must(reference.Execute([]*tensor.Tensor{node}, feeds))(t)
				requireWindowRead(t, node, feeds[v].Data, full, oracle[node].Data)
			} else {
				compareBits(t, got, full)
			}
		}
	}
}

// TestAttentionChoiceReplay moves an already bound suffix into the middle
// of a cache and back. Only suffixes can replay the captured decode kernel.
func TestAttentionChoiceReplay(t *testing.T) {
	cuda := newFixtureExecutor(t)
	b := tensor.NewBuilder()
	q := floatInput(b, "q", 64, 4, 2)
	k := floatInput(b, "k", 64, 1, 1024)
	v := b.Input("v", dtype.F32, k.Shape)
	node := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 0.125, Causal: true, QueryStart: 1022, Window: 61})
	testcheck.NoError(t, b.Err())
	graph := testcheck.Must(Compile(node))(t)
	inputs := graph.NewDeviceInputs()
	feeds := make(map[*tensor.Tensor]reference.Value)
	for i, input := range []*tensor.Tensor{q, k, v} {
		data := patternedValue(input.Shape, i+1, 0.0625, 0)
		feeds[input] = data
		testcheck.NoError(t, inputs.Set(input, copyFixtureDeviceBytes(t, cuda.worker, driver.Bytes(data.Data))))
	}
	live := node.Attrs.(tensor.AttentionAttributes)
	override := graph.NewRuntimeAttributes()
	testcheck.NoError(t, override.Set(node, &live))
	for _, step := range []struct{ start, keys uint32 }{{1022, 1024}, {510, 512}, {383, 512}, {510, 512}, {1022, 1024}} {
		live.QueryStart, live.KeyValueTokens = step.start, step.keys
		oracle := *node
		oracle.Attrs = live
		want := testcheck.Must(reference.Execute([]*tensor.Tensor{&oracle}, feeds))(t)
		before := testcheck.Must(cuda.worker.ExecutionStats())(t)
		out := testcheck.Must(cuda.ExecuteRetainedCompiled(t.Context(), graph, nil, inputs, nil, override))(t)
		got, err := out.CopyToHost(t.Context(), node)
		testcheck.NoError(t, out.Release())
		testcheck.NoError(t, err)
		after := testcheck.Must(cuda.worker.ExecutionStats())(t)
		if launches := after.GraphLaunches - before.GraphLaunches; (launches == 1) != (step.start+2 == step.keys) || launches > 1 {
			t.Fatalf("query %d of %d: %d graph launches", step.start, step.keys, launches)
		}
		requireWindowRead(t, &oracle, feeds[v].Data, got.Data, want[&oracle].Data)
	}
	live.KeyValueTokens++
	if out, err := cuda.ExecuteRetainedCompiled(t.Context(), graph, nil, inputs, nil, override); err == nil {
		testcheck.NoError(t, out.Release())
		t.Fatal("a changed key count past capacity reached replay")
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
	if f := graph.nodes[graph.orderIndexes[output]].fusion; f == nil || f.kind != compiledFusionBF16Attention || f.bf16Attention().addInput == nil {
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

// TestKreaGuidanceTile splits the text and image queries at a partial
// tile and at both image extents, keeping the full key sequence.
func TestKreaGuidanceTile(t *testing.T) {
	cuda := newFixtureExecutor(t)
	for _, shape := range [][2]uint32{{3, 65}, {512, 4096}, {512, 16384}} {
		checkGuidanceSplit(t, cuda, shape[0], shape[1], 4, 1)
	}
}

// TestKreaGuidanceByGeometry checks the full grouped layout and a padded
// text boundary on a rectangular grid. No score matrix is materialized.
func TestKreaGuidanceByGeometry(t *testing.T) {
	cuda := newFixtureExecutor(t)
	checkGuidanceSplit(t, cuda, 512, 64*64, 48, 12)
	checkGuidanceSplit(t, cuda, 257, 64*36, 48, 12)
}

func checkGuidanceSplit(t *testing.T, cuda *Executor, text, image, heads, kvHeads uint32) {
	const width = 128
	rowBytes := width * heads * 4
	t.Run(fmt.Sprintf("text%d/image%d/heads%d/kv%d", text, image, heads, kvHeads), func(t *testing.T) {
		rows := text + image
		d := newStrataDevice(t, cuda)
		defer d.release(t)
		draws := rand.New(rand.NewPCG(uint64(text), uint64(image)))
		q := normalDraws(draws, uint64(2*rows*heads*width))
		copy(q[(rows+text)*heads*width:], q[text*heads*width:rows*heads*width])
		query := d.upload(t, driver.Bytes(q))
		pack := func() driver.DevicePtr {
			x := make([]uint16, 2*rows*kvHeads*width)
			for i := range x {
				x[i] = dtype.Float32ToBF16(float32(draws.NormFloat64()))
			}
			copy(x[(rows+text)*kvHeads*width:], x[text*kvHeads*width:rows*kvHeads*width])
			return d.upload(t, driver.Bytes(x))
		}
		key, value := pack(), pack()
		biases := make([]float32, 2*rows)
		biases[text-1], biases[rows+text-2] = -1e9, -1e9
		bias := d.upload(t, driver.Bytes(biases))
		joint := d.zeros(t, int(2*rows*rowBytes))
		prompts := d.zeros(t, int(2*text*rowBytes))
		images := d.zeros(t, int(2*image*rowBytes))
		call := func(s *device.State, fn boundKernel, branch, start, n uint32, target driver.DevicePtr) error {
			qp := query + driver.DevicePtr((branch*rows+start)*rowBytes)
			off := driver.DevicePtr(branch * rows * kvHeads * width * 2)
			k, v, bp := key+off, value+off, bias+driver.DevicePtr(branch*rows*4)
			out := target + driver.DevicePtr(branch*n*rowBytes)
			h, kv, w, batch := heads, kvHeads, uint32(width), uint32(1)
			scale := float32(1 / math.Sqrt(width))
			grid := driver.Dim3{X: (n + attentionBF16EstablishedRows - 1) / attentionBF16EstablishedRows, Y: h, Z: 1}
			return launchGridSharedABI(s, fn, grid, driver.Dim3{X: attentionBF16Threads, Y: 1, Z: 1}, attentionBF16EstablishedShared,
				&qp, &k, &v, &bp, &out, &h, &kv, &n, &rows, &batch, &w, &scale)
		}
		var hashes [2][sha256.Size]byte
		run := func(split bool) {
			d.run(t, func(s *device.State, f functionSet) error {
				fn := f[kernelAttentionTiledBf16F32]
				for index := range hashes {
					branch := uint32(index)
					n, target := rows, joint
					if split {
						n, target = text, prompts
					}
					if err := call(s, fn, branch, 0, n, target); err != nil {
						return err
					}
				}
				if split {
					for index := range hashes {
						branch := uint32(index)
						if err := call(s, fn, branch, text, image, images); err != nil {
							return err
						}
					}
				}
				return nil
			})
		}
		for _, split := range []bool{false, true, true, false} {
			start := time.Now()
			run(split)
			t.Logf("split %t, resident reads %s", split, time.Since(start))
		}
		for index := range hashes {
			branch := uint32(index)
			want := d.read(t, joint+driver.DevicePtr(branch*rows*rowBytes), int(rows*rowBytes))
			first := d.read(t, prompts+driver.DevicePtr(branch*text*rowBytes), int(text*rowBytes))
			last := d.read(t, images+driver.DevicePtr(branch*image*rowBytes), int(image*rowBytes))
			if !slices.Equal(first, want[:text*rowBytes]) || !slices.Equal(last, want[text*rowBytes:]) {
				t.Fatalf("branch %d changed at the image boundary", branch)
			}
			hashes[branch] = sha256.Sum256(last)
		}
		if hashes[0] == hashes[1] {
			t.Fatal("image outputs ignored the changed text")
		}
	})
}
