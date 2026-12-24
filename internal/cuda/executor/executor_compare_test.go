package executor

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// Execute evaluates outputs and returns host copies of those tensors.
func (e *Executor) Execute(
	ctx context.Context,
	outputs []*tensor.Tensor,
	feeds map[*tensor.Tensor]reference.Value,
) (map[*tensor.Tensor]reference.Value, error) {
	program, err := tensor.CompileProgram(outputs...)
	if err != nil {
		return nil, err
	}
	return e.ExecuteProgram(ctx, program, feeds)
}

// ExecuteProgram evaluates one validated neutral tensor program on CUDA.
func (e *Executor) ExecuteProgram(
	ctx context.Context,
	program tensor.Program,
	feeds map[*tensor.Tensor]reference.Value,
) (map[*tensor.Tensor]reference.Value, error) {
	compiled, err := CompileProgram(program)
	if err != nil {
		return nil, err
	}
	return e.ExecuteCompiled(ctx, compiled, feeds, nil)
}

type compiledLayerOptions struct {
	Context model.CachedBlockContext
	Spec    model.Spec
	Weights model.LayerGraphWeights
}

func buildCompiledLayer(options compiledLayerOptions) (model.DenseBlockResult, error) {
	program, err := compileFixtureLayerProgram(options.Spec, options.Context.Layer, options.Context.Recurrent)
	if err != nil {
		return model.DenseBlockResult{}, err
	}
	context := options.Context
	context.Layer, context.Recurrent = program.Layer().Layer, program.Layer().Recurrent
	return program.Build(context, options.Weights)
}

func compileFixtureModelPlan(spec model.Spec, weights model.Weights) (model.ModelPlan, error) {
	profile, ok := model.LookupArchitecture(spec.Architecture)
	if !ok {
		return model.ModelPlan{}, &model.UnsupportedArchitectureError{Architecture: spec.Architecture}
	}
	return model.CompileModelPlanWithProfile(spec, weights, profile)
}

func compileFixtureLayerProgram(
	spec model.Spec,
	layer uint32,
	recurrent bool,
) (model.CompiledLayerProgram, error) {
	if spec.BlockCount <= layer {
		spec.BlockCount = layer + 1
	}
	spec.RecurrentLayers = make([]bool, spec.BlockCount)
	spec.RecurrentLayers[layer] = recurrent
	layers := make([]model.LayerWeights, spec.BlockCount)
	if int(layer) < len(layers) {
		layers[layer].Recurrent = recurrent
	}
	plan, err := compileFixtureModelPlan(spec, model.Weights{Layers: layers})
	if err != nil {
		return model.CompiledLayerProgram{}, err
	}
	return plan.LayerProgram(layer)
}

const cudaFixtureDevice = 0

const (
	accuracyExact       = 0
	accuracyFP32Tight   = 1e-6
	accuracyFP32        = 5e-6
	accuracyProjection  = 1e-5
	accuracySparse      = 2e-4
	accuracyMLA         = 3e-4
	accuracyState       = 5e-5
	accuracyStateLoose  = 7e-5
	accuracyQuantKernel = 1e-4
	accuracyModel       = 5e-4
	accuracyAttention   = 6e-4
	accuracyRecurrent   = 8e-4
	accuracyModelLoose  = 2e-3
	accuracyElementwise = 2e-5
	accuracyQuantized   = 1e-2
	// accuracyHalfStaged bounds the f16-staged quantized prefill against
	// the F32 reference: both operands round to eleven significant bits
	// and the products accumulate in F32; measured 3.1e-3 at worst on
	// Q8_0 and Q6_K weights of order one over a 512-long inner dimension.
	accuracyHalfStaged = 5e-3
)

type graphOutputCheck struct {
	output    *tensor.Tensor
	tolerance float64
	bitExact  bool
}

type residentProjectionCase struct {
	name       string
	rightRows  uint64
	selectTopK bool
	tolerance  float64
}

var residentProjectionCases = [...]residentProjectionCase{
	{name: "decode", rightRows: 1, tolerance: accuracyQuantized},
	{name: "prefill", rightRows: 3, tolerance: accuracyQuantized},
	// Twelve columns exceed every decode span (native 2-byte and fp8
	// weights, q8 input spans) so the staged and chunked paths stay covered.
	{name: "prefill-staged", rightRows: 12, tolerance: accuracyQuantized},
	{name: "greedy", rightRows: 1, selectTopK: true, tolerance: accuracyExact},
}

type cudaReferenceFixture struct {
	t       *testing.T
	builder *tensor.Builder
	feeds   map[*tensor.Tensor]reference.Value
	seed    int
}

func newCUDAReferenceFixture(t *testing.T, seed int) *cudaReferenceFixture {
	t.Helper()
	return &cudaReferenceFixture{
		t: t, builder: tensor.NewBuilder(), feeds: make(map[*tensor.Tensor]reference.Value), seed: seed,
	}
}

func (f *cudaReferenceFixture) input(
	name string,
	shape tensor.Shape,
	scale, offset float32,
) *tensor.Tensor {
	item := f.builder.Input(name, dtype.F32, shape)
	f.feeds[item] = patternedValue(shape, f.seed, scale, offset)
	f.seed += 2
	return item
}

func (f *cudaReferenceFixture) nextInput(
	prefix string,
	shape tensor.Shape,
	scale, offset float32,
) *tensor.Tensor {
	return f.input(fmt.Sprintf("%s_%d", prefix, f.seed), shape, scale, offset)
}

func (f *cudaReferenceFixture) modelPlan(spec model.Spec) model.ModelPlan {
	f.t.Helper()
	plan, err := compileFixtureModelPlan(spec, model.Weights{})
	if err != nil {
		f.t.Fatal(err)
	}
	return plan
}

func (f *cudaReferenceFixture) requireMatch(outputs []*tensor.Tensor, tolerance float64) {
	f.t.Helper()
	checkCUDAGraph(f.t, f.feeds, uniformGraphChecks(outputs, tolerance)...)
}

func newFixtureExecutor(t testing.TB) *Executor {
	t.Helper()
	executor := testcheck.Must(New(cudaFixtureDevice))(t)
	fixtureCleanup(t, "close CUDA fixture executor", executor.Close)
	return executor
}

func newFixtureWorker(t testing.TB) *device.Worker {
	t.Helper()
	worker := testcheck.Must(device.New(cudaFixtureDevice))(t)
	fixtureCleanup(t, "close CUDA fixture worker", worker.Close)
	return worker
}

func newFixtureExecutorWithWorker(t testing.TB, worker *device.Worker) *Executor {
	t.Helper()
	executor := testcheck.Must(NewWithWorker(worker))(t)
	fixtureCleanup(t, "close CUDA fixture executor", executor.Close)
	return executor
}

func fixtureCleanup(t testing.TB, operation string, cleanup func() error) {
	t.Helper()
	t.Cleanup(func() {
		if err := cleanup(); err != nil {
			t.Errorf("%s: %v", operation, err)
		}
	})
}

func copyFixtureDeviceBytes(
	t testing.TB,
	worker *device.Worker,
	data []byte,
) driver.DevicePtr {
	t.Helper()
	var pointer driver.DevicePtr
	err := worker.Do(context.Background(), func(state *device.State) error {
		var allocateErr error
		pointer, allocateErr = state.Driver.MemAlloc(uint64(len(data)))
		if allocateErr != nil {
			return allocateErr
		}
		if copyErr := state.Driver.MemcpyHtoD(pointer, data); copyErr != nil {
			freeErr := state.Driver.MemFree(pointer)
			pointer = 0
			return errors.Join(copyErr, freeErr)
		}
		return nil
	})
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release CUDA fixture buffer", func() error {
		return worker.Do(context.Background(), func(state *device.State) error {
			return state.Driver.MemFree(pointer)
		})
	})
	return pointer
}

func checkResidentMulMat(
	t *testing.T,
	dataType dtype.Type,
	leftShape tensor.Shape,
	storage []byte,
	dequantized []float32,
) {
	t.Helper()
	const (
		rightSeed   = 7
		rightScale  = 0.05
		rightOffset = 0.02
		topKCount   = 1
	)
	for _, testCase := range residentProjectionCases {
		t.Run(testCase.name, func(t *testing.T) {
			rightShape := tensor.MustShape(leftShape.Slice()[0], testCase.rightRows)
			rightValue := patternedValue(rightShape, rightSeed, rightScale, rightOffset)
			checkResidentBinaryGraph(
				t, dataType, leftShape, storage, dequantized, rightValue,
				func(builder *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
					output := builder.MulMat(left, right)
					if testCase.selectTopK {
						return builder.TopK(output, topKCount)
					}
					return output
				},
				testCase.tolerance,
			)
		})
	}
}

func checkResidentBinaryGraph(
	t *testing.T,
	dataType dtype.Type,
	leftShape tensor.Shape,
	storage []byte,
	dequantized []float32,
	rightValue reference.Value,
	build func(*tensor.Builder, *tensor.Tensor, *tensor.Tensor) *tensor.Tensor,
	tolerance float64,
) {
	t.Helper()
	checkResidentBinaryGraphWithPolicy(t, dataType, leftShape, storage, dequantized, rightValue, build, tolerance, nil)
}

// checkResidentBinaryGraphWithPolicy is checkResidentBinaryGraph with a
// hook that configures the CUDA builder before any node exists (a
// mul_mat compute policy, for one).
func checkResidentBinaryGraphWithPolicy(
	t *testing.T,
	dataType dtype.Type,
	leftShape tensor.Shape,
	storage []byte,
	dequantized []float32,
	rightValue reference.Value,
	build func(*tensor.Builder, *tensor.Tensor, *tensor.Tensor) *tensor.Tensor,
	tolerance float64,
	configure func(*tensor.Builder),
) {
	t.Helper()
	referenceBuilder := tensor.NewBuilder()
	referenceLeft := referenceBuilder.Input("left", dtype.F32, leftShape)
	referenceRight := referenceBuilder.Input("right", dtype.F32, rightValue.Shape)
	referenceOutput := build(referenceBuilder, referenceLeft, referenceRight)
	want := testcheck.Must(reference.Execute(
		[]*tensor.Tensor{referenceOutput},
		map[*tensor.Tensor]reference.Value{
			referenceLeft: {Shape: leftShape, Data: dequantized}, referenceRight: rightValue,
		},
	))(t)

	builder := tensor.NewBuilder()
	if configure != nil {
		configure(builder)
	}
	left := builder.Input("left", dataType, leftShape)
	right := builder.Input("right", dtype.F32, rightValue.Shape)
	output := build(builder, left, right)
	worker := newFixtureWorker(t)
	pointer := copyFixtureDeviceBytes(t, worker, storage)
	cuda := newFixtureExecutorWithWorker(t, worker)
	got := testcheck.Must(cuda.executeWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		[]*tensor.Tensor{output},
		map[*tensor.Tensor]reference.Value{right: rightValue},
		map[*tensor.Tensor]driver.DevicePtr{left: pointer},
	))(t)
	compare(t, got[output].Data, want[referenceOutput].Data, tolerance)
}

func fixturePositions(tokens uint32) []uint32 {
	positions := make([]uint32, tokens)
	for index := range positions {
		positions[index] = uint32(index)
	}
	return positions
}

func fixtureShapeBytes(t testing.TB, shape tensor.Shape, dataType dtype.Type) uint64 {
	t.Helper()
	bytes := testcheck.Must(shape.Bytes(dataType))(t)
	return bytes
}

func buildFixtureCachedBlock(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec model.Spec,
	weights model.LayerGraphWeights,
	positions []uint32,
	pastKey, pastValue *tensor.Tensor,
	layer uint32,
	recurrent bool,
) (model.DenseBlockResult, error) {
	return buildCompiledLayer(compiledLayerOptions{
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, Positions: positions,
			PastKey: pastKey, PastValue: pastValue, Layer: layer, Recurrent: recurrent,
		},
		Spec: spec, Weights: weights,
	})
}

func buildFixtureDenseBlockCachedForLayer(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec model.Spec,
	weights model.LayerGraphWeights,
	positions []uint32,
	pastKey, pastValue *tensor.Tensor,
	layer uint32,
) (model.DenseBlockResult, error) {
	return buildFixtureCachedBlock(
		builder, input, spec, weights, positions, pastKey, pastValue, layer, false,
	)
}

func buildFixtureDenseBlock(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec model.Spec,
	weights model.LayerGraphWeights,
	positions []uint32,
) (*tensor.Tensor, error) {
	result, err := buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, positions, nil, nil, 0,
	)
	return result.Output, err
}

func (e *Executor) executeWithDeviceFeeds(
	ctx context.Context,
	outputs []*tensor.Tensor,
	host map[*tensor.Tensor]reference.Value,
	device map[*tensor.Tensor]driver.DevicePtr,
) (map[*tensor.Tensor]reference.Value, error) {
	compiled, inputs, err := compileDeviceFeeds(outputs, device)
	if err != nil {
		return nil, err
	}
	return e.ExecuteCompiled(ctx, compiled, host, inputs)
}

func (e *Executor) executeRetainedWithDeviceFeeds(
	ctx context.Context,
	outputs []*tensor.Tensor,
	host map[*tensor.Tensor]reference.Value,
	device map[*tensor.Tensor]driver.DevicePtr,
) (*RetainedOutputs, error) {
	compiled, inputs, err := compileDeviceFeeds(outputs, device)
	if err != nil {
		return nil, err
	}
	return e.ExecuteRetainedCompiled(ctx, compiled, host, inputs, nil, nil)
}

func compileDeviceFeeds(
	outputs []*tensor.Tensor,
	device map[*tensor.Tensor]driver.DevicePtr,
) (*CompiledGraph, *DeviceInputs, error) {
	compiled, err := Compile(outputs...)
	if err != nil {
		return nil, nil, err
	}
	inputs := compiled.NewDeviceInputs()
	for node, pointer := range device {
		if err := inputs.Set(node, pointer); err != nil {
			return nil, nil, err
		}
	}
	return compiled, inputs, nil
}

func buildFixtureDenseBlockCachedWithMultiPositions(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec model.Spec,
	weights model.LayerGraphWeights,
	positions [4][]uint32,
	pastKey, pastValue *tensor.Tensor,
	layer uint32,
) (model.DenseBlockResult, error) {
	return buildCompiledLayer(compiledLayerOptions{
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, MultiPositions: &positions,
			PastKey: pastKey, PastValue: pastValue, Layer: layer,
		},
		Spec: spec, Weights: weights,
	})
}

// checkCUDAGraph holds each check's output on the card to the reference and
// returns the card's outputs, for a caller that compares them further.
func checkCUDAGraph(
	t *testing.T,
	feeds map[*tensor.Tensor]reference.Value,
	checks ...graphOutputCheck,
) map[*tensor.Tensor]reference.Value {
	t.Helper()
	outputs := make([]*tensor.Tensor, len(checks))
	for index, check := range checks {
		outputs[index] = check.output
	}
	program := testcheck.Must(tensor.CompileProgram(outputs...))(t)
	want := testcheck.Must(reference.Execute(program.Outputs(), feeds))(t)
	cuda := newFixtureExecutor(t)
	got := testcheck.Must(cuda.ExecuteProgram(context.WithoutCancel(t.Context()), program, feeds))(t)
	for _, check := range checks {
		if check.bitExact {
			compareBits(t, got[check.output].Data, want[check.output].Data)
			continue
		}
		compare(t, got[check.output].Data, want[check.output].Data, check.tolerance)
	}
	return got
}

func bitExactGraphCheck(output *tensor.Tensor) graphOutputCheck {
	return graphOutputCheck{output: output, bitExact: true}
}

func uniformGraphChecks(outputs []*tensor.Tensor, tolerance float64) []graphOutputCheck {
	checks := make([]graphOutputCheck, len(outputs))
	for index, output := range outputs {
		checks[index] = graphOutputCheck{output: output, tolerance: tolerance}
	}
	return checks
}

// floatInput is builder's F32 input name of shape.
func floatInput(builder *tensor.Builder, name string, shape ...uint64) *tensor.Tensor {
	return builder.Input(name, dtype.F32, tensor.MustShape(shape...))
}

// feedPatterns feeds each of nodes its pattern, the first of seed first and each next of the seed after.
func feedPatterns(feeds map[*tensor.Tensor]reference.Value, first int, scale, bias float32, nodes ...*tensor.Tensor) {
	for index, node := range nodes {
		feeds[node] = patternedValue(node.Shape, index+first, scale, bias)
	}
}

func patternedValue(shape tensor.Shape, seed int, scale, bias float32) reference.Value {
	elements, _ := shape.Elements()
	data := make([]float32, int(elements))
	for index := range data {
		data[index] = bias + scale*float32(((index*7+seed*3)%19)-9)
	}
	value, _ := reference.NewValue(shape, data)
	return value
}

func compare(t testing.TB, got, want []float32, tolerance float64) {
	t.Helper()
	if difference, at := maxAbsDifference(t, got, want); difference > tolerance {
		t.Fatalf("value[%d] = %v, want %v (difference %g)", at, got[at], want[at], difference)
	}
}

func compareBits(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length = %d, want %d", len(got), len(want))
	}
	for index := range want {
		if math.Float32bits(got[index]) != math.Float32bits(want[index]) {
			t.Fatalf(
				"value[%d] = %08x, want %08x",
				index, math.Float32bits(got[index]), math.Float32bits(want[index]),
			)
		}
	}
}

// maxAbsDifference is the largest difference between got and want and where
// it lies. A NaN difference fails, as no tolerance bound would catch it; equal
// values, infinities among them, differ by nothing.
func maxAbsDifference(t testing.TB, got, want []float32) (float64, int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length = %d, want %d", len(got), len(want))
	}
	maximum, at := float64(0), -1
	for index := range want {
		if got[index] == want[index] {
			continue
		}
		difference := math.Abs(float64(got[index] - want[index]))
		if math.IsNaN(difference) {
			t.Fatalf("value[%d] = %v, want %v (difference NaN)", index, got[index], want[index])
		}
		if difference > maximum {
			maximum, at = difference, index
		}
	}
	return maximum, at
}

// TestNumericalComparisonsRejectNaN holds that the shared comparisons refuse
// an unexpected NaN, which passes every tolerance bound, while equal values
// (an infinity among them) and a difference inside the tolerance pass.
func TestNumericalComparisonsRejectNaN(t *testing.T) {
	want := []float32{1, float32(math.Inf(1)), 3}
	nan := []float32{1, float32(math.Inf(1)), float32(math.NaN())}
	for _, check := range []struct {
		name string
		run  func(testing.TB)
		fail bool
	}{
		{"maxAbsDifference NaN", func(tb testing.TB) { maxAbsDifference(tb, nan, want) }, true},
		{"compare NaN", func(tb testing.TB) { compare(tb, nan, want, accuracyExact) }, true},
		{"compare NaN reference", func(tb testing.TB) { compare(tb, want, nan, accuracyExact) }, true},
		{"compare within tolerance", func(tb testing.TB) { compare(tb, []float32{1, float32(math.Inf(1)), 3.5}, want, 1) }, false},
		{"compare beyond tolerance", func(tb testing.TB) { compare(tb, []float32{1, float32(math.Inf(1)), 5}, want, 1) }, true},
	} {
		recorder := &fatalRecorder{TB: t}
		done := make(chan struct{})
		go func() {
			defer close(done)
			check.run(recorder)
		}()
		<-done
		if recorder.failed != check.fail {
			t.Errorf("%s failed %t, want %t", check.name, recorder.failed, check.fail)
		}
	}
}

// fatalRecorder records a fatal failure and ends the goroutine it was reported
// on, as testing.T does, without failing the test that holds it.
type fatalRecorder struct {
	testing.TB
	failed bool
}

func (r *fatalRecorder) Helper() {}

func (r *fatalRecorder) Fatalf(string, ...any) {
	r.failed = true
	runtime.Goexit()
}
