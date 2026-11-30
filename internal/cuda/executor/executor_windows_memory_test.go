package executor

import (
	"context"
	"errors"
	"strings"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestExecutorRetainedOutputLifetime(t *testing.T) {
	cudatest.Require(t)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4)
	left := builder.Input("left", dtype.F32, shape)
	right := builder.Input("right", dtype.F32, shape)
	output := builder.Add(left, right)
	leftValue, _ := reference.NewValue(shape, []float32{1, 2, 3, 4})
	rightValue, _ := reference.NewValue(shape, []float32{10, 20, 30, 40})
	cuda := newFixtureExecutor(t)
	feeds := map[*tensor.Tensor]reference.Value{left: leftValue, right: rightValue}
	if _, err := cuda.Execute(context.WithoutCancel(t.Context()), []*tensor.Tensor{output}, feeds); err != nil {
		t.Fatal(err)
	}
	compiled, err := Compile(output)
	testcheck.NoError(t, err)
	var total uint64
	testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
		_, total, err = state.Driver.MemInfo()
		return err
	}))
	admissionBefore, err := cuda.worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	var refused *MemoryCapacityError
	if err := cuda.CheckRetainedMemory(t.Context(), compiled, nil, nil, []uint64{total}); !errors.As(err, &refused) {
		t.Fatalf("oversized graph admission = %v", err)
	}
	admissionAfter, err := cuda.worker.MemoryStats(t.Context())
	if err != nil || admissionAfter.Allocations != admissionBefore.Allocations || admissionAfter.CurrentBytes != admissionBefore.CurrentBytes {
		t.Fatalf("refusal allocated memory: before=%+v after=%+v: %v", admissionBefore, admissionAfter, err)
	}
	testcheck.NoError(t, cuda.CheckRetainedMemory(t.Context(), compiled, nil, nil, nil))
	outputs := []*tensor.Tensor{output, left, right}
	rightPointer := copyFixtureDeviceBytes(t, cuda.worker, driver.Bytes(rightValue.Data))
	delete(feeds, right)
	before, err := cuda.worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	retained, err := cuda.executeRetainedWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		outputs,
		feeds,
		map[*tensor.Tensor]driver.DevicePtr{right: rightPointer},
	)
	testcheck.NoError(t, err)
	during, err := cuda.worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	outputBytes, _ := shape.Bytes(dtype.F32)
	wantBytes, _ := deviceBufferBucket(uint64(len(outputs)-1)*deviceAllocationAlignment + outputBytes)
	if during.CurrentBytes-before.CurrentBytes != wantBytes || during.Allocations-before.Allocations != 1 {
		t.Fatalf(
			"retained pool bytes = %d, want %d; before=%+v during=%+v",
			during.CurrentBytes-before.CurrentBytes,
			wantBytes,
			before, during,
		)
	}
	got, err := retained.CopyToHost(t.Context(), output)
	testcheck.NoError(t, err)
	compare(t, got.Data, []float32{11, 22, 33, 44}, accuracyExact)
	for node, want := range map[*tensor.Tensor][]float32{left: leftValue.Data, right: rightValue.Data} {
		got, err := retained.CopyToHost(t.Context(), node)
		testcheck.NoError(t, err)
		compare(t, got.Data, want, accuracyExact)
		if value, ok := retained.Value(node); !ok || value.Pointer == rightPointer {
			t.Fatal("retained input has no independent storage")
		}
	}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if err := retained.Release(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled release error = %v", err)
	}
	if _, ok := retained.Value(output); !ok {
		t.Fatal("canceled release discarded retained output")
	}
	testcheck.NoError(t, retained.Release(t.Context()))
	testcheck.NoError(t, retained.Release(t.Context()))
	after, err := cuda.worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	if after.CurrentBytes != during.CurrentBytes {
		t.Fatalf("pooled bytes after release = %d, want %d", after.CurrentBytes, during.CurrentBytes)
	}
	if _, ok := retained.Value(output); ok {
		t.Fatal("released output remains accessible")
	}
	reused, err := cuda.executeRetainedWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		outputs,
		feeds,
		map[*tensor.Tensor]driver.DevicePtr{right: rightPointer},
	)
	testcheck.NoError(t, err)
	reusedStats, err := cuda.worker.MemoryStats(t.Context())
	testcheck.NoError(t, err)
	if reusedStats.Allocations != after.Allocations || reusedStats.CurrentBytes != after.CurrentBytes {
		t.Fatalf("retained pool did not reuse allocation: before=%+v after=%+v", after, reusedStats)
	}
	testcheck.NoError(t, reused.Release(t.Context()))
}

func TestExecutorRetainedOnceBypassesGraphCache(t *testing.T) {
	cudatest.Require(t)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4)
	input := builder.Input("input", dtype.F32, shape)
	output := builder.Scale(input, 2)
	compiled, err := Compile(output)
	testcheck.NoError(t, err)
	cuda := newFixtureExecutor(t)
	before, err := cuda.worker.ExecutionStats(t.Context())
	testcheck.NoError(t, err)
	retained, err := cuda.ExecuteRetainedCompiledOnce(t.Context(), compiled,
		map[*tensor.Tensor]reference.Value{input: {Shape: shape, Data: []float32{1, 2, 3, 4}}},
		nil, nil, nil)
	testcheck.NoError(t, err)
	got, err := retained.CopyToHost(t.Context(), output)
	testcheck.NoError(t, err)
	compare(t, got.Data, []float32{2, 4, 6, 8}, accuracyExact)
	metrics, err := cuda.Metrics(t.Context())
	testcheck.NoError(t, err)
	if metrics.ArenaRequiredBytes != 0 || metrics.ArenaCommittedBytes != 0 {
		t.Fatalf("retained output duplicated in arena: %+v", metrics)
	}
	testcheck.NoError(t, retained.Release(t.Context()))
	after, err := cuda.worker.ExecutionStats(t.Context())
	testcheck.NoError(t, err)
	if after.GraphInstantiations != before.GraphInstantiations || after.GraphLaunches != before.GraphLaunches {
		t.Fatalf("one-shot retained execution mutated graph cache: before=%+v after=%+v", before, after)
	}
}

func TestExecutorRetainedFlatSlicesShareProducerStorage(t *testing.T) {
	cudatest.Require(t)
	const (
		firstOffset  = 1
		firstLength  = 3
		secondOffset = 5
		secondLength = 2
	)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(8)
	input := builder.Input("input", dtype.F32, shape)
	producer := builder.Scale(input, 2)
	first := builder.FlatSlice(producer, firstOffset, firstLength)
	second := builder.FlatSlice(producer, secondOffset, secondLength)
	cuda := newFixtureExecutor(t)
	retained, err := cuda.executeRetainedWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		[]*tensor.Tensor{first, second},
		map[*tensor.Tensor]reference.Value{
			input: {Shape: shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		},
		nil,
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release retained fixture slices", func() error {
		return retained.Release(context.WithoutCancel(t.Context()))
	})
	firstValue, firstOK := retained.Value(first)
	secondValue, secondOK := retained.Value(second)
	metrics, err := cuda.Metrics(t.Context())
	testcheck.NoError(t, err)
	if metrics.ArenaRequiredBytes != 0 || metrics.ArenaCommittedBytes != 0 {
		t.Fatalf("retained alias producer duplicated in arena: %+v", metrics)
	}
	wantPointerDelta := fixtureShapeBytes(
		t, tensor.MustShape(secondOffset-firstOffset), dtype.F32,
	)
	if !firstOK || !secondOK || uint64(secondValue.Pointer-firstValue.Pointer) != wantPointerDelta {
		t.Fatalf("retained slice pointers = %+v/%+v", firstValue, secondValue)
	}
	firstHost, err := retained.CopyToHost(t.Context(), first)
	testcheck.NoError(t, err)
	secondHost, err := retained.CopyToHost(t.Context(), second)
	testcheck.NoError(t, err)
	compare(t, firstHost.Data, []float32{4, 6, 8}, accuracyExact)
	compare(t, secondHost.Data, []float32{12, 14}, accuracyExact)
}

func TestExecutorMixedRetainedSliceAndWholeTarget(t *testing.T) {
	cudatest.Require(t)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(8)
	input := builder.Input("input", dtype.F32, shape)
	slice := builder.FlatSlice(builder.Scale(input, 2), 1, 3)
	whole := builder.Reshape(builder.Scale(input, 3), 4, 2)
	compiled, err := Compile(slice, whole)
	testcheck.NoError(t, err)
	cuda := newFixtureExecutor(t)
	buffer, err := cuda.AllocateDeviceBuffer(t.Context(), fixtureShapeBytes(t, whole.Shape, dtype.F32))
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release whole target", func() error { return buffer.Release(context.WithoutCancel(t.Context())) })
	value, err := buffer.Value(whole.Shape)
	testcheck.NoError(t, err)
	targets := compiled.NewRetainedTargets()
	testcheck.NoError(t, targets.Set(whole, value))
	retained, err := cuda.ExecuteRetainedCompiledOnce(t.Context(), compiled,
		map[*tensor.Tensor]reference.Value{input: {Shape: shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}}}, nil, targets, nil)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release mixed outputs", func() error { return retained.Release(context.WithoutCancel(t.Context())) })
	for output, want := range map[*tensor.Tensor][]float32{slice: {4, 6, 8}, whole: {3, 6, 9, 12, 15, 18, 21, 24}} {
		got, err := retained.CopyToHost(t.Context(), output)
		testcheck.NoError(t, err)
		compare(t, got.Data, want, accuracyExact)
	}
	metrics, err := cuda.Metrics(t.Context())
	testcheck.NoError(t, err)
	if metrics.ArenaRequiredBytes != deviceAllocationAlignment {
		t.Fatalf("mixed outputs reserve duplicate producer storage: %+v", metrics)
	}
}

func TestExecutorStableTargetAppendsWithoutPrefixCopy(t *testing.T) {
	cudatest.Require(t)
	cuda := newFixtureExecutor(t)
	capacityShape := tensor.MustShape(8)
	buffer, err := cuda.AllocateDeviceBuffer(
		context.WithoutCancel(t.Context()), fixtureShapeBytes(t, capacityShape, dtype.F32),
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release append fixture buffer", func() error {
		return buffer.Release(context.WithoutCancel(t.Context()))
	})

	initialBuilder := tensor.NewBuilder()
	initialShape := tensor.MustShape(3)
	initialInput := initialBuilder.Input("initial", dtype.F32, initialShape)
	initialOutput := initialBuilder.Scale(initialInput, 1)
	initialTarget, err := buffer.Value(initialShape)
	testcheck.NoError(t, err)
	initialGraph, err := Compile(initialOutput)
	testcheck.NoError(t, err)
	initialTargets := initialGraph.NewRetainedTargets()
	testcheck.NoError(t, initialTargets.Set(initialOutput, initialTarget))
	initial, err := cuda.ExecuteRetainedCompiled(
		context.WithoutCancel(t.Context()),
		initialGraph,
		map[*tensor.Tensor]reference.Value{
			initialInput: {Shape: initialShape, Data: []float32{1, 2, 3}},
		},
		nil, initialTargets, nil,
	)
	testcheck.NoError(t, err)
	testcheck.NoError(t, initial.Release(t.Context()))

	appendBuilder := tensor.NewBuilder()
	past := appendBuilder.Input("past", dtype.F32, initialShape)
	newShape := tensor.MustShape(2)
	added := appendBuilder.Input("added", dtype.F32, newShape)
	joined := appendBuilder.Concat(past, added, 0)
	joinedTarget, err := buffer.Value(joined.Shape)
	testcheck.NoError(t, err)
	appendGraph, err := Compile(joined)
	testcheck.NoError(t, err)
	appendTargets := appendGraph.NewRetainedTargets()
	testcheck.NoError(t, appendTargets.Set(joined, joinedTarget))
	appendInputs := appendGraph.NewDeviceInputs()
	testcheck.NoError(t, appendInputs.Set(past, initialTarget.Pointer))
	retained, err := cuda.ExecuteRetainedCompiled(
		context.WithoutCancel(t.Context()),
		appendGraph,
		map[*tensor.Tensor]reference.Value{
			added: {Shape: newShape, Data: []float32{4, 5}},
		},
		appendInputs, appendTargets, nil,
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release appended fixture output", func() error {
		return retained.Release(context.WithoutCancel(t.Context()))
	})
	got, err := retained.CopyToHost(t.Context(), joined)
	testcheck.NoError(t, err)
	compare(t, got.Data, []float32{1, 2, 3, 4, 5}, accuracyExact)
}

func TestExecutorRejectsUndeclaredRetainedTargetAlias(t *testing.T) {
	cudatest.Require(t)
	cuda := newFixtureExecutor(t)
	shape := tensor.MustShape(4)
	buffer, err := cuda.AllocateDeviceBuffer(
		context.WithoutCancel(t.Context()), fixtureShapeBytes(t, shape, dtype.F32),
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release alias fixture buffer", func() error {
		return buffer.Release(context.WithoutCancel(t.Context()))
	})
	value, err := buffer.Value(shape)
	testcheck.NoError(t, err)
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, shape)
	output := builder.Scale(input, 2)
	compiled, err := Compile(output)
	testcheck.NoError(t, err)
	targets := compiled.NewRetainedTargets()
	testcheck.NoError(t, targets.Set(output, value))
	inputs := compiled.NewDeviceInputs()
	testcheck.NoError(t, inputs.Set(input, value.Pointer))
	_, err = cuda.ExecuteRetainedCompiled(context.WithoutCancel(t.Context()), compiled, nil, inputs, targets, nil)
	if err == nil || !strings.Contains(err.Error(), "overlaps input") {
		t.Fatalf("undeclared target alias error = %v", err)
	}
}

func TestReleaseDeviceBuffersIsAtomicAndRetryable(t *testing.T) {
	cudatest.Require(t)
	cuda := newFixtureExecutor(t)
	shape := tensor.MustShape(4)
	bufferBytes := fixtureShapeBytes(t, shape, dtype.F32)
	first, err := cuda.AllocateDeviceBuffer(context.WithoutCancel(t.Context()), bufferBytes)
	testcheck.NoError(t, err)
	second, err := cuda.AllocateDeviceBuffer(context.WithoutCancel(t.Context()), bufferBytes)
	testcheck.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := ReleaseDeviceBuffers(ctx, first, second); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled release error = %v", err)
	}
	if _, err := first.Value(shape); err != nil {
		t.Fatalf("first buffer mutated by canceled release: %v", err)
	}
	if _, err := second.Value(shape); err != nil {
		t.Fatalf("second buffer mutated by canceled release: %v", err)
	}
	testcheck.NoError(t, ReleaseDeviceBuffers(t.Context(), first, second))
	if _, err := first.Value(shape); err == nil {
		t.Fatal("released first buffer remains accessible")
	}
	if _, err := second.Value(shape); err == nil {
		t.Fatal("released second buffer remains accessible")
	}
}

func TestExecutorCopyDeviceValuesConcatenatesSegments(t *testing.T) {
	cudatest.Require(t)
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4)
	input := builder.Input("input", dtype.F32, shape)
	output := builder.Scale(input, 1)
	inputValue, _ := reference.NewValue(shape, []float32{1, 2, 3, 4})
	cuda := newFixtureExecutor(t)
	retained, err := cuda.executeRetainedWithDeviceFeeds(
		context.WithoutCancel(t.Context()),
		[]*tensor.Tensor{output},
		map[*tensor.Tensor]reference.Value{input: inputValue},
		nil,
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release copied fixture source", func() error {
		return retained.Release(context.WithoutCancel(t.Context()))
	})
	source, ok := retained.Value(output)
	if !ok {
		t.Fatal("retained output is unavailable")
	}
	segmentShape := tensor.MustShape(2)
	segmentBytes := fixtureShapeBytes(t, segmentShape, dtype.F32)
	copiedOwner, copied, err := cuda.CopyDeviceValues(
		t.Context(),
		[]DeviceCopy{{
			Shape: shape,
			Segments: []DeviceCopySegment{
				{Source: source.Pointer + driver.DevicePtr(segmentBytes), Bytes: segmentBytes},
				{Source: source.Pointer, Bytes: segmentBytes},
			},
		}},
	)
	testcheck.NoError(t, err)
	fixtureCleanup(t, "release copied fixture owner", func() error {
		return copiedOwner.Release(context.WithoutCancel(t.Context()))
	})
	data := make([]float32, 4)
	err = cuda.worker.Do(t.Context(), func(state *device.State) error {
		return state.Driver.MemcpyDtoH(driver.Bytes(data), copied[0].Pointer)
	})
	testcheck.NoError(t, err)
	compare(t, data, []float32{3, 4, 1, 2}, accuracyExact)
}
