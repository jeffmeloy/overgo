//go:build cudatest

package executor

import (
	"context"
	"fmt"
	"math"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/mediatest"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestExecutorQ1MulMatOutputBitsArePinned runs each case's node through the
// Q1_0 mul_mat kernel and holds the output to its exact pin on the card's
// numeric environment (mediatest.HoldExactPin), recorded where it holds to the
// products evaluated in float64 from the block bytes. The kernel that takes a
// block at a time adds each lane's products in the same order, so the bits
// hold; a case whose bits move from the same numerical inputs has changed what
// a Q1_0 model computes.
func TestExecutorQ1MulMatOutputBitsArePinned(t *testing.T) {
	cuda := newFixtureExecutor(t)
	for _, pinned := range q1PinnedCases {
		t.Run(pinned.name, func(t *testing.T) {
			pinned.run(t, cuda).hold(t)
		})
	}
}

// q1PinnedCase is one Q1_0 weight [inner, rows] against columns activation
// columns, through the graph nodes that launch mul_mat_q1_0_f32: mul_mat
// under the exact policy, which keeps the kernel at every column count, and
// grouped_mul_mat. The width is whole 128-column blocks; the launchers refuse
// any other.
type q1PinnedCase struct {
	name                 string
	inner, rows, columns uint64
	// groups: weight matrices of a grouped_mul_mat; zero for mul_mat.
	groups uint64
}

var q1PinnedCases = []q1PinnedCase{
	// Bonsai-27B's decode shapes, one column: the feed-forward pair, a
	// gated-delta layer's projections, an attention key and the output head.
	{name: "ffn-gate", inner: 5120, rows: 17408, columns: 1},
	{name: "ffn-down", inner: 17408, rows: 5120, columns: 1},
	{name: "delta-qkv", inner: 5120, rows: 10240, columns: 1},
	{name: "delta-out", inner: 6144, rows: 5120, columns: 1},
	{name: "delta-alpha", inner: 5120, rows: 48, columns: 1},
	{name: "attention-key", inner: 5120, rows: 1024, columns: 1},
	{name: "head", inner: 5120, rows: 248320, columns: 1},
	// The shortest chain a lane can take, in a block of one warp.
	{name: "one-block-one-row", inner: 128, rows: 1, columns: 1},
	// The compiled loop takes four blocks a pass and the rest one at a
	// time: block counts of every remainder, over row counts that fill
	// neither a warp's eight-row block nor a multiple of it.
	{name: "two-blocks", inner: 256, rows: 3, columns: 1},
	{name: "three-blocks", inner: 384, rows: 13, columns: 1},
	{name: "five-blocks", inner: 640, rows: 37, columns: 1},
	{name: "seven-blocks", inner: 896, rows: 9, columns: 2},
	// A short prompt: one warp per row and column.
	{name: "columns-5", inner: 5120, rows: 1024, columns: 5},
	{name: "columns-31", inner: 640, rows: 77, columns: 31},
	{name: "columns-past-floor", inner: 256, rows: 19, columns: 40},
	// The grouped node launches the kernel once per token and group.
	{name: "grouped", inner: 256, rows: 24, columns: 3, groups: 4},
}

// q1PinnedDraws: a splitmix64 stream keyed by the case name and the tensor's
// ordinal alone.
type q1PinnedDraws uint64

func q1PinnedStream(name string, ordinal uint64) q1PinnedDraws {
	state := ordinal
	for _, character := range []byte(name) {
		state = state*1099511628211 + uint64(character)
	}
	return q1PinnedDraws(state)
}

func (d *q1PinnedDraws) next() uint64 {
	*d += 0x9e3779b97f4a7c15
	draw := uint64(*d)
	draw = (draw ^ draw>>30) * 0xbf58476d1ce4e5b9
	draw = (draw ^ draw>>27) * 0x94d049bb133111eb
	return draw ^ draw>>31
}

// unit: a draw in [-1, 1).
func (d *q1PinnedDraws) unit() float32 { return float32(d.next()>>40)/(1<<23) - 1 }

const (
	q1PinnedBlockWidth = 128
	q1PinnedBlockBytes = 18
	// q1PinnedScale bounds a block's drawn scale: [0.004, 0.036).
	q1PinnedScale = 0.036
)

// q1PinnedWeights: blocks Q1_0 blocks, each a drawn f16 scale and 128 drawn
// sign bits.
func q1PinnedWeights(name string, blocks uint64) []byte {
	draws := q1PinnedStream(name, 1)
	storage := make([]byte, blocks*q1PinnedBlockBytes)
	for block := range blocks {
		base := block * q1PinnedBlockBytes
		scale := quant.Float32ToFloat16(0.02 + 0.016*draws.unit())
		storage[base], storage[base+1] = byte(scale), byte(scale>>8)
		low, high := draws.next(), draws.next()
		for index := range uint64(8) {
			storage[base+2+index] = byte(low >> (8 * index))
			storage[base+10+index] = byte(high >> (8 * index))
		}
	}
	return storage
}

// run executes the case's node and returns the device output as its exact pin,
// with its parity with the same products evaluated in float64 from the block
// bytes over a spread of its outputs.
func (c q1PinnedCase) run(t *testing.T, cuda *Executor) executorPin {
	t.Helper()
	matrices := max(c.groups, 1)
	storage := q1PinnedWeights(c.name, c.inner*c.rows*matrices/q1PinnedBlockWidth)
	draws := q1PinnedStream(c.name, 2)
	activation := make([]float32, c.inner*matrices*c.columns)
	for index := range activation {
		activation[index] = draws.unit()
	}
	builder := tensor.NewBuilder()
	var weight, input, output *tensor.Tensor
	if c.groups == 0 {
		weight = builder.Input("weight", dtype.Q1_0, tensor.MustShape(c.inner, c.rows))
		input = builder.Input("input", dtype.F32, tensor.MustShape(c.inner, c.columns))
		output = builder.MulMat(weight, input)
	} else {
		weight = builder.Input("weight", dtype.Q1_0, tensor.MustShape(c.inner, c.rows, c.groups))
		input = builder.Input("input", dtype.F32, tensor.MustShape(c.inner, c.groups, c.columns))
		output = builder.GroupedMulMat(weight, input)
	}
	testcheck.NoError(t, builder.Err())
	ptr := copyFixtureDeviceBytes(t, cuda.worker, storage)
	var got []float32
	kernels := pinKernels(t, cuda, func() {
		result := testcheck.Must(cuda.executeWithDeviceFeeds(
			context.WithoutCancel(t.Context()), []*tensor.Tensor{output},
			map[*tensor.Tensor]reference.Value{input: {Shape: input.Shape, Data: activation}},
			map[*tensor.Tensor]driver.DevicePtr{weight: ptr},
		))(t)
		got = result[output].Data
	})
	outputs := c.rows * matrices * c.columns
	if uint64(len(got)) != outputs {
		t.Fatalf("output has %d values, want %d", len(got), outputs)
	}
	// Output layout: [rows, columns] for mul_mat, [rows, groups, columns]
	// for the grouped node; the activation is [inner, groups, columns]. A
	// block is its f16 scale and 128 sign bits, a set bit the scale and a
	// clear bit its negation. A row's sum is of order the scale times the
	// root of its width, and the device's F32 chains stay within a
	// relative 1e-4 of that. The widest cases are checked on every
	// stride-th output and the last.
	const checked = 4096
	stride := max(outputs/checked, 1)
	rowBytes := c.inner / q1PinnedBlockWidth * q1PinnedBlockBytes
	tolerance := 1e-4 * q1PinnedScale * math.Sqrt(float64(c.inner))
	var reference []uint64
	worst, worstAt := 0.0, uint64(0)
	for index := uint64(0); index < outputs; index += stride {
		if index+stride >= outputs {
			index = outputs - 1
		}
		row, vector := index%c.rows, index/c.rows
		matrix := vector % matrices
		values := activation[vector*c.inner:][:c.inner]
		blocks := storage[(matrix*c.rows+row)*rowBytes:][:rowBytes]
		var want float64
		for block := range c.inner / q1PinnedBlockWidth {
			bytes := blocks[block*q1PinnedBlockBytes:][:q1PinnedBlockBytes]
			var signed float64
			for column, value := range values[block*q1PinnedBlockWidth:][:q1PinnedBlockWidth] {
				if bytes[2+column/8]>>(column%8)&1 != 0 {
					signed += float64(value)
				} else {
					signed -= float64(value)
				}
			}
			want += signed * float64(quant.Float16ToFloat32(uint16(bytes[0])|uint16(bytes[1])<<8))
		}
		reference = append(reference, math.Float64bits(want))
		// A NaN difference stays the worst, as no bound holds it.
		if difference := math.Abs(float64(got[index]) - want); !(difference <= worst) && !math.IsNaN(worst) {
			worst, worstAt = difference, index
		}
	}
	return newExecutorPin(got, kernels, fmt.Sprintf("mul_mat under the exact policy: %+v", c), driver.Bytes(reference), mediatest.Parity{
		Reference: fmt.Sprintf("the products evaluated in float64 from the block bytes, every %d-th output and the last", stride),
		Gap:       fmt.Sprintf("value[%d] differs by %g, its bound %g", worstAt, worst, tolerance),
		Holds:     worst <= tolerance,
	}, storage, driver.Bytes(activation))
}
