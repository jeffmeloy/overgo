//go:build cudatest

package executor

import (
	"context"
	"errors"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestCellAttentionMatchesReference holds the cell attention operation (tensor.CellAttention) on the device to the
// reference backend's over the same inputs, step after step on one state behind a shuffled page table: a prompt chunk
// past a sliding window (the int8 prompt attention), single tokens and a verify window of three (the decode chunks),
// each step's attention within 1e-3 of the output scale of the reference's float64 attention over the dequantized cells
// and the state's codes and fp16 scales equal to the reference's bit for bit at the end. The geometries are gemma-4-12B's
// sliding layers (8 K/V heads of 256 reading a window, here 192 cells), its global layers (one K/V head of 512 reading
// every cell before it), a llama layer (2 K/V heads of 128) and the qwen35 family's attention layers (4 K/V heads of 256
// under 16 query heads, Qwen3.5-9B's, and under 24, Qwen3.8-27B's). The executor that ran only cell attention keeps the
// partials in its score staging and has opened no cuBLAS, whose open took 70 ms of a cell model's first prompt.
func TestCellAttentionMatchesReference(t *testing.T) {
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	t.Run("packed-rows", func(t *testing.T) { packedCellParity(t, cuda) })
	t.Run("muse-glimmer", func(t *testing.T) {
		cellAttentionParity(t, cuda, 128, 32, 2, 0)
		cellAttentionParity(t, cuda, 128, 32, 2, 192)
	})
	t.Run("block beyond a full window", func(t *testing.T) {
		node, feeds := cellBlockBoundary(t)
		state := newStrataDevice(t, cuda)
		defer state.release(t)
		deviceFeeds := map[*tensor.Tensor]driver.DevicePtr{}
		for _, input := range node.Inputs[cellInputKeyCodes:] {
			size := testcheck.Must(input.Shape.Bytes(input.Type))(t)
			deviceFeeds[input] = state.zeros(t, int(size))
			delete(feeds, input)
		}
		state.write(t, deviceFeeds[node.Inputs[cellInputPageTable]], int32Bytes([]int32{0, 1}))
		graph, inputs, err := compileDeviceFeeds([]*tensor.Tensor{node}, deviceFeeds)
		testcheck.NoError(t, err)
		got := testcheck.Must(cuda.ExecuteCompiled(t.Context(), graph, feeds, inputs))(t)
		checkCellBlockBoundary(t, got[node].Data)
		// Passing by value still shares slices. Reject a change after Set,
		// before the append can write or a captured graph can replay.
		override := graph.NewRuntimeAttributes()
		live := node.Attrs.(tensor.CellAttentionAttributes)
		live.Reach = slices.Clone(live.Reach)
		testcheck.NoError(t, override.Set(node, live))
		out := testcheck.Must(cuda.ExecuteRetainedCompiled(t.Context(), graph, feeds, inputs, nil, override))(t)
		testcheck.NoError(t, out.Release())
		live.Reach[0] = live.Cells[len(live.Cells)-1] + 1
		if out, err := cuda.ExecuteRetainedCompiled(t.Context(), graph, feeds, inputs, nil, override); err == nil {
			testcheck.NoError(t, out.Release())
			t.Fatal("a mutated block read past the appended cells")
		} else if !strings.Contains(err.Error(), "cell attention reaches") {
			t.Fatalf("unexpected replay error: %v", err)
		}
	})
	for _, c := range []struct {
		name                          string
		width, heads, kvHeads, window uint64
	}{
		{"gemma-4-12B sliding", 256, 16, 8, 192},
		{"gemma-4-12B global", 512, 16, 1, 0},
		{"llama", 128, 16, 2, 0},
		{"Qwen3.5-9B", 256, 16, 4, 0},
		{"Qwen3.8-27B", 256, 24, 4, 0},
	} {
		t.Run(c.name, func(t *testing.T) { cellAttentionParity(t, cuda, c.width, c.heads, c.kvHeads, c.window) })
	}
	if err := worker.Do(t.Context(), func(*device.State) error {
		if blas := cuda.resources.blas; blas == nil || blas.scores == 0 || blas.library != nil {
			return errors.New("the cell attention steps kept no score staging or opened cuBLAS")
		}
		return nil
	}); err != nil {
		t.Error(err)
	}
}

func cellAttentionParity(t *testing.T, cuda *Executor, width, heads, kvHeads, window uint64) {
	const capacity, prompt = 1024, 400
	ctx := context.WithoutCancel(t.Context())
	draws := rand.New(rand.NewPCG(width, heads))
	pages := uint64(capacity / tensor.CellPageCells)
	cells := kvHeads * capacity
	codeShape, scaleShape := tensor.MustShape(width, cells), tensor.MustShape(width/tensor.QSAScaleGroup, cells)
	table := make([]float32, pages)
	tableWords := make([]int32, pages)
	for index, page := range draws.Perm(int(pages)) {
		table[index], tableWords[index] = float32(page), int32(page)
	}
	kinds := []struct {
		kind  dtype.Type
		shape tensor.Shape
	}{{dtype.I8, codeShape}, {dtype.I8, codeShape}, {dtype.F16, scaleShape}, {dtype.F16, scaleShape}, {dtype.I32, tensor.MustShape(pages)}}
	buffers := newStrataDevice(t, cuda)
	defer buffers.release(t)
	hostState := make([]reference.Value, len(kinds))
	devicePointers := make([]driver.DevicePtr, len(kinds))
	for index, part := range kinds {
		elements := testcheck.Must(part.shape.Elements())(t)
		bytes := testcheck.Must(part.shape.Bytes(part.kind))(t)
		hostState[index] = reference.Value{Shape: part.shape, Data: make([]float32, elements)}
		devicePointers[index] = buffers.zeros(t, int(bytes))
	}
	copy(hostState[4].Data, table)
	buffers.write(t, devicePointers[4], int32Bytes(tableWords))
	scale := float32(1 / math.Sqrt(float64(width)))
	step := func(first, tokens uint64) {
		t.Helper()
		cellsOf := make([]uint32, tokens)
		for index := range cellsOf {
			cellsOf[index] = uint32(first + uint64(index))
		}
		attributes := tensor.CellAttentionAttributes{Cells: cellsOf, Capacity: capacity, Window: uint32(window), Scale: scale}
		random := func(count uint64) []float32 {
			values := make([]float32, count)
			for index := range values {
				values[index] = float32(draws.NormFloat64())
			}
			return values
		}
		inputs := []reference.Value{
			{Shape: tensor.MustShape(width, heads, tokens), Data: random(width * heads * tokens)},
			{Shape: tensor.MustShape(width, kvHeads, tokens), Data: random(width * kvHeads * tokens)},
			{Shape: tensor.MustShape(width, kvHeads, tokens), Data: random(width * kvHeads * tokens)},
		}
		builder := tensor.NewBuilder()
		var rows []*tensor.Tensor
		for index, name := range []string{"query", "key", "value"} {
			rows = append(rows, builder.Input(name, dtype.F32, inputs[index].Shape))
		}
		state := make([]*tensor.Tensor, len(kinds))
		for index, part := range kinds {
			state[index] = builder.Input([]string{"key_codes", "value_codes", "key_scales", "value_scales", "page_table"}[index], part.kind, part.shape)
		}
		output := builder.CellAttention(rows[0], rows[1], rows[2], tensor.CellState{
			KeyCodes: state[0], ValueCodes: state[1], KeyScales: state[2], ValueScales: state[3], PageTable: state[4],
		}, attributes)
		testcheck.NoError(t, builder.Err())
		host := map[*tensor.Tensor]reference.Value{}
		for index, node := range rows {
			host[node] = inputs[index]
		}
		device := map[*tensor.Tensor]driver.DevicePtr{}
		for index, node := range state {
			device[node] = devicePointers[index]
		}
		got := testcheck.Must(cuda.executeWithDeviceFeeds(ctx, []*tensor.Tensor{output}, host, device))(t)
		feeds := maps.Clone(host)
		for index, node := range state {
			feeds[node] = hostState[index]
		}
		want := testcheck.Must(reference.Execute([]*tensor.Tensor{output}, feeds))(t)
		difference, outputScale := 0.0, 0.0
		for index, value := range want[output].Data {
			difference = max(difference, math.Abs(float64(got[output].Data[index]-value)))
			outputScale = max(outputScale, math.Abs(float64(value)))
		}
		if !(difference <= 1e-3*outputScale) {
			t.Fatalf("%d tokens from cell %d: the device stands %.3g from the reference, past 1e-3 of the output scale %.3g",
				tokens, first, difference, outputScale)
		}
	}
	step(0, prompt)
	for cell := uint64(prompt); cell < prompt+4; cell++ {
		step(cell, 1)
	}
	step(prompt+4, 3)
	for index, name := range []string{"key codes", "value codes"} {
		codes := buffers.read(t, devicePointers[index], int(width*cells))
		for at, code := range codes {
			if float32(int8(code)) != hostState[index].Data[at] {
				t.Fatalf("%s differ at %d: device %d, reference %v", name, at, int8(code), hostState[index].Data[at])
			}
		}
	}
	for index, name := range []string{"key scales", "value scales"} {
		slot := index + 2
		scales := uint16s(buffers.read(t, devicePointers[slot], int(2*width/tensor.QSAScaleGroup*cells)))
		for at, bits := range scales {
			if bits != quant.Float32ToFloat16(hostState[slot].Data[at]) {
				t.Fatalf("%s differ at %d: device %#x, reference %v", name, at, bits, hostState[slot].Data[at])
			}
		}
	}
}

// A packed prefill and decode must read just their own rows, including
// across a page boundary. The two independent branches have separate
// pools and local cell numbers. The packed table interleaves their pages.
func packedCellParity(t *testing.T, cuda *Executor) {
	const width, heads, kvHeads = 256, 4, 1
	draws := rand.New(rand.NewPCG(width, heads))
	buffers := newStrataDevice(t, cuda)
	defer buffers.release(t)
	type state struct {
		table  []int32
		host   []reference.Value
		device []driver.DevicePtr
	}
	packed := state{table: []int32{2, 0, 1}}
	left, right := state{table: []int32{1, 0}}, state{table: []int32{0}}
	run := func(s *state, cells, bases []uint32, inputs [3][]float32) []float32 {
		t.Helper()
		a := tensor.CellAttentionAttributes{Capacity: uint32(len(s.table)) * tensor.CellPageCells, Cells: cells, Bases: bases, Scale: 1.0 / 16}
		node := buildTestCellAttention(t, tensor.NewBuilder(), width, heads, kvHeads, a)
		feeds := map[*tensor.Tensor]reference.Value{}
		for i, values := range inputs {
			n := node.Inputs[i]
			feeds[n] = reference.Value{Shape: n.Shape, Data: values}
		}
		pools := node.Inputs[cellInputKeyCodes:]
		if s.host == nil {
			for _, n := range pools {
				s.host = append(s.host, reference.Value{Shape: n.Shape, Data: make([]float32, testcheck.Must(n.Shape.Elements())(t))})
				s.device = append(s.device, buffers.zeros(t, int(testcheck.Must(n.Shape.Bytes(n.Type))(t))))
			}
			for i, page := range s.table {
				s.host[4].Data[i] = float32(page)
			}
			buffers.write(t, s.device[4], int32Bytes(s.table))
		}
		device := map[*tensor.Tensor]driver.DevicePtr{}
		for i, n := range pools {
			device[n] = s.device[i]
		}
		got := testcheck.Must(cuda.executeWithDeviceFeeds(t.Context(), []*tensor.Tensor{node}, feeds, device))(t)[node].Data
		for i, n := range pools {
			feeds[n] = s.host[i]
		}
		want := testcheck.Must(reference.Execute([]*tensor.Tensor{node}, feeds))(t)[node].Data
		var peak, delta float64
		for i, v := range want {
			peak = max(peak, math.Abs(float64(v)))
			delta = max(delta, math.Abs(float64(v-got[i])))
		}
		if !(delta <= 1e-3*peak) {
			t.Fatalf("cells %v differ from reference by %g at scale %g", cells, delta, peak)
		}
		return got
	}
	step := func(first, count, second, other int) {
		t.Helper()
		var l, r, bases []uint32
		for i := range count {
			l = append(l, uint32(first+i))
			bases = append(bases, 0)
		}
		for i := range other {
			r = append(r, uint32(second+i))
			bases = append(bases, 128)
		}
		cells := slices.Clone(l)
		for _, cell := range r {
			cells = append(cells, cell+128)
		}
		var inputs, a, b [3][]float32
		for i, n := range []int{heads, kvHeads, kvHeads} {
			inputs[i] = make([]float32, (count+other)*width*n)
			for j := range inputs[i] {
				inputs[i][j] = float32(draws.NormFloat64())
			}
			a[i], b[i] = inputs[i][:count*width*n], inputs[i][count*width*n:]
		}
		got := run(&packed, cells, bases, inputs)
		want := append(run(&left, l, nil, a), run(&right, r, nil, b)...)
		if !slices.Equal(got, want) {
			t.Fatalf("packed cells %v differ from independent branches", cells)
		}
	}
	step(0, 4, 0, 2)
	for i := range 10 {
		step(4+6*i, 6, 2+i, 1)
	}
	step(64, 1, 12, 1)
	step(65, 1, 13, 1)
}
