//go:build cudatest

package executor

import (
	"context"
	"encoding/binary"
	"errors"
	"maps"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// TestKVStreamMatchesResident is Strata's src/kernels/kv_stream_parity.cpp for its int8 pools, transcribed: a
// synthetic sequence decoded twice, into a fully resident pool behind the identity page table and into a streamed
// layer (the host copy and a VRAM slot pool too small for the sequence, so it evicts all along), and every few cells
// a batch of one to eight queries, each with a selection shaped like the indexer's (whole 4-cell blocks, one partial
// block, the tail block, half of them recent), attended in both with the resolve before the streamed attention.
// The attention outputs are bitwise equal, the residency map inverts itself after every call, and no call overflows
// while the counters add up with misses among the lookups.
func TestKVStreamMatchesResident(t *testing.T) {
	t.Run("whole window", func(t *testing.T) { checkKVStream(t, 40000, 8*516+700, 8) })
	t.Run("one at a time", func(t *testing.T) { checkKVStream(t, 12000, 1024, 1) })
	t.Run("two at a time", func(t *testing.T) { checkKVStream(t, 12000, 1028, 2) })
}

type kvStreamFixture struct {
	resident, ring strataAttentionPools
	host           strataKVPools
	stream         strataKVStreamMap
	geometry       strataKVGeometry
}

type kvStreamCounters struct {
	misses, lookups, calls int64
}

func (fx kvStreamFixture) counters(t *testing.T, d *strataDevice) kvStreamCounters {
	t.Helper()
	ctl := d.read(t, fx.stream.ctl, 4*strataStreamControlInts)
	if binary.LittleEndian.Uint32(ctl[12:]) != 0 {
		t.Fatal("ring overflow")
	}
	return kvStreamCounters{
		misses:  int64(binary.LittleEndian.Uint64(ctl[16:])),
		lookups: int64(binary.LittleEndian.Uint64(ctl[24:])),
		calls:   int64(binary.LittleEndian.Uint64(ctl[32:])),
	}
}

func (c kvStreamCounters) since(old kvStreamCounters) kvStreamCounters {
	return kvStreamCounters{c.misses - old.misses, c.lookups - old.lookups, c.calls - old.calls}
}

func newKVStreamFixture(t *testing.T, buffers *strataDevice, blocks, slots int) kvStreamFixture {
	geometry := strataKVGeometry{kvHeads: strataKVHeads, headDim: strataHeadWidth, pageSize: strataPageCells}
	codes, scales := strataStreamRunBytes(geometry)
	pools := func(pages int) strataKVPools {
		return strataKVPools{
			key: buffers.zeros(t, pages*int(codes)), value: buffers.zeros(t, pages*int(codes)),
			keyScale: buffers.zeros(t, pages*int(scales)), valueScale: buffers.zeros(t, pages*int(scales)),
		}
	}
	resident, slotPools := pools(blocks), pools(slots)
	// The host copy: pinned, device-mapped memory at the identity layout.
	var hostBuffers [][]byte
	host := strataKVPools{}
	for _, target := range []*driver.DevicePtr{&host.key, &host.value, &host.keyScale, &host.valueScale} {
		bytes := blocks * int(codes)
		if target == &host.keyScale || target == &host.valueScale {
			bytes = blocks * int(scales)
		}
		buffers.do(t, func(state *device.State) error {
			data, pointer, err := state.Driver.MemHostAlloc(uint64(bytes))
			clear(data)
			hostBuffers = append(hostBuffers, data)
			*target = pointer
			return err
		})
	}
	t.Cleanup(func() {
		testcheck.NoError(t, buffers.cuda.worker.Do(context.WithoutCancel(t.Context()), func(state *device.State) error {
			for _, data := range hostBuffers {
				if err := state.Driver.MemFreeHost(data); err != nil {
					return err
				}
			}
			return nil
		}))
	})
	identity := make([]int32, blocks)
	for block := range identity {
		identity[block] = int32(block)
	}
	identityTable := buffers.upload(t, int32Bytes(identity))
	stream := strataKVStreamMap{
		table: buffers.zeros(t, 4*blocks), slotBlock: buffers.zeros(t, 4*slots), slotStamp: buffers.zeros(t, 4*slots),
		slotRef: buffers.zeros(t, 4*slots), missBlock: buffers.zeros(t, 4*slots), missSlot: buffers.zeros(t, 4*slots),
		ctl: buffers.zeros(t, 4*strataStreamControlInts), blocks: int64(blocks), slots: int64(slots),
	}
	buffers.run(t, func(state *device.State, functions functionSet) error {
		return launchStrataKVStreamReset(state, functions, stream)
	})
	return kvStreamFixture{
		resident: strataAttentionPools{kv: resident, table: identityTable},
		ring:     strataAttentionPools{kv: slotPools, table: stream.table},
		stream:   stream, host: host, geometry: geometry,
	}
}

func checkKVStream(t *testing.T, cells, slots, batchRows int) {
	blocks := (cells + strataPageCells - 1) / strataPageCells
	const (
		queriesMost   = 8
		batchEvery    = 131
		spikeEvery    = 17
		spike         = 30
		recentBlocks  = 2048
		decisionCoins = 2
	)
	buffers := newStrataDevice(t, newFixtureExecutor(t))
	defer buffers.release(t)
	capacity := strataSelectionWidth(strataTopKMaxCells)
	fixture := newKVStreamFixture(t, buffers, blocks, slots)
	stream, host, geometry := fixture.stream, fixture.host, fixture.geometry

	kvValues := strataKVHeads * strataHeadWidth
	queryValues := strataQueryHeads * strataHeadWidth
	// One upload a cell: its keys, its values and its step record.
	step := buffers.zeros(t, 4*(2*kvValues+tensor.QSAStepWords))
	keys, values := step, step+driver.DevicePtr(4*kvValues)
	record := values + driver.DevicePtr(4*kvValues)
	ids := buffers.zeros(t, 4*queriesMost*int(capacity))
	steps := buffers.zeros(t, 4*queriesMost*tensor.QSAStepWords)
	queries := buffers.zeros(t, 4*queriesMost*queryValues)
	scratch := buffers.zeros(t, 4*queriesMost*int(strataAttentionScratchFloats(capacity, strataQueryHeads)))
	residentOut, streamedOut := buffers.zeros(t, 4*queriesMost*queryValues), buffers.zeros(t, 4*queriesMost*queryValues)

	draws := rand.New(rand.NewPCG(7, 11))
	normal := func(scale float64) float32 { return float32(draws.NormFloat64() * scale) }
	batches, widest := 0, 0
	for position := range cells {
		upload := make([]float32, 2*kvValues)
		for index := range kvValues {
			scale := 1.0
			if position%spikeEvery == 0 {
				scale = spike
			}
			upload[index], upload[kvValues+index] = normal(scale), normal(1)
		}
		held := int32(position + 1)
		data := append(float32Bytes(upload), int32Bytes([]int32{int32(position), held, held / strataPageCells, 0})...)
		buffers.write(t, step, data)
		buffers.run(t, func(state *device.State, functions functionSet) error {
			if err := launchStrataKVAppend(state, functions, fixture.resident.kv, strataKVPools{}, fixture.resident.table, record, keys, values, geometry, true); err != nil {
				return err
			}
			return launchStrataKVAppend(state, functions, fixture.ring.kv, host, stream.table, record, keys, values, geometry, true)
		})
		if position%batchEvery != batchEvery-1 && position != cells-1 {
			continue
		}
		// A batch: queryCount queries at the last positions, as a verify window, each with its own selection.
		queryCount := 1 + draws.IntN(queriesMost)
		selected := make([]int32, queriesMost*int(capacity))
		records := make([]int32, queriesMost*tensor.QSAStepWords)
		pages := map[int32]bool{}
		for query := range queryCount {
			at := max(0, position-(queryCount-1-query))
			held := int64(at + 1)
			width := min(held, capacity)
			selection := streamSelection(held, width, draws, recentBlocks, decisionCoins)
			if int64(len(selection)) != width {
				t.Fatalf("selection of %d cells, want %d", len(selection), width)
			}
			copy(selected[query*int(capacity):], selection)
			for _, id := range selection {
				pages[id/strataPageCells] = true
			}
			copy(records[query*tensor.QSAStepWords:], []int32{int32(at), int32(held), int32(held / strataPageCells), int32(width)})
		}
		queryData := make([]float32, queriesMost*queryValues)
		for index := range queryData {
			queryData[index] = normal(1)
		}
		buffers.write(t, ids, int32Bytes(selected))
		buffers.write(t, steps, int32Bytes(records))
		buffers.write(t, queries, float32Bytes(queryData))
		buffers.run(t, func(state *device.State, functions functionSet) error {
			if err := launchStrataDecodeAttention(state, functions, queries, fixture.resident,
				ids, steps, capacity, strataKVHeads, strataPageCells, scratch, residentOut, int64(queryCount), true); err != nil {
				return err
			}
			return launchQSADecode(state, functions, queries, fixture.ring,
				stream, host, ids, steps, capacity, scratch, streamedOut, int64(queryCount))
		})
		bytes := 4 * queryCount * queryValues
		if !slices.Equal(buffers.read(t, residentOut, bytes), buffers.read(t, streamedOut, bytes)) {
			t.Fatalf("position %d, %d queries: the streamed attention differs from the resident one", position, queryCount)
		}
		// The map inverts itself.
		table := int32s(buffers.read(t, stream.table, 4*blocks))
		slotBlocks := int32s(buffers.read(t, stream.slotBlock, 4*slots))
		for block, slot := range table {
			if slot < -1 || slot >= int32(slots) || slot >= 0 && slotBlocks[slot] != int32(block) {
				t.Fatalf("position %d: the map is broken at block %d (table %d)", position, block, slot)
			}
		}
		for slot, block := range slotBlocks {
			if block >= 0 && table[block] != int32(slot) {
				t.Fatalf("position %d: slot %d holds block %d, which the table does not name", position, slot, block)
			}
		}
		batches += (queryCount + batchRows - 1) / batchRows
		widest = max(widest, len(pages))
	}
	if batchRows < queriesMost && widest <= slots {
		t.Fatalf("the widest selection of %d pages never exceeded %d slots", widest, slots)
	}
	counters := fixture.counters(t, buffers)
	misses, lookups, calls := counters.misses, counters.lookups, counters.calls
	t.Logf("%d slots, up to %d distinct pages per window, %d batches, %d block lookups, %d misses (%.1f%% hit)", slots, widest, batches, lookups, misses, 100*float64(lookups-misses)/float64(lookups))
	if calls != int64(batches) || misses == 0 || misses >= lookups {
		t.Fatalf("the counters: %d calls of %d batches, %d misses of %d lookups", calls, batches, misses, lookups)
	}
}

// streamSelection is the parity program's selection(): ascending cells of held, width of them - whole blocks, half
// drawn from the recent blocks, one block taken in part, and the tail block's cells.
func streamSelection(held, width int64, draws *rand.Rand, recentBlocks int64, coins int) []int32 {
	ids := make([]int32, 0, width)
	if held <= width {
		for cell := range held {
			ids = append(ids, int32(cell))
		}
		return ids
	}
	completed := held / strataPageCells
	tail := held - completed*strataPageCells
	whole, part := (width-tail)/strataPageCells, (width-tail)%strataPageCells
	want := whole
	if part != 0 {
		want++
	}
	chosen := map[int64]bool{}
	for int64(len(chosen)) < want {
		if draws.IntN(coins) == 0 {
			chosen[max(0, completed-recentBlocks)+draws.Int64N(min(recentBlocks, completed))] = true
		} else {
			chosen[draws.Int64N(completed)] = true
		}
	}
	ordered := make([]int64, 0, len(chosen))
	for block := range chosen {
		ordered = append(ordered, block)
	}
	slices.Sort(ordered)
	partial := int64(-1)
	if part != 0 {
		partial = ordered[draws.IntN(len(ordered))]
	}
	for _, block := range ordered {
		take := int64(strataPageCells)
		if block == partial {
			take = part
		}
		for cell := range take {
			ids = append(ids, int32(block*strataPageCells+cell))
		}
	}
	for cell := completed * strataPageCells; cell < held; cell++ {
		ids = append(ids, int32(cell))
	}
	slices.Sort(ids)
	return ids
}

// launchStrataKVStreamReset is kv_stream_reset: every block evicted, every slot free, the control ints zero, on its
// 128 blocks of 256 threads. The runtime writes a reset map from the host when it allocates a streamed state.
func launchStrataKVStreamReset(state *device.State, functions functionSet, stream strataKVStreamMap) error {
	blocks, threads := uint32(128), uint32(256)
	return launchGridABI(state, functions[kernelStrataKvStreamReset],
		driver.Dim3{X: blocks, Y: 1, Z: 1}, driver.Dim3{X: threads, Y: 1, Z: 1},
		&stream.table, &stream.slotBlock, &stream.slotStamp, &stream.slotRef, &stream.ctl, &stream.blocks, &stream.slots)
}

func int32s(data []byte) []int32 {
	values := make([]int32, len(data)/4)
	for index := range values {
		values[index] = int32(binary.LittleEndian.Uint32(data[4*index:]))
	}
	return values
}

// readSelected consumes each batch before the next resolve can evict its pages.
// Even perfect history cannot relax the bound on writes to the miss lists.
func (fx kvStreamFixture) readSelected(s *device.State, f functionSet, q, ids, steps, out driver.DevicePtr, rows int64) error {
	width := qsaSelectionCapacity()
	limit := fx.stream.queryLimit(width)
	if limit < 1 {
		return errors.New("no streamed selection fits")
	}
	for start := int64(0); start < rows; start += limit {
		count := min(limit, rows-start)
		sel := ids + driver.DevicePtr(start*width*i32Bytes)
		rec := steps + driver.DevicePtr(start*tensor.QSAStepWords*i32Bytes)
		if err := launchStrataKVStreamResolve(s, f, fx.stream, fx.ring.kv, fx.host, sel, rec, count, width, fx.geometry); err != nil {
			return err
		}
		offset := driver.DevicePtr(start * tensor.QSAQueryHeads * tensor.QSAHeadWidth * f32Bytes)
		if err := launchStrataPromptAttention(s, f, q+offset, fx.ring, sel, rec, width, fx.geometry.kvHeads, fx.geometry.pageSize, out+offset, count); err != nil {
			return err
		}
	}
	return nil
}

type qsaReadCase struct {
	name              string
	first, n, classes int64
}

// TestQSAStreamedPromptBoundary charges the next decode to both prompt paths.
// The host knows only the shape. A disjoint selection can miss every page
// and evict the entire next selection even if that selection was hot.
func TestQSAStreamedPromptBoundary(t *testing.T) {
	checkQSAReadCosts(t, []qsaReadCase{
		{"short", 8321, 4, 4}, {"half", 32897, 8, 8}, {"close", 32897, 14, 14},
		{"full", 32897, 15, 15}, {"long", 65665, 15, 15},
	}, false)
}

// TestQSAReadCostByResidency replays both continuations of the same history.
// Read counters outside both timed arms. This estimates what a free signal
// could buy before spending any launches or changing the captured graph.
func TestQSAReadCostByResidency(t *testing.T) {
	const first = strataTopKMaxCells + 32*tensor.QSABlockCells + 1
	checkQSAReadCosts(t, []qsaReadCase{
		{"short-shared", first, 8, 1}, {"short-disjoint", first, 8, 8},
		{"shared", first, qsaSelectionBatch, 1}, {"overflow", first, qsaSelectionBatch, strataTopKMaxCells / tensor.QSABudget},
	}, true)
}

// priorReads prepares two consecutive, legal selections of the existing prefix.
// Only the second resolve's deltas can predict the next read. Both continuations
// see identical counters, including when the query pattern abruptly reverses.
func (fx kvStreamFixture) priorReads(t *testing.T, d *strataDevice, first int64, mode string) func() kvStreamCounters {
	const page = tensor.QSABlockCells
	width := qsaSelectionCapacity()
	classes := fx.stream.slots / (tensor.QSABudget / page)
	rows := classes / 2
	end := first
	if mode == "staged" {
		end -= classes
	}
	if rows < 2 || tensor.QSAStreamNeedsStage(uint32(end-2*rows), uint32(rows), uint32(fx.stream.slots)) {
		t.Fatal("prefix must admit two single resolves")
	}
	ids := make([]int32, 2*rows*width)
	steps := make([]int32, 2*rows*tensor.QSAStepWords)
	for i := range 2 * rows {
		held := end - 2*rows + i + 1
		copy(steps[i*tensor.QSAStepWords:], []int32{int32(held - 1), int32(held), int32(held / page), int32(width)})
		// The shared prefix revisits the same pages. In the other prefix
		// each query reads its own residue class. Both include the causal tail.
		class := int64(0)
		if mode == "spread" {
			class = i
		}
		old := width - held%page
		for j := range width {
			cell := (j/page*classes+class)*page + j%page
			if j >= old {
				cell = held - (width - j)
			} else if cell >= held-held%page {
				t.Fatal("prefix selection reached the tail")
			}
			ids[i*width+j] = int32(cell)
		}
	}
	sel, rec := d.upload(t, int32Bytes(ids)), d.upload(t, int32Bytes(steps))
	return func() kvStreamCounters {
		var before kvStreamCounters
		for part := range int64(2) {
			if part == 1 {
				before = fx.counters(t, d)
			}
			d.run(t, func(s *device.State, f functionSet) error {
				return launchStrataKVStreamResolve(s, f, fx.stream, fx.ring.kv, fx.host,
					sel+driver.DevicePtr(part*rows*width*i32Bytes), rec+driver.DevicePtr(part*rows*tensor.QSAStepWords*i32Bytes), rows, width, fx.geometry)
			})
		}
		after := fx.counters(t, d)
		delta := after.since(before)
		if before.calls != 1 || delta.calls != 1 || delta.lookups != before.lookups || delta.lookups == 0 ||
			(mode == "spread") != (delta.misses >= rows*(tensor.QSABudget/page)) {
			t.Fatalf("%s prefix counters before %+v delta %+v", mode, before, delta)
		}
		if mode == "staged" {
			// A stage leaves the counters looking current. Its bytes are
			// already in the fixture's host pool, and it does no resolve.
			d.run(t, func(s *device.State, f functionSet) error {
				return launchStrataKVStage(s, f, fx.host, fx.resident.kv, (end+page-1)/page, fx.geometry)
			})
			if fx.counters(t, d) != after {
				t.Fatal("staging touched the ring")
			}
			return kvStreamCounters{}
		}
		return delta
	}
}

func checkQSAReadCosts(t *testing.T, cases []qsaReadCase, replay bool) {
	const (
		rounds = 4
		page   = tensor.QSABlockCells
		slots  = strataTopKMaxCells / page
		blocks = 2*slots + 64
		stride = blocks + tensor.QSAPooledSpare
		kv     = tensor.QSAKeyValueHeads * tensor.QSAHeadWidth
		row    = tensor.QSAQueryHeads * tensor.QSAHeadWidth * 4
		index  = tensor.QSAIndexerWidth
		query  = index * tensor.QSAIndexerHeads
		step   = tensor.QSAStepWords * 4
	)
	d := newStrataDevice(t, newFixtureExecutor(t))
	defer d.release(t)
	fx := newKVStreamFixture(t, d, blocks, slots)
	stream, geo := fx.stream, fx.geometry
	width := qsaSelectionCapacity()
	maxPages := tensor.QSASelectionPages(width)
	codes, scales := strataStreamRunBytes(geo)
	draws := rand.New(rand.NewPCG(slots, blocks))
	random := func(n int64) driver.DevicePtr { return d.upload(t, driver.Bytes(normalDraws(draws, uint64(n)))) }
	keys, values := random(blocks*page*kv), random(blocks*page*kv)
	d.run(t, func(s *device.State, f functionSet) error {
		return launchStrataPrefillKVAppend(s, f, keys, values, 0, blocks*page, stream.table, fx.ring.kv, fx.host, strataKVPools{}, geo)
	})
	dead := d.zeros(t, index*4)
	scratch := d.zeros(t, int(strataAttentionScratchFloats(width, tensor.QSAQueryHeads))*4)
	type costs struct {
		fixed                           [2]int64
		shape, predicted, best, choices int64
	}
	byRows := map[int64]costs{}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			first, n := tc.first, tc.n
			prior := (first + page - 1) / page
			bound := (n + 1) * maxPages
			limit := stream.queryLimit(width)
			if limit < 1 || !replay && n > limit {
				t.Fatal("fixture exceeds one resolve")
			}
			// Each query picks one residue class of old pages.
			// The decode instead wants the most recent completed pages.
			period := tc.classes
			if replay {
				// Keep keys, values, head queries and pooled keys identical
				// across continuations. Only the indexer queries change.
				draws = rand.New(rand.NewPCG(uint64(first), uint64(n)))
				period = slots / (tensor.QSABudget / page)
			}
			pooled := make([]float32, stride*index)
			for b := range int64(stride) {
				pooled[b*index+b%period] = float32(stride - b)
				pooled[b*index+period] = float32(b + 1)
			}
			queries := make([]float32, (n+1)*query)
			records := make([]int32, (n+1)*tensor.QSAStepWords)
			for i := range n + 1 {
				channel := i % tc.classes
				if i == n {
					channel = period
				}
				queries[i*query+channel] = 1
				held := int32(first + i + 1)
				copy(records[i*tensor.QSAStepWords:], []int32{held - 1, held, held / page, int32(width)})
			}
			pool, iq := d.upload(t, driver.Bytes(pooled)), d.upload(t, driver.Bytes(queries))
			q := random((n + 1) * row / 4)
			k, v := random((n+1)*kv), random((n+1)*kv)
			steps := d.upload(t, int32Bytes(records))
			ids, scores := d.zeros(t, int((n+1)*width*4)), d.zeros(t, int(n*stride*4))
			out := d.zeros(t, int((n+1)*row))
			run := func(selected bool) {
				d.run(t, func(s *device.State, f functionSet) error {
					var stage strataKVPools
					if !selected {
						stage = fx.resident.kv
						if err := launchStrataKVStage(s, f, fx.host, stage, prior, geo); err != nil {
							return err
						}
					}
					if err := launchStrataPrefillKVAppend(s, f, k, v, first, n, stream.table, fx.ring.kv, fx.host, stage, geo); err != nil {
						return err
					}
					active := (first+n)/page + 1
					if err := launchQSAPromptSelection(s, f, pool, dead, iq, steps, n, stride, active, scores, ids); err != nil {
						return err
					}
					if selected {
						if err := fx.readSelected(s, f, q, ids, steps, out, n); err != nil {
							return err
						}
					} else if err := launchStrataPromptAttention(s, f, q, fx.resident, ids, steps, width, geo.kvHeads, page, out, n); err != nil {
						return err
					}
					rec, off := steps+driver.DevicePtr(n*step), driver.DevicePtr(n*kv*4)
					if err := launchStrataKVAppend(s, f, fx.ring.kv, fx.host, stream.table, rec, k+off, v+off, geo, true); err != nil {
						return err
					}
					if err := launchStrataBlockScores(s, f, pool, dead, iq+driver.DevicePtr(n*query*4), rec, 1, stride, scores, -1); err != nil {
						return err
					}
					nextIDs := ids + driver.DevicePtr(n*width*i32Bytes)
					if err := launchStrataBlockTopK(s, f, scores, rec, 1, stride, width, nextIDs, -1); err != nil {
						return err
					}
					next := driver.DevicePtr(n * row)
					return launchQSADecode(s, f, q+next, fx.ring, stream, fx.host, nextIDs, rec, width, scratch, out+next, 1)
				})
			}
			// Resolve the recent pages newest group first, so a full ring
			// starts its clock sweep on pages the next decode will need.
			const group = tensor.QSABudget / page
			groups := min(slots, first/page) / group
			recent := make([]int32, groups*tensor.QSABudget)
			for g := range groups {
				for i := range tensor.QSABudget {
					recent[g*tensor.QSABudget+int64(i)] = int32((first/page-(g+1)*group)*page + int64(i))
				}
			}
			hot := d.upload(t, int32Bytes(recent))
			record := d.upload(t, int32Bytes([]int32{0, 0, 0, tensor.QSABudget}))
			prepare := func(mode string) {
				d.run(t, func(s *device.State, f functionSet) error {
					if err := launchStrataKVStreamReset(s, f, stream); err != nil {
						return err
					}
					if mode == "recent" {
						for g := range groups {
							if err := launchStrataKVStreamResolve(s, f, stream, fx.ring.kv, fx.host, hot+driver.DevicePtr(g*tensor.QSABudget*4), record, 1, tensor.QSABudget, geo); err != nil {
								return err
							}
						}
					}
					return nil
				})
				if mode == "warm" {
					run(true)
				}
			}
			prepare("cold")
			run(false)
			want := d.read(t, out, int((n+1)*row))
			poison := slices.Repeat([]byte{0xff}, len(want))
			t.Logf("%d old pages, %d rows, conservative %d page bound including next decode, within old copy %t, %d B/page", prior, n, bound, bound < prior, 2*(codes+scales))
			modes := []string{"cold", "warm", "recent"}
			if replay {
				modes = []string{"cold", "shared", "spread", "staged"}
				pages := map[int32]bool{}
				for i, id := range int32s(d.read(t, ids, int(n*width*4))) {
					if id < 0 || int64(id) >= first+int64(i)/width+1 {
						t.Fatalf("noncausal ID %d at %d", id, i)
					}
					pages[id/page] = true
				}
				if (len(pages) > slots) != (tc.classes*group >= slots) {
					t.Fatalf("unexpected union of %d pages in %d slots", len(pages), slots)
				}
				t.Logf("%d distinct prompt pages, %d ordered batches", len(pages), (n+limit-1)/limit)
			}
			incumbent := 0
			if !tensor.QSAStreamNeedsStage(uint32(first), uint32(n), slots) {
				incumbent = 1
			}
			for _, mode := range modes {
				var history func() kvStreamCounters
				if replay && mode != "cold" {
					history = fx.priorReads(t, d, first, mode)
				}
				var total [2]int64
				var signal kvStreamCounters
				pick := incumbent
				for round := range rounds {
					var ns, pages [2]int64
					for j := range 2 {
						arm := (round + j) % 2
						prepare(mode)
						if history != nil {
							delta := history()
							if round == 0 && j == 0 {
								signal = delta
								// Project the previous miss fraction onto the next
								// lookup bound and charge a cold decode. No current IDs.
								if delta.lookups > 0 && delta.misses*n*maxPages < (prior-maxPages)*delta.lookups {
									pick = 1
								}
							} else if delta != signal {
								t.Fatalf("%s history changed from %+v to %+v", mode, signal, delta)
							}
						}
						d.write(t, out, poison)
						before := fx.counters(t, d)
						if mode == "cold" && before != (kvStreamCounters{}) {
							t.Fatalf("reset retained counters %+v", before)
						}
						stats := testcheck.Must(d.cuda.worker.ExecutionStats())(t)
						start := time.Now()
						run(arm == 1)
						ns[arm] = time.Since(start).Nanoseconds()
						total[arm] += ns[arm]
						after := testcheck.Must(d.cuda.worker.ExecutionStats())(t)
						if after.ComputeStreamSynchronizations-stats.ComputeStreamSynchronizations != 1 ||
							after.DeviceToHostBytes != stats.DeviceToHostBytes || after.HostToDeviceBytes != stats.HostToDeviceBytes {
							t.Fatal("extra synchronization or host transfer inside a read")
						}
						delta := fx.counters(t, d).since(before)
						if delta.calls != 1+int64(arm)*((n+limit-1)/limit) || delta.lookups < (1+int64(arm)*n)*group ||
							delta.lookups > (1+int64(arm)*n)*maxPages || delta.misses < 0 || delta.misses > delta.lookups {
							t.Fatalf("arm %d unexpected resolve counts %+v", arm, delta)
						}
						pages[arm] = delta.misses
						if arm == 0 {
							pages[arm] += prior
						}
						if !slices.Equal(d.read(t, out, len(want)), want) {
							t.Fatalf("%s arm %d changed prompt or decode", mode, arm)
						}
					}
					if pages[1] > bound || pages[0] < prior || mode == "cold" && pages[1] < tc.classes*group || mode == "warm" && bound <= slots && pages[1] != 0 {
						t.Fatalf("%s: staged and selected pages %v, bound %d", mode, pages, bound)
					}
					t.Logf("%s round %d ns: staged %d selected %d, pages %d/%d", mode, round, ns[0], ns[1], pages[0], pages[1])
				}
				if replay {
					if (pick != incumbent) != (mode == "shared" && n > limit) {
						t.Fatalf("unexpected switch for %s with %d rows and history %+v", mode, n, signal)
					}
					t.Logf("%s prior %+v, predict selected %t, excess over faster arm %d ns", mode, signal, pick == 1, total[pick]-min(total[0], total[1]))
					c := byRows[n]
					for arm := range total {
						c.fixed[arm] += total[arm]
					}
					c.shape += total[incumbent]
					c.predicted += total[pick]
					c.best += min(total[0], total[1])
					c.choices++
					byRows[n] = c
				}
			}
		})
	}
	for _, n := range slices.Sorted(maps.Keys(byRows)) {
		c := byRows[n]
		fixed := min(c.fixed[0], c.fixed[1])
		reads := float64(rounds * c.choices)
		t.Logf("%d rows, %d continuations x %d pairs, total ns: staged %d selected %d incumbent %d perfect choice %d free prediction %d",
			n, c.choices, rounds, c.fixed[0], c.fixed[1], c.shape, c.best, c.predicted)
		t.Logf("%d rows, savings over best fixed per read including decode: perfect %.1f ns, prior counters %.1f ns before observation and switching costs",
			n, float64(fixed-c.best)/reads, float64(fixed-c.predicted)/reads)
	}
}
