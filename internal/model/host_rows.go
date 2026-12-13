package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"overgo/internal/gguf"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
)

// hostRowReads is the reads of a HostRows in flight at once, each a positioned read of the file the table's open
// holds: Flash-Next's cold n-gram rows took 458 us each read one after another and 5 us each 32 at a time (2,048
// rows), and a decode token's 16 took 9.5 ms and 0.51 ms. Strata's ple_reader keeps up to 256 reads in flight.
const hostRowReads = 32

// hostRowsPerPart is the fewest rows a Load gives a CPU to dequantize: a 16K prompt's 260,000 n-gram rows took about
// 30 ms on one before its read's first kernel, and a decode token's sixteen stay on the caller.
const hostRowsPerPart = 4096

// hostRowWays is the rows a cache set holds, each replaced in turn, as in
// Strata's row cache.
const hostRowWays = 8

// hostRowEmpty marks a cache way that holds no row, and hostRowMix and
// hostRowShift spread a row index over the sets (Fibonacci hashing, as
// Strata's row cache mixes its keys).
const (
	hostRowEmpty = math.MaxUint32
	hostRowMix   = 0x9E3779B97F4A7C15
	hostRowShift = 29
)

// NGramCacheRows is the rows the n-gram table's reader keeps, Strata's
// default: about 90 MB of Flash-Next's 90-byte IQ4_NL rows, of a 28.8 GB
// table no file cache keeps.
const NGramCacheRows = 1 << 20

// HostRows reads selected rows of a table from its GGUF file. A call's rows
// not yet read are read together, hostRowReads at a time: Flash-Next's decode
// read a token's sixteen n-gram rows one after another, 0.6 ms each where the
// file cache lacked them. Every read goes through the file the table's open
// holds (gguf.File.ReadTensorRange), its shard's own handle, never a path
// opened again: the rows are those of the file the open bound and its load
// verified, whatever its path names later. The rows read are kept in a
// bounded set-associative cache. A HostRows serves one call at a time.
type HostRows struct {
	file   *gguf.File
	info   gguf.TensorInfo
	layout gguf.TensorRowLayout
	mu     sync.Mutex
	// reading is the rows a prefetch is reading, each with the channel its batch closes once they are cached.
	reading map[uint32]chan struct{}
	// queued is the rows prefetches named that the prefetching reader has not taken yet, and wake starts that reader on
	// them (prefetch); prefetching counts the reader and its batches in flight, which Close waits for.
	queue       sync.Mutex
	queued      []uint32
	wake        chan struct{}
	stopped     bool
	prefetching sync.WaitGroup
	sets        uint64
	keys        []uint32
	cached      []byte
	next        []uint8
}

// Close stops the prefetching reader once the prefetches still reading are done; the file stays its open's to close.
func (h *HostRows) Close() error {
	if h == nil {
		return nil
	}
	h.queue.Lock()
	if h.wake != nil && !h.stopped {
		close(h.wake)
	}
	h.stopped = true
	h.queue.Unlock()
	h.prefetching.Wait()
	return nil
}

// NewHostRows reads info's rows through file, keeping at most cacheRows of them, none for zero.
func NewHostRows(file *gguf.File, info gguf.TensorInfo, cacheRows uint64) (*HostRows, error) {
	if file == nil {
		return nil, errors.New("host rows: GGUF file is nil")
	}
	layout, err := info.RowLayout()
	if err != nil {
		return nil, fmt.Errorf("host rows: %w", err)
	}
	if layout.BytesPerRow > uint64(math.MaxInt) || layout.ElementsPerRow > uint64(math.MaxInt) || layout.Count > hostRowEmpty {
		return nil, errors.New("host rows: rows exceed addressable memory")
	}
	rows := &HostRows{file: file, info: info, layout: layout, sets: cacheRows / hostRowWays}
	if rows.sets > uint64(math.MaxInt)/hostRowWays/layout.BytesPerRow {
		return nil, errors.New("host rows: cache exceeds addressable memory")
	}
	if rows.sets > 0 {
		rows.keys = make([]uint32, rows.sets*hostRowWays)
		for index := range rows.keys {
			rows.keys[index] = hostRowEmpty
		}
		rows.cached = make([]byte, rows.sets*hostRowWays*layout.BytesPerRow)
		rows.next = make([]uint8, rows.sets)
	}
	return rows, nil
}

// LoadHostRows dequantizes selected table entries, read once each.
func LoadHostRows(
	ctx context.Context,
	file *gguf.File,
	info gguf.TensorInfo,
	indices []uint32,
) (reference.Value, error) {
	rows, err := NewHostRows(file, info, 0)
	if err != nil {
		return reference.Value{}, err
	}
	return rows.Load(ctx, indices)
}

// Load dequantizes the rows indices names, in order.
func (h *HostRows) Load(ctx context.Context, indices []uint32) (reference.Value, error) {
	if err := ctx.Err(); err != nil {
		return reference.Value{}, err
	}
	if len(indices) == tensor.FirstOffset {
		return reference.Value{}, errors.New("host rows: row list is empty")
	}
	layout := h.layout
	if uint64(len(indices)) > math.MaxUint64/layout.ElementsPerRow || uint64(len(indices))*layout.ElementsPerRow > uint64(math.MaxInt) ||
		uint64(len(indices)) > uint64(math.MaxInt)/layout.BytesPerRow {
		return reference.Value{}, errors.New("host rows: result exceeds addressable memory")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	// Each distinct row takes a slot of storage, from the cache or the file.
	slots := make(map[uint32]int, len(indices))
	var missing []uint32
	for _, index := range indices {
		if uint64(index) >= layout.Count {
			return reference.Value{}, fmt.Errorf("host rows: row %d exceeds tensor row count %d", index, layout.Count)
		}
		if _, seen := slots[index]; !seen {
			slots[index] = len(slots)
		}
	}
	// The rows a prefetch is reading are waited for, not read again.
	for {
		var reads []chan struct{}
		for index := range slots {
			if done := h.reading[index]; done != nil && h.find(index) == nil && !slices.Contains(reads, done) {
				reads = append(reads, done)
			}
		}
		if len(reads) == 0 {
			break
		}
		h.mu.Unlock()
		for _, done := range reads {
			<-done
		}
		h.mu.Lock()
	}
	rowBytes := int(layout.BytesPerRow)
	storage := make([]byte, len(slots)*rowBytes)
	for index, slot := range slots {
		if cached := h.find(index); cached != nil {
			copy(storage[slot*rowBytes:], cached)
		} else {
			missing = append(missing, index)
		}
	}
	if err := h.read(ctx, missing, slots, storage); err != nil {
		return reference.Value{}, err
	}
	for _, index := range missing {
		h.keep(index, storage[slots[index]*rowBytes:(slots[index]+1)*rowBytes])
	}
	width := int(layout.ElementsPerRow)
	output := make([]float32, width*len(indices))
	parts := max(1, min(runtime.GOMAXPROCS(0), len(indices)/hostRowsPerPart))
	errs := make([]error, parts)
	var dequantized sync.WaitGroup
	for part := range parts {
		dequantized.Go(func() {
			for position := part * len(indices) / parts; position < (part+1)*len(indices)/parts; position++ {
				index := indices[position]
				slot := slots[index]
				if err := quant.DequantizeInto(h.info.Type, storage[slot*rowBytes:(slot+1)*rowBytes], output[position*width:(position+1)*width]); err != nil {
					errs[part] = fmt.Errorf("dequantize host row %d from %q: %w", index, h.info.Name, err)
					return
				}
			}
		})
	}
	dequantized.Wait()
	if err := errors.Join(errs...); err != nil {
		return reference.Value{}, err
	}
	shape, err := tensor.NewShape(layout.ElementsPerRow, uint64(len(indices)))
	if err != nil {
		return reference.Value{}, err
	}
	return reference.Value{Shape: shape, Data: output}, nil
}

// Prefetch starts reading the rows indices names that the cache lacks into it, and answers at once, as Strata's PLE
// table issues a token's rows as the drafter makes it (prefetch_rows): the rows join those named before and not yet
// taken, which one reader starts reading together, beside the caller and beside the batches still in flight, as
// Strata's reader keeps every row's read in flight; a Load waits for the reads of its own rows only. A batch had
// waited for the one before it: a draft token's rows came about 0.4 ms after the token, the drive's latency, for every
// token drafted before it. A reader without a cache prefetches nothing; a failed read is the next Load's to make.
func (h *HostRows) Prefetch(_ context.Context, indices []uint32) {
	if h == nil || h.sets == 0 || len(indices) == 0 {
		return
	}
	h.queue.Lock()
	if h.stopped {
		h.queue.Unlock()
		return
	}
	h.queued = append(h.queued, indices...)
	if h.wake == nil {
		h.wake = make(chan struct{}, 1)
		h.prefetching.Add(1)
		go h.prefetch()
	}
	select {
	case h.wake <- struct{}{}:
	default:
	}
	h.queue.Unlock()
}

// prefetch starts reading the rows the prefetches queue, all of them a batch, until the reader closes.
func (h *HostRows) prefetch() {
	defer h.prefetching.Done()
	for range h.wake {
		h.queue.Lock()
		indices := h.queued
		h.queued = nil
		h.queue.Unlock()
		h.mu.Lock()
		slots := make(map[uint32]int, len(indices))
		var missing []uint32
		for _, index := range indices {
			if _, seen := slots[index]; seen || uint64(index) >= h.layout.Count || h.reading[index] != nil {
				continue
			}
			if cached := h.find(index); cached != nil {
				continue
			}
			slots[index] = len(missing)
			missing = append(missing, index)
		}
		if len(missing) == 0 {
			h.mu.Unlock()
			continue
		}
		if h.reading == nil {
			h.reading = make(map[uint32]chan struct{})
		}
		done := make(chan struct{})
		for _, index := range missing {
			h.reading[index] = done
		}
		h.mu.Unlock()
		h.prefetching.Add(1)
		go h.prefetchBatch(missing, slots, done)
	}
}

// prefetchBatch reads a batch's rows outside the cache's lock, caches them and closes done.
func (h *HostRows) prefetchBatch(rows []uint32, slots map[uint32]int, done chan struct{}) {
	defer h.prefetching.Done()
	rowBytes := int(h.layout.BytesPerRow)
	storage := make([]byte, len(rows)*rowBytes)
	err := h.read(context.Background(), rows, slots, storage)
	h.mu.Lock()
	// Rows a failed read did not fill are kept by none: each reader waiting on them reads them again and meets the
	// failure itself.
	filled := err == nil
	for slot, index := range rows {
		if filled {
			h.keep(index, storage[slot*rowBytes:(slot+1)*rowBytes])
		}
		delete(h.reading, index)
	}
	h.mu.Unlock()
	close(done)
}

// read reads rows into their slots of storage, hostRowReads readers through the file; a cancelled context starts no
// further read.
func (h *HostRows) read(ctx context.Context, rows []uint32, slots map[uint32]int, storage []byte) error {
	rowBytes := h.layout.BytesPerRow
	var taken atomic.Int64
	errs := make([]error, min(hostRowReads, len(rows)))
	var group sync.WaitGroup
	for reader := range errs {
		group.Go(func() {
			for {
				next := int(taken.Add(1)) - 1
				if next >= len(rows) {
					return
				}
				if err := ctx.Err(); err != nil {
					errs[reader] = err
					return
				}
				index := rows[next]
				at := uint64(slots[index]) * rowBytes
				if err := h.file.ReadTensorRange(h.info, uint64(index)*rowBytes, storage[at:at+rowBytes]); err != nil {
					errs[reader] = fmt.Errorf("read host row %d from %q: %w", index, h.info.Name, err)
					return
				}
			}
		})
	}
	group.Wait()
	if err := errors.Join(errs...); err != nil {
		return err
	}
	return ctx.Err()
}

// set is the cache set row falls in.
func (h *HostRows) set(row uint32) uint64 {
	mixed := uint64(row) * hostRowMix
	return (mixed ^ mixed>>hostRowShift) % h.sets
}

// find returns row's cached bytes, nil where the cache lacks it.
func (h *HostRows) find(row uint32) []byte {
	if h.sets == 0 {
		return nil
	}
	set := h.set(row)
	for way := set * hostRowWays; way < (set+1)*hostRowWays; way++ {
		if h.keys[way] == row {
			return h.cached[way*h.layout.BytesPerRow : (way+1)*h.layout.BytesPerRow]
		}
	}
	return nil
}

// keep caches row's bytes in the next way of its set.
func (h *HostRows) keep(row uint32, bytes []byte) {
	if h.sets == 0 {
		return
	}
	set := h.set(row)
	way := set*hostRowWays + uint64(h.next[set])
	h.next[set] = uint8((uint64(h.next[set]) + 1) % hostRowWays)
	h.keys[way] = row
	copy(h.cached[way*h.layout.BytesPerRow:], bytes)
}
