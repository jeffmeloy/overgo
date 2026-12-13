package modeldevice

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"runtime"
	"sync/atomic"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// convertedStores are an F32, a BF16 and an F16 store on one fake device.
func convertedStores(memory deviceMemory) []*DeviceConvertedWeights {
	result := []*DeviceConvertedWeights{
		{deviceTensorStore: newDeviceTensorStore(nil, "F32 device"), storage: dtype.F32, bytesPerValue: 4, encode: encodeF32},
		{deviceTensorStore: newDeviceTensorStore(nil, "BF16 device"), storage: dtype.BF16, bytesPerValue: 2, encode: encodeBF16},
		{deviceTensorStore: newDeviceTensorStore(nil, "F16 device"), storage: dtype.F16, bytesPerValue: 2, encode: encodeF16},
	}
	for _, store := range result {
		store.mem = memory
	}
	return result
}

// convertAll loads every tensor of the file into every converted store.
func convertAll(ctx context.Context, file *gguf.File, chunk uint64, device *fakeDevice) ([]*DeviceConvertedWeights, error) {
	stores := convertedStores(device)
	loader := NewLoader(file)
	loader.chunkBytes = chunk
	for _, store := range stores {
		loader.Converted(store, file.Tensors)
	}
	return stores, loader.Load(ctx, nil)
}

// TestConvertedUploadsBoundScratchAndMatchWholeTensors holds a converting
// load to the bytes a whole-tensor conversion makes and to memory of its own
// that does not grow with the tensor. Tensors of every width and of block
// types whose blocks straddle the pass's reads convert into F32, BF16 and F16
// stores at once, through reads cut at sizes that split blocks anywhere:
// each tensor holds exactly its whole decoded values' encoding, at its own
// offset in its store's allocation. The host memory a load allocates beside
// the device's own grows by less than the tensor's file bytes when the
// tensor grows, so no load stages a whole tensor. A load cancelled within a
// tensor's conversion frees everything and stores nothing.
func TestConvertedUploadsBoundScratchAndMatchWholeTensors(t *testing.T) {
	random := rand.New(rand.NewPCG(23, 5))
	source := writeFixture(t, random, []fixtureTensor{
		{name: "a.f32", shape: []uint64{37}, kind: dtype.F32},
		{name: "b.q8", shape: []uint64{64, 5}, kind: dtype.Q8_0},
		{name: "c.f16", shape: []uint64{9, 3}, kind: dtype.F16},
		{name: "d.q6k", shape: []uint64{256, 3}, kind: dtype.Q6K},
		{name: "e.bf16", shape: []uint64{11}, kind: dtype.BF16},
		{name: "f.q4k", shape: []uint64{512}, kind: dtype.Q4K},
	}, 13, 5)
	for _, chunk := range []uint64{1, 7, 33, 211, 4096, 1 << 20} {
		t.Run(fmt.Sprint("chunk=", chunk), func(t *testing.T) {
			file, device := source.parse(t), newFakeDevice()
			stores := testcheck.Must(convertAll(t.Context(), file, chunk, device))(t)
			for _, info := range file.Tensors {
				values := testcheck.Must(model.DecodeHostTensor(info, source.payloads[info.Name]))(t).Data
				for _, store := range stores {
					value, found := store.Lookup(info.Name)
					if want := encodedAs(t, store.storage, values); !found || string(device.contents(t, value)) != string(want) {
						t.Fatalf("%s tensor %q differs from its whole decoded values' encoding (found %t)", store.kind, info.Name, found)
					}
				}
			}
			if device.liveCount() != len(stores) {
				t.Fatalf("live allocations = %d, want one for each of the %d stores", device.liveCount(), len(stores))
			}
		})
	}

	// The host memory a load allocates beside the device's own, for one Q8_0 tensor of rows rows.
	const chunk, columns = 4096, 256
	allocated := func(rows uint64) (host, file uint64) {
		source := writeFixture(t, rand.New(rand.NewPCG(rows, 3)), []fixtureTensor{{name: "w", shape: []uint64{columns, rows}, kind: dtype.Q8_0}}, 0, 0)
		parsed, device := source.parse(t), newFakeDevice()
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		_, err := convertAll(t.Context(), parsed, chunk, device)
		runtime.ReadMemStats(&after)
		testcheck.NoError(t, err)
		var held uint64
		for _, bytes := range device.live {
			held += uint64(len(bytes))
		}
		return after.TotalAlloc - before.TotalAlloc - held, parsed.Tensors[0].Size
	}
	smallHost, smallFile := allocated(64)
	largeHost, largeFile := allocated(1024)
	if largeHost > smallHost && largeHost-smallHost >= largeFile-smallFile {
		t.Fatalf("a load allocated %d host bytes for a %d-byte tensor and %d for a %d-byte one: its memory grows with the tensor",
			smallHost, smallFile, largeHost, largeFile)
	}

	// A load cancelled within a tensor's conversion frees everything and stores nothing.
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	device := newFakeDevice()
	var writes atomic.Int32
	cause := errors.New("cancelled within a conversion")
	device.onWrite = func() {
		if writes.Add(1) == 3 {
			cancel(cause)
		}
	}
	stores, err := convertAll(ctx, source.parse(t), 7, device)
	stored := 0
	for _, store := range stores {
		stored += len(store.tensors)
	}
	if !errors.Is(err, cause) && !errors.Is(err, context.Canceled) || device.liveCount() != 0 || stored != 0 {
		t.Fatalf("cancelled load = %v with %d live allocations and %d stored tensors, want the cancellation, none and none", err, device.liveCount(), stored)
	}
}
