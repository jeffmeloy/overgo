package modeldevice

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/quant"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// fakeDevice stands in for device memory: it keeps every live allocation's
// bytes, rejects a write that leaves its allocation and a free of what is not
// live, and can fail the nth allocation or write.
type fakeDevice struct {
	mu        sync.Mutex
	next      driver.DevicePtr
	live      map[driver.DevicePtr][]byte
	allocs    int
	writes    int
	failAlloc int // the allocation that fails with an out-of-memory error; 0 for none
	maxLive   int // physical allocation slots, independent of the logical byte limit; 0 is unlimited
	failWrite int // the write that fails; 0 for none
	onWrite   func()
}

func newFakeDevice() *fakeDevice {
	return &fakeDevice{next: 0x10000, live: make(map[driver.DevicePtr][]byte)}
}

func (d *fakeDevice) alloc(_ context.Context, size uint64) (driver.DevicePtr, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.allocs++
	if d.allocs == d.failAlloc || d.maxLive > 0 && len(d.live) >= d.maxLive {
		return 0, &driver.ResultError{Operation: "injected allocation", Code: 2}
	}
	pointer := d.next
	d.next += driver.DevicePtr(size) + 512
	d.live[pointer] = make([]byte, size)
	return pointer, nil
}

func (d *fakeDevice) write(_ context.Context, destination driver.DevicePtr, data []byte) error {
	d.mu.Lock()
	onWrite := d.onWrite
	d.writes++
	failed := d.writes == d.failWrite
	d.mu.Unlock()
	if onWrite != nil {
		onWrite()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if failed {
		return errors.New("injected write failure")
	}
	for base, held := range d.live {
		if destination >= base && uint64(destination-base)+uint64(len(data)) <= uint64(len(held)) {
			copy(held[destination-base:], data)
			return nil
		}
	}
	return fmt.Errorf("write of %d bytes at %#x leaves every allocation", len(data), uint64(destination))
}

func (d *fakeDevice) free(_ context.Context, pointers []driver.DevicePtr) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	var errs []error
	for _, pointer := range pointers {
		if _, live := d.live[pointer]; !live {
			errs = append(errs, fmt.Errorf("free of %#x, which is not live", uint64(pointer)))
		}
		delete(d.live, pointer)
	}
	return errors.Join(errs...)
}

func (d *fakeDevice) liveCount() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.live)
}

func (d *fakeDevice) contents(t *testing.T, value DeviceTensor) []byte {
	t.Helper()
	d.mu.Lock()
	defer d.mu.Unlock()
	// A tensor lies at its pointer within a live allocation, alone or among its store's others.
	size := cmp.Or(value.Size, value.Info.Size)
	for base, held := range d.live {
		if value.Pointer >= base && uint64(value.Pointer-base)+size <= uint64(len(held)) {
			return slices.Clone(held[value.Pointer-base:][:size])
		}
	}
	t.Fatalf("tensor %q is not live", value.Info.Name)
	return nil
}

// stores are the three stores a resident load fills, on one fake device.
type stores struct {
	raw       *DeviceWeights
	f32, bf16 *DeviceConvertedWeights
}

func newStores(memory deviceMemory) stores {
	result := stores{
		raw: &DeviceWeights{deviceTensorStore: newDeviceTensorStore(nil, "device")},
		f32: &DeviceConvertedWeights{
			deviceTensorStore: newDeviceTensorStore(nil, "F32 device"),
			storage:           dtype.F32, bytesPerValue: 4, encode: encodeF32,
		},
		bf16: &DeviceConvertedWeights{
			deviceTensorStore: newDeviceTensorStore(nil, "BF16 device"),
			storage:           dtype.BF16, bytesPerValue: 2, encode: encodeBF16,
		},
	}
	result.raw.mem, result.f32.mem, result.bf16.mem = memory, memory, memory
	return result
}

func (s stores) loaded() int {
	count := 0
	for _, store := range []*deviceTensorStore{s.raw.deviceTensorStore, s.f32.deviceTensorStore, s.bf16.deviceTensorStore} {
		count += len(store.tensors)
	}
	return count
}

// fixtureTensor is one tensor of a fixture file and where its bytes go.
type fixtureTensor struct {
	name  string
	shape []uint64
	kind  dtype.Type
	raw   bool // upload as stored
	f32   bool // convert into the F32 store
	bf16  bool // convert into the BF16 store
}

// fixture is a serialized GGUF with the payload each tensor holds.
type fixture struct {
	data     []byte
	tensors  []fixtureTensor
	payloads map[string][]byte
}

func randomBytes(random *rand.Rand, size uint64) []byte {
	data := make([]byte, size)
	for index := range data {
		data[index] = byte(random.Uint32())
	}
	return data
}

// writeFixture serializes the tensors, in order, with random payloads, a note
// of the given length in the metadata, and trailing bytes after the data.
func writeFixture(t *testing.T, random *rand.Rand, tensors []fixtureTensor, noteBytes, trailing int) fixture {
	t.Helper()
	inputs := make([]gguf.TensorData, len(tensors))
	payloads := make(map[string][]byte, len(tensors))
	for index, spec := range tensors {
		info := testcheck.Must(gguf.NewTensorInfo(spec.name, spec.kind, spec.shape))(t)
		payloads[spec.name] = randomBytes(random, info.Size)
		inputs[index] = gguf.TensorData{Name: spec.name, Shape: spec.shape, Type: spec.kind, Data: bytes.NewReader(payloads[spec.name])}
	}
	metadata := []gguf.Metadata{
		{Key: "general.name", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "load fixture"}},
		{Key: "fixture.note", Value: gguf.Value{Type: gguf.ValueTypeString, Data: string(randomBytes(random, uint64(noteBytes)))}},
	}
	var buffer bytes.Buffer
	testcheck.NoError(t, gguf.Write(&buffer, metadata, inputs, gguf.WriteOptions{}))
	buffer.Write(randomBytes(random, uint64(trailing)))
	return fixture{data: buffer.Bytes(), tensors: tensors, payloads: payloads}
}

func (f fixture) parse(t *testing.T) *gguf.File {
	t.Helper()
	file := testcheck.Must(gguf.Parse(bytes.NewReader(f.data), uint64(len(f.data)), gguf.DefaultOptions()))(t)
	return file
}

// route registers the fixture's routes on a loader over the stores, in file order.
func (f fixture) route(loader *Loader, s stores, file *gguf.File) {
	f.routeShuffled(loader, s, file, nil)
}

// routeShuffled registers them in an order drawn from random, when given: the
// pass lays the tensors out in file order whatever order they were routed in.
func (f fixture) routeShuffled(loader *Loader, s stores, file *gguf.File, random *rand.Rand) {
	var raw, f32, bf16 []gguf.TensorInfo
	for _, spec := range f.tensors {
		info, _ := file.Tensor(spec.name)
		if spec.raw {
			raw = append(raw, info)
		}
		if spec.f32 {
			f32 = append(f32, info)
		}
		if spec.bf16 {
			bf16 = append(bf16, info)
		}
	}
	if random != nil {
		for _, infos := range [][]gguf.TensorInfo{raw, f32, bf16} {
			random.Shuffle(len(infos), func(i, j int) { infos[i], infos[j] = infos[j], infos[i] })
		}
	}
	loader.Raw(s.raw, raw)
	loader.Converted(s.f32, f32)
	loader.Converted(s.bf16, bf16)
}

// check holds every routed tensor on the device as the per-store loads this
// pass replaced left it: raw bytes as stored, converted bytes as the store's
// encoder makes them from the tensor's dequantized values. read returns a
// tensor's bytes from the device. It returns how many tensors it found.
func (f fixture) check(t *testing.T, file *gguf.File, s stores, read func(*testing.T, DeviceTensor) []byte) int {
	t.Helper()
	routed := 0
	for _, spec := range f.tensors {
		info, _ := file.Tensor(spec.name)
		if spec.raw {
			routed++
			value, found := s.raw.Lookup(spec.name)
			if !found || !bytes.Equal(read(t, value), f.payloads[spec.name]) {
				t.Fatalf("raw tensor %q differs from its file bytes (found %t)", spec.name, found)
			}
		}
		decoded := testcheck.Must(model.DecodeHostTensor(info, f.payloads[spec.name]))(t)
		for _, converted := range []struct {
			wanted bool
			store  *DeviceConvertedWeights
		}{{spec.f32, s.f32}, {spec.bf16, s.bf16}} {
			if !converted.wanted {
				continue
			}
			routed++
			value, found := converted.store.Lookup(spec.name)
			size := int(uint64(len(decoded.Data)) * converted.store.bytesPerValue)
			want := encodedAs(t, converted.store.storage, decoded.Data)
			if !found || !bytes.Equal(read(t, value), want) || value.Shape != decoded.Shape || value.Size != uint64(size) {
				t.Fatalf("%s tensor %q differs from its converted values (found %t)", converted.store.kind, spec.name, found)
			}
		}
	}
	return routed
}

// encodedAs is values in storage as a whole-tensor conversion encodes them:
// F32 as they are, F16 and BF16 each rounded to its nearest, ties to even.
func encodedAs(t *testing.T, storage dtype.Type, values []float32) []byte {
	t.Helper()
	var encoded []byte
	for _, value := range values {
		switch storage {
		case dtype.F32:
			encoded = binary.LittleEndian.AppendUint32(encoded, math.Float32bits(value))
		case dtype.F16:
			encoded = binary.LittleEndian.AppendUint16(encoded, quant.Float32ToFloat16(value))
		case dtype.BF16:
			encoded = binary.LittleEndian.AppendUint16(encoded, dtype.Float32ToBF16(value))
		default:
			t.Fatalf("no conversion encodes %s", storage)
		}
	}
	return encoded
}

// checkFake holds the fake device to exactly the routed tensors: every store
// holds what it was routed, in one allocation for each store that holds any,
// and nothing else is live.
func (f fixture) checkFake(t *testing.T, file *gguf.File, s stores, device *fakeDevice) {
	t.Helper()
	routed, filled := f.check(t, file, s, device.contents), 0
	for _, store := range []*deviceTensorStore{s.raw.deviceTensorStore, s.f32.deviceTensorStore, s.bf16.deviceTensorStore} {
		if len(store.tensors) != 0 {
			filled++
		}
	}
	if device.liveCount() != filled || s.loaded() != routed {
		t.Fatalf("live allocations = %d, stored tensors = %d, want %d allocations and %d tensors", device.liveCount(), s.loaded(), filled, routed)
	}
}

// mixedFixture holds every route kind: raw, converted, both, neither.
func mixedFixture(t *testing.T, random *rand.Rand) fixture {
	return writeFixture(t, random, []fixtureTensor{
		{name: "a.f16", shape: []uint64{8, 4}, kind: dtype.F16, raw: true},
		{name: "b.f32", shape: []uint64{5}, kind: dtype.F32, f32: true},
		{name: "c.q8", shape: []uint64{64, 3}, kind: dtype.Q8_0, raw: true, bf16: true},
		{name: "d.skipped", shape: []uint64{16, 2}, kind: dtype.BF16},
		{name: "e.both", shape: []uint64{3, 3}, kind: dtype.F32, f32: true, bf16: true},
		{name: "f.f16", shape: []uint64{100}, kind: dtype.F16, raw: true},
		{name: "g.tail", shape: []uint64{7}, kind: dtype.F32},
	}, 41, 0)
}

func TestLoaderUploadsEachRoutedTensor(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	source := mixedFixture(t, random)
	for _, chunk := range []uint64{1, 7, 33, 64, 4096, 1 << 20} {
		t.Run(fmt.Sprintf("chunk=%d", chunk), func(t *testing.T) {
			file, device := source.parse(t), newFakeDevice()
			s := newStores(device)
			loader := NewLoader(file)
			loader.chunkBytes = chunk
			source.route(loader, s, file)
			testcheck.NoError(t, loader.Load(t.Context()))
			source.checkFake(t, file, s, device)
		})
	}
}

// TestLoaderUploadsRandomLayouts loads random tensor layouts, routes, chunk
// sizes, header lengths and trailing bytes.
func TestLoaderUploadsRandomLayouts(t *testing.T) {
	kinds := []dtype.Type{dtype.F32, dtype.F16, dtype.BF16, dtype.Q8_0}
	for seed := range uint64(60) {
		random := rand.New(rand.NewPCG(seed, 7))
		tensors := make([]fixtureTensor, random.IntN(11))
		for index := range tensors {
			kind := kinds[random.IntN(len(kinds))]
			width := uint64(1 + random.IntN(40))
			if kind == dtype.Q8_0 {
				width = 32 * uint64(1+random.IntN(3))
			}
			shape := []uint64{width}
			if random.IntN(2) == 0 {
				shape = append(shape, uint64(1+random.IntN(5)))
			}
			tensors[index] = fixtureTensor{
				name: fmt.Sprintf("t%d", index), shape: shape, kind: kind,
				raw: random.IntN(2) == 0, f32: random.IntN(3) == 0, bf16: random.IntN(4) == 0,
			}
		}
		source := writeFixture(t, random, tensors, random.IntN(200), random.IntN(70))
		file, device := source.parse(t), newFakeDevice()
		s := newStores(device)
		loader := NewLoader(file)
		loader.chunkBytes = uint64(1 + random.IntN(300))
		source.routeShuffled(loader, s, file, random)
		if err := loader.Load(t.Context()); err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		source.checkFake(t, file, s, device)
	}
}

// readRecorder records the ranges read from a file.
type readRecorder struct {
	source io.ReaderAt
	mu     sync.Mutex
	ranges [][2]int64
}

func (r *readRecorder) ReadAt(buffer []byte, offset int64) (int, error) {
	r.mu.Lock()
	r.ranges = append(r.ranges, [2]int64{offset, offset + int64(len(buffer))})
	r.mu.Unlock()
	return r.source.ReadAt(buffer, offset)
}

// TestLoaderReadsEachByteOnce is the single pass itself: the reads are exactly
// the routed tensors, however many routes each takes. Several reads are in
// flight, so the reads are compared in file order.
func TestLoaderReadsEachByteOnce(t *testing.T) {
	random := rand.New(rand.NewPCG(7, 8))
	source := mixedFixture(t, random)
	recorder := &readRecorder{source: bytes.NewReader(source.data)}
	file := testcheck.Must(gguf.Parse(recorder, uint64(len(source.data)), gguf.DefaultOptions()))(t)
	recorder.ranges = nil
	device := newFakeDevice()
	s := newStores(device)
	loader := NewLoader(file)
	loader.chunkBytes = 50
	source.route(loader, s, file)
	testcheck.NoError(t, loader.Load(t.Context()))
	var reads, wantRoutedBytes int64
	for _, spec := range source.tensors {
		if spec.raw || spec.f32 || spec.bf16 {
			info, _ := file.Tensor(spec.name)
			wantRoutedBytes += int64(info.Size)
		}
	}
	next := int64(0)
	slices.SortFunc(recorder.ranges, func(left, right [2]int64) int { return cmp.Compare(left[0], right[0]) })
	for _, span := range recorder.ranges {
		reads += span[1] - span[0]
		if span[0] < next {
			t.Fatalf("read [%d,%d) before %d: the pass read bytes twice", span[0], span[1], next)
		}
		next = span[1]
	}
	if reads != wantRoutedBytes {
		t.Fatalf("load read %d bytes, the routed tensors hold %d", reads, wantRoutedBytes)
	}
}

// TestLoaderReleasesEverythingOnFailure fails an allocation, a write and the
// context mid-pass. Load returns only after it has
// joined every stage, so a stage that outlived a failed pass would hang here.
func TestLoaderReleasesEverythingOnFailure(t *testing.T) {
	random := rand.New(rand.NewPCG(9, 10))
	source := mixedFixture(t, random)
	// Each allocation a clean load makes fails in turn: one for each store the load fills.
	counted := newFakeDevice()
	counting := NewLoader(source.parse(t))
	source.route(counting, newStores(counted), counting.file)
	testcheck.NoError(t, counting.Load(t.Context()))
	// Then each of the first seven writes, in 64-byte chunks.
	for _, failing := range []struct {
		kind string
		last int
	}{{"allocation", counted.allocs}, {"write", 7}} {
		for failure := 1; failure <= failing.last; failure++ {
			t.Run(fmt.Sprintf("%s %d", failing.kind, failure), func(t *testing.T) {
				file, device := source.parse(t), newFakeDevice()
				s := newStores(device)
				loader := NewLoader(file)
				if failing.kind == "allocation" {
					device.failAlloc = failure
				} else {
					device.failWrite, loader.chunkBytes = failure, 64
				}
				source.route(loader, s, file)
				err := loader.Load(t.Context())
				if err == nil || failing.kind == "allocation" && !driver.IsOutOfMemory(err) {
					t.Fatalf("load = %v, want the injected %s failure", err, failing.kind)
				}
				if device.liveCount() != 0 || s.loaded() != 0 {
					t.Fatalf("%d allocations live, %d tensors stored", device.liveCount(), s.loaded())
				}
			})
		}
	}
	t.Run("cancelled", func(t *testing.T) {
		file, device := source.parse(t), newFakeDevice()
		ctx, cancel := context.WithCancel(t.Context())
		device.onWrite = cancel
		s := newStores(device)
		loader := NewLoader(file)
		loader.chunkBytes = 16
		source.route(loader, s, file)
		if err := loader.Load(ctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("load = %v, want cancellation", err)
		}
		if device.liveCount() != 0 || s.loaded() != 0 {
			t.Fatalf("%d allocations live, %d tensors stored", device.liveCount(), s.loaded())
		}
	})
}

// TestLoaderRejectsRoutesThatCannotLoad covers a tensor routed twice to one
// store, a descriptor that is not the file's, a tensor the store already holds,
// and a store closed before the pass ends.
func TestLoaderRejectsRoutesThatCannotLoad(t *testing.T) {
	random := rand.New(rand.NewPCG(11, 12))
	source := mixedFixture(t, random)
	t.Run("routed twice", func(t *testing.T) {
		file, device := source.parse(t), newFakeDevice()
		s := newStores(device)
		info, _ := file.Tensor("a.f16")
		loader := NewLoader(file)
		loader.Raw(s.raw, []gguf.TensorInfo{info, info})
		if err := loader.Load(t.Context()); err == nil || device.allocs != 0 {
			t.Fatalf("load = %v after %d allocations", err, device.allocs)
		}
	})
	t.Run("not the file's descriptor", func(t *testing.T) {
		file, device := source.parse(t), newFakeDevice()
		s := newStores(device)
		info, _ := file.Tensor("a.f16")
		info.Offset++
		loader := NewLoader(file)
		loader.Raw(s.raw, []gguf.TensorInfo{info})
		if err := loader.Load(t.Context()); err == nil || device.allocs != 0 {
			t.Fatalf("load = %v after %d allocations", err, device.allocs)
		}
	})
	t.Run("already loaded", func(t *testing.T) {
		file, device := source.parse(t), newFakeDevice()
		s := newStores(device)
		first := NewLoader(file)
		source.route(first, s, file)
		testcheck.NoError(t, first.Load(t.Context()))
		held := device.liveCount()
		second := NewLoader(file)
		source.route(second, s, file)
		if err := second.Load(t.Context()); err == nil {
			t.Fatal("a store accepted tensors it already holds")
		}
		if device.liveCount() != held {
			t.Fatalf("live allocations = %d after the refused second load, want the first load's %d", device.liveCount(), held)
		}
		if err := errors.Join(s.raw.Close(), s.f32.Close(), s.bf16.Close()); err != nil || device.liveCount() != 0 {
			t.Fatalf("close = %v, %d live", err, device.liveCount())
		}
	})
	t.Run("closed store", func(t *testing.T) {
		file, device := source.parse(t), newFakeDevice()
		s := newStores(device)
		testcheck.NoError(t, s.raw.Close())
		loader := NewLoader(file)
		source.route(loader, s, file)
		if err := loader.Load(t.Context()); err == nil || device.liveCount() != 0 {
			t.Fatalf("load = %v with %d live", err, device.liveCount())
		}
	})
}

// TestLoaderReadsASplitModel loads a model split into three files, the first
// holding no tensors.
func TestLoaderReadsASplitModel(t *testing.T) {
	random := rand.New(rand.NewPCG(15, 16))
	source := writeFixture(t, random, []fixtureTensor{
		{name: "a", shape: []uint64{8, 4}, kind: dtype.F16, raw: true},
		{name: "b", shape: []uint64{5}, kind: dtype.F32, f32: true},
		{name: "c", shape: []uint64{64, 3}, kind: dtype.Q8_0, raw: true},
		{name: "d", shape: []uint64{9}, kind: dtype.F32},
	}, 20, 0)
	prefix := filepath.Join(t.TempDir(), "split")
	name := func(index, count uint16) string { return fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, index+1, count) }
	testcheck.NoError(t, source.parse(t).WriteSplit(func(index, count uint16) (io.WriteCloser, error) {
		return os.Create(name(index, count))
	}, gguf.SplitOptions{MaxTensors: 2, NoTensorsInFirstFile: true}))
	file := testcheck.Must(gguf.Open(name(0, 3)))(t)
	defer file.Close()
	device := newFakeDevice()
	s := newStores(device)
	loader := NewLoader(file)
	source.route(loader, s, file)
	loader.chunkBytes = 40
	testcheck.NoError(t, loader.Load(t.Context()))
	source.checkFake(t, file, s, device)
}

// mappingDevice is a fake device that also maps pinned host memory, each host allocation at a device address of its
// own.
type mappingDevice struct {
	*fakeDevice
	hosted map[driver.DevicePtr][]byte
}

func (d *mappingDevice) hostAlloc(_ context.Context, size uint64) ([]byte, driver.DevicePtr, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	pointer := d.next
	d.next += driver.DevicePtr(size) + 512
	host := make([]byte, size)
	d.hosted[pointer] = host
	return host, pointer, nil
}

func (d *mappingDevice) freeHosted(_ context.Context, data [][]byte) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, host := range data {
		found := false
		for pointer, held := range d.hosted {
			if &held[0] == &host[0] {
				delete(d.hosted, pointer)
				found = true
			}
		}
		if !found {
			return errors.New("free of host memory that is not live")
		}
	}
	return nil
}

// TestLoaderMapsATensorFromHostMemory routes one tensor into mapped host memory and another onto the card: the mapped
// one holds its file bytes in host memory at the address the store names, takes no card allocation, and the store's
// close frees both kinds.
func TestLoaderMapsATensorFromHostMemory(t *testing.T) {
	source := writeFixture(t, rand.New(rand.NewPCG(3, 4)), []fixtureTensor{
		{name: "a.q8", shape: []uint64{64, 3}, kind: dtype.Q8_0, raw: true},
		{name: "b.f16", shape: []uint64{8, 4}, kind: dtype.F16, raw: true},
	}, 0, 0)
	file := source.parse(t)
	device := &mappingDevice{fakeDevice: newFakeDevice(), hosted: make(map[driver.DevicePtr][]byte)}
	s := newStores(device)
	loader := NewLoader(file)
	mapped, _ := file.Tensor("a.q8")
	carded, _ := file.Tensor("b.f16")
	loader.Mapped(s.raw, []gguf.TensorInfo{mapped})
	loader.Raw(s.raw, []gguf.TensorInfo{carded})
	testcheck.NoError(t, loader.Load(t.Context()))
	value, found := s.raw.Lookup("a.q8")
	if host, hosted := device.hosted[value.Pointer]; !found || !hosted || !bytes.Equal(host, source.payloads["a.q8"]) {
		t.Fatalf("the mapped tensor is not its file bytes in host memory at its address (found %t)", found)
	}
	if card, found := s.raw.Lookup("b.f16"); !found || !bytes.Equal(device.contents(t, card), source.payloads["b.f16"]) || device.liveCount() != 1 {
		t.Fatalf("the card holds %d allocations, want the other tensor's alone (found %t)", device.liveCount(), found)
	}
	if err := s.raw.Close(); err != nil || device.liveCount() != 0 || len(device.hosted) != 0 {
		t.Fatalf("close left %d card and %d host allocations: %v", device.liveCount(), len(device.hosted), err)
	}
}

const modelTestDeviceOrdinal = 0

type deviceStores struct {
	worker *device.Worker
	stores
}

func newDeviceStores(t *testing.T) deviceStores {
	t.Helper()
	worker := testcheck.Must(device.New(modelTestDeviceOrdinal))(t)
	t.Cleanup(func() { _ = worker.Close() })
	raw := testcheck.Must(NewDeviceWeights(worker))(t)
	f32 := testcheck.Must(NewDeviceConvertedWeights(worker, dtype.F32))(t)
	bf16 := testcheck.Must(NewDeviceConvertedWeights(worker, dtype.BF16))(t)
	return deviceStores{worker: worker, stores: stores{raw: raw, f32: f32, bf16: bf16}}
}

// download reads a resident tensor back; a raw tensor is Info.Size bytes, a
// converted one Size.
func (d deviceStores) download(t *testing.T, value DeviceTensor) []byte {
	t.Helper()
	size := value.Size
	if size == 0 {
		size = value.Info.Size
	}
	data := make([]byte, size)
	err := d.worker.Do(t.Context(), func(state *device.State) error {
		return state.Driver.MemcpyDtoH(data, value.Pointer)
	})
	testcheck.NoError(t, err)
	return data
}

func (d deviceStores) currentBytes(t *testing.T) uint64 {
	t.Helper()
	stats := testcheck.Must(d.worker.MemoryStats())(t)
	return stats.CurrentBytes
}
