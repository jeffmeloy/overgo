package torchrng

import (
	"errors"
	"fmt"
	"unsafe"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
)

const kernelName = "torch_cuda_randn"

// ensureLoaded lazily loads the torch_cuda_randn PTX module, resolves the
// kernel, and reads the device launch profile. The handles are cached on the
// Stream and are valid only within the worker/context that loaded them.
func (s *Stream) ensureLoaded(state *device.State) error {
	if s.loaded {
		return nil
	}
	if state == nil || state.Driver == nil {
		return errors.New("torchrng: nil device state")
	}
	if err := kernel.ValidateAssets(); err != nil {
		return err
	}
	module, err := kernel.LoadModule(state.Driver, kernel.TorchCUDARandnPTX)
	if err != nil {
		return err
	}
	function, err := state.Driver.ModuleFunction(module, kernelName)
	if err != nil {
		return errors.Join(err, state.Driver.ModuleUnload(module))
	}
	smCount, threadsPerSM, err := state.Driver.DeviceProfile(state.Device)
	if err != nil {
		return errors.Join(err, state.Driver.ModuleUnload(module))
	}
	s.module = uintptr(module)
	s.function = uintptr(function)
	s.smCount = smCount
	s.threadsPerSM = threadsPerSM
	s.loaded = true
	return nil
}

// FillDevice writes `elements` seeded normals into device memory at dst and
// advances the stream's Philox counter. It does not synchronize: the launch is
// enqueued on state.Stream and the caller sequences it like any other kernel.
func (s *Stream) FillDevice(state *device.State, dst driver.DevicePtr, elements int) error {
	if s == nil {
		return errors.New("torchrng: nil stream")
	}
	if dst == 0 || elements <= 0 {
		return fmt.Errorf("torchrng: bad device fill dst=%#x elements=%d", uint64(dst), elements)
	}
	if err := s.ensureLoaded(state); err != nil {
		return err
	}
	grid, drawOffset, err := s.reserve(int64(elements), s.smCount, s.threadsPerSM)
	if err != nil {
		return err
	}
	return s.launch(state, dst, elements, grid, drawOffset)
}

func (s *Stream) launch(state *device.State, dst driver.DevicePtr, elements, grid int, drawOffset uint64) error {
	// Kernel signature: (float* out, long long numel, unsigned long long seed,
	// unsigned long long offset). All four PTX params are .u64; each argument is
	// a pointer to its parameter value.
	destination := dst
	numel := int64(elements)
	seed := s.seed
	offset := drawOffset
	return state.Driver.LaunchKernel(
		driver.Function(s.function),
		driver.Dim3{X: uint32(grid), Y: 1, Z: 1},
		driver.Dim3{X: uint32(Block), Y: 1, Z: 1},
		0,
		state.Stream,
		[]unsafe.Pointer{
			unsafe.Pointer(&destination),
			unsafe.Pointer(&numel),
			unsafe.Pointer(&seed),
			unsafe.Pointer(&offset),
		},
	)
}

// Draw is a single reserved torch.randn call. A reader can revisit a
// subrange without advancing the generator or retaining the full tensor.
// It shares the stream's device and lifetime.
type Draw struct {
	stream      *Stream
	grid, count int
	offset      uint64
	page        []float32
	first       int
}

// Reserve advances the stream even when the caller discards the draw.
func (s *Stream) Reserve(state *device.State, count int) (Draw, error) {
	if s == nil || count <= 0 {
		return Draw{}, errors.New("torchrng: invalid stream or draw length")
	}
	if err := s.ensureLoaded(state); err != nil {
		return Draw{}, err
	}
	grid, offset, err := s.reserve(int64(count), s.smCount, s.threadsPerSM)
	if err != nil {
		return Draw{}, err
	}
	return Draw{stream: s, grid: grid, count: count, offset: offset, first: -1}, nil
}

// ReadHost copies [start,start+len(dst)). Each round of torch_cuda_randn
// covers four lanes per thread, advancing all subsequences by four. Replay
// only rounds touching the requested range, using the original grid.
func (d *Draw) ReadHost(state *device.State, dst []float32, start int) (err error) {
	if d.stream == nil || !d.stream.loaded || state == nil || state.Driver == nil || start < 0 || start > d.count-len(dst) {
		return errors.New("torchrng: invalid draw range or closed stream")
	}
	stride := d.grid * Block * unroll
	var scratch driver.DevicePtr
	defer func() {
		if scratch != 0 {
			err = errors.Join(err, state.Driver.MemFree(scratch))
		}
	}()
	for len(dst) > 0 {
		round := start / stride
		first := round * stride
		if first != d.first {
			if d.page == nil {
				d.page = make([]float32, min(stride, d.count))
			}
			if scratch == 0 {
				scratch, err = state.Driver.MemAlloc(uint64(cap(d.page)) * 4)
				if err != nil {
					return err
				}
			}
			d.first = -1
			d.page = d.page[:min(stride, d.count-first)]
			if err = d.stream.launch(state, scratch, len(d.page), d.grid, d.offset+uint64(round)*offsetPerRound); err != nil {
				return err
			}
			if err = state.Driver.StreamSynchronize(state.Stream); err != nil {
				return err
			}
			if err = state.Driver.MemcpyDtoH(driver.Bytes(d.page), scratch); err != nil {
				return err
			}
			d.first = first
		}
		n := copy(dst, d.page[start-first:])
		start += n
		dst = dst[n:]
	}
	return nil
}

// FillHost fills dst with seeded normals via a device scratch buffer and copies
// the result back, advancing the stream's Philox counter. It synchronizes the
// stream before the device-to-host copy.
func (s *Stream) FillHost(state *device.State, dst []float32) error {
	if s == nil {
		return errors.New("torchrng: nil stream")
	}
	if len(dst) == 0 {
		return errors.New("torchrng: empty host destination")
	}
	if state == nil || state.Driver == nil {
		return errors.New("torchrng: nil device state")
	}
	scratch, err := state.Driver.MemAlloc(uint64(len(dst)) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = state.Driver.MemFree(scratch) }()
	if err := s.FillDevice(state, scratch, len(dst)); err != nil {
		return err
	}
	if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
		return err
	}
	return state.Driver.MemcpyDtoH(driver.Bytes(dst), scratch)
}

// Close unloads the cached CUDA module. Safe to call on an unused Stream.
func (s *Stream) Close(state *device.State) error {
	if s == nil || !s.loaded {
		return nil
	}
	s.loaded = false
	function := s.function
	module := s.module
	s.function = 0
	s.module = 0
	_ = function
	if state == nil || state.Driver == nil {
		return nil
	}
	return state.Driver.ModuleUnload(driver.Module(module))
}
