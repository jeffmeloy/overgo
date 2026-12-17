package executor

import (
	"errors"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
)

// TestHeldPrefixReservesBranchAndDecode checks the simultaneous leases and graph charge before the first read.
func TestHeldPrefixReservesBranchAndDecode(t *testing.T) {
	t.Parallel()
	const bucket = 128 << 20
	var reserved uint64
	refused := &MemoryCapacityError{Required: bucket, Available: 0}
	pool := deviceBufferPool{
		free: map[uint64][]driver.DevicePtr{2 * bucket: {1}, bucket / 2: {2, 3}},
		reserve: func(_ *device.State, bytes uint64) error {
			reserved = bytes
			return refused
		},
	}
	for n, want := range []uint64{2*bucket + graphReserveBytes, bucket + graphReserveBytes, graphReserveBytes, graphReserveBytes} {
		reserved = 0
		err := pool.reserveBranch(nil, bucket)
		if err != refused || reserved != want || len(pool.free[bucket]) != n {
			t.Fatalf("%d reusable leases: reserved %d, want %d, refusal %v", n, reserved, want, err)
		}
		pool.free[bucket] = append(pool.free[bucket], driver.DevicePtr(n+4))
	}
	reserved = 0
	if err := pool.reserveBranch(nil, 1<<63); err == nil || reserved != 0 {
		t.Fatal("overflowing branch reached the reservation")
	}
}

// TestDeviceBufferClass: the exact range keeps alignment, the classed
// range rounds up by an eighth of its octave and never below the request.
func TestDeviceBufferClass(t *testing.T) {
	for _, testCase := range []struct {
		size, want uint64
	}{
		{1, 256},
		{1000, 1024},
		{1 << 20, 1 << 20},
		{1<<20 + 1, 1<<20 + 1<<18},
		{1<<20 + 1<<18, 1<<20 + 1<<18},
		{3 << 20, 3 << 20},
		{3<<20 + 1, 3<<20 + 1<<19},
		{1 << 30, 1 << 30},
		{1<<30 + 5, 1<<30 + 1<<28},
	} {
		got, ok := deviceBufferClass(testCase.size)
		if !ok || got != testCase.want || got < testCase.size {
			t.Fatalf("class(%d) = %d, %t; want %d", testCase.size, got, ok, testCase.want)
		}
	}
	if _, ok := deviceBufferClass(0); ok {
		t.Fatal("zero size classed")
	}
}

// TestAllocateWithReserveReclaimsPastReportedFree verifies that when MemAlloc
// returns CUDA_ERROR_OUT_OF_MEMORY despite MemInfo reporting free >= bytes
// (Linux fragmentation/allocator overhead without WDDM paging), allocateWithReserveOps
// asks reserve to release additional memory past the current free count until
// MemAlloc succeeds, and surfaces MemoryCapacityError once reserve cannot free more.
func TestAllocateWithReserveReclaimsPastReportedFree(t *testing.T) {
	t.Parallel()
	const wantBytes = uint64(64 << 20)
	oom := &driver.ResultError{Operation: "cuMemAlloc_v2", Code: 2}

	t.Run("retries_until_alloc_succeeds", func(t *testing.T) {
		t.Parallel()
		free := wantBytes + (8 << 20)
		var reservedTargets []uint64
		attempts := 0
		ptr, err := allocateWithReserveOps(
			func(bytes uint64) (driver.DevicePtr, error) {
				attempts++
				if free < wantBytes+(128<<20) {
					return 0, oom
				}
				return driver.DevicePtr(0x1000), nil
			},
			func() (uint64, error) { return free, nil },
			func(target uint64) error {
				reservedTargets = append(reservedTargets, target)
				if free < target {
					free += 64 << 20
				}
				return nil
			},
			wantBytes,
		)
		if err != nil {
			t.Fatalf("allocateWithReserveOps failed: %v", err)
		}
		if ptr != driver.DevicePtr(0x1000) {
			t.Fatalf("got pointer %#x, want 0x1000", ptr)
		}
		if attempts != 3 || len(reservedTargets) != 3 {
			t.Fatalf("attempts=%d reservedTargets=%v, want 3 attempts and 3 reserve calls", attempts, reservedTargets)
		}
		if reservedTargets[1] != wantBytes+(8<<20)+1 {
			t.Fatalf("second reserve target = %d, want free+1 (%d)", reservedTargets[1], wantBytes+(8<<20)+1)
		}
	})

	t.Run("capacity_error_when_reserve_exhausted", func(t *testing.T) {
		t.Parallel()
		free := wantBytes + (8 << 20)
		_, err := allocateWithReserveOps(
			func(uint64) (driver.DevicePtr, error) { return 0, oom },
			func() (uint64, error) { return free, nil },
			func(target uint64) error {
				if target > free {
					return oom
				}
				return nil
			},
			wantBytes,
		)
		if _, ok := errors.AsType[*MemoryCapacityError](err); !ok {
			t.Fatalf("got err=%v, want MemoryCapacityError", err)
		}
	})
}
