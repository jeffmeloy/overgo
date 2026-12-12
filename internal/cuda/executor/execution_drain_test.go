package executor

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
)

// drainTrace stands in for the driver's stream waits and the buffer pool's release, recording each in order: a
// release is where a lease is reused (the free lists) or freed (trim's MemFree), so every wait the run owes comes
// before it.
type drainTrace struct {
	events []string
	fail   map[driver.Stream]error
}

func (d *drainTrace) StreamSynchronize(stream driver.Stream) error {
	d.events = append(d.events, fmt.Sprintf("sync %d", stream))
	return d.fail[stream]
}

func (d *drainTrace) release(_ *device.State, leases ...deviceBufferLease) error {
	pointers := make([]uint64, len(leases))
	for index, lease := range leases {
		pointers[index] = uint64(lease.pointer)
	}
	d.events = append(d.events, fmt.Sprintf("release %#x", pointers))
	return nil
}

// TestFailedExecutionDrainsStreamsBeforeLeaseReuse runs an execution's one cleanup on each exit: a launch failing
// after the run queued work, a cancellation after the MoE host gather queued its read, a wait that fails, a success
// and a failure before any work was queued. Queued work is waited for on the compute and read streams before any
// lease returns to the pool; a failed wait keeps every lease out of it; a success waits for nothing more.
func TestFailedExecutionDrainsStreamsBeforeLeaseReuse(t *testing.T) {
	const compute, read = driver.Stream(1), driver.Stream(2)
	launchErr := errors.New("launch tensor 7 (moe): injected")
	waitErr := errors.New("cuStreamSynchronize: injected")
	leases := func() executionLeases {
		return executionLeases{
			retained:  []deviceBufferLease{{pointer: 0x100, size: 256}},
			input:     []deviceBufferLease{{pointer: 0x200, size: 256}},
			auxiliary: []deviceBufferLease{{pointer: 0x300, size: 256}},
		}
	}
	releaseAll := []string{"release [0x300]", "release [0x200]", "release [0x100]"}
	cases := []struct {
		name      string
		read      driver.Stream
		pending   bool
		handedOff bool
		fail      map[driver.Stream]error
		cause     error
		want      []string
		wantErrs  []error
	}{
		{
			name: "launch error after submission", pending: true, cause: launchErr,
			want: slices.Concat([]string{"sync 1"}, releaseAll), wantErrs: []error{launchErr},
		},
		{
			name: "cancellation after MoE host gather", read: read, pending: true, cause: context.Canceled,
			want: slices.Concat([]string{"sync 1", "sync 2"}, releaseAll), wantErrs: []error{context.Canceled},
		},
		{
			name: "failed wait quarantines", read: read, pending: true, cause: launchErr,
			fail: map[driver.Stream]error{read: waitErr},
			want: []string{"sync 1", "sync 2"}, wantErrs: []error{launchErr, waitErr},
		},
		{
			name: "success waits for nothing more", read: read, handedOff: true,
			want: []string{"release [0x300]", "release [0x200]"},
		},
		{
			name: "failure before submission", read: read, cause: launchErr,
			want: releaseAll, wantErrs: []error{launchErr},
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			trace := &drainTrace{fail: test.fail}
			run := leases()
			run.pending, run.handedOff = test.pending, test.handedOff
			err := finishExecution(nil, trace, trace, compute, test.read, &run, test.cause)
			if !slices.Equal(trace.events, test.want) {
				t.Fatalf("cleanup trace = %q, want %q", trace.events, test.want)
			}
			for _, want := range test.wantErrs {
				if !errors.Is(err, want) {
					t.Fatalf("cleanup error %v lost %v", err, want)
				}
			}
			if len(test.wantErrs) == 0 && err != nil {
				t.Fatalf("cleanup error = %v, want none", err)
			}
		})
	}
}
