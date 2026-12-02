//go:build cudatest

// Package driver_test verifies the public CUDA driver boundary.
package driver_test

import (
	"runtime"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/testcheck"
)

func TestDriverIntegration(t *testing.T) {

	lib := testcheck.Must(driver.Open())(t)
	defer lib.Close()

	testcheck.NoError(t, lib.Init())
	version := testcheck.Must(lib.DriverVersion())(t)
	if version <= 0 {
		t.Fatalf("invalid driver version %d", version)
	}
	count := testcheck.Must(lib.DeviceCount())(t)
	if count < 1 {
		t.Fatal("no CUDA devices found")
	}
	info := testcheck.Must(lib.DeviceInfo(0))(t)
	if info.Name == "" || info.TotalMemoryBytes == 0 {
		t.Fatalf("incomplete device info: %+v", info)
	}
}

// TestStreamQueryReportsCompletedWork holds StreamQuery to cuStreamQuery, and a
// stream's marks to their release (WaitEvent, ReleaseEvent): a
// stream with nothing queued has completed its work, and so has one whose
// queued copy was waited for; neither is an error.
func TestStreamQueryReportsCompletedWork(t *testing.T) {
	// The context it creates is current on this thread alone.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	lib := testcheck.Must(driver.Open())(t)
	defer lib.Close()
	testcheck.NoError(t, lib.Init())
	device := testcheck.Must(lib.Device(0))(t)
	context := testcheck.Must(lib.ContextCreate(device, 0))(t)
	defer lib.ContextDestroy(context)
	stream := testcheck.Must(lib.StreamCreate(0))(t)
	defer lib.StreamDestroy(stream)
	if done, err := lib.StreamQuery(stream); !done || err != nil {
		t.Fatalf("an idle stream's query = %t, %v; want completed", done, err)
	}
	const bytes = 1 << 20
	buffer := testcheck.Must(lib.MemAlloc(bytes))(t)
	defer lib.MemFree(buffer)
	testcheck.NoError(t, lib.MemcpyHtoDAsync(buffer, make([]byte, bytes), stream))
	if _, err := lib.StreamQuery(stream); err != nil {
		t.Fatalf("a working stream's query: %v", err)
	}
	// A mark of the copy releases with the wait that consumes it, and one no stream waits for releases on its own.
	for _, wait := range []bool{true, false} {
		mark := testcheck.Must(lib.RecordEvent(stream))(t)
		release := lib.ReleaseEvent
		if wait {
			release = func(event driver.Event) error { return lib.WaitEvent(stream, event) }
		}
		if err := release(mark); err != nil {
			t.Fatalf("releasing a mark (waited %t): %v", wait, err)
		}
	}
	testcheck.NoError(t, lib.StreamSynchronize(stream))
	if done, err := lib.StreamQuery(stream); !done || err != nil {
		t.Fatalf("a synchronized stream's query = %t, %v; want completed", done, err)
	}
}
