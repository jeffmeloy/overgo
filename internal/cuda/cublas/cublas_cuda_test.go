package cublas

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/testcheck"
)

const (
	fixtureDevice       = 0
	fixtureFloat32Bytes = uint64(4)
)

type blasFixture struct {
	t      *testing.T
	worker *device.Worker
}

type fixtureMemory struct {
	driver   *driver.Library
	pointers []driver.DevicePtr
}

func newBLASFixture(t *testing.T) *blasFixture {
	t.Helper()
	worker := testcheck.Must(device.New(fixtureDevice))(t)
	t.Cleanup(func() {
		if err := worker.Close(); err != nil {
			t.Errorf("close CUDA worker: %v", err)
		}
	})
	return &blasFixture{t: t, worker: worker}
}

func (f *blasFixture) run(work func(*device.State, *Library, Handle, *fixtureMemory) error) {
	f.t.Helper()
	err := f.worker.Do(context.Background(), func(state *device.State) (resultErr error) {
		lib, err := Open()
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.Close()) }()
		handle, err := lib.Create()
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.Destroy(handle)) }()
		if err := lib.SetStream(handle, state.Stream); err != nil {
			return err
		}
		memory := &fixtureMemory{driver: state.Driver}
		defer func() { resultErr = errors.Join(resultErr, memory.close()) }()
		return work(state, lib, handle, memory)
	})
	if err != nil {
		f.t.Fatal(err)
	}
}

func (m *fixtureMemory) allocate(bytes uint64) (driver.DevicePtr, error) {
	pointer, err := m.driver.MemAlloc(bytes)
	if err == nil {
		m.pointers = append(m.pointers, pointer)
	}
	return pointer, err
}

func (m *fixtureMemory) copy(storage []byte) (driver.DevicePtr, error) {
	pointer, err := m.allocate(uint64(len(storage)))
	if err != nil {
		return 0, err
	}
	if err := m.driver.MemcpyHtoD(pointer, storage); err != nil {
		return 0, err
	}
	return pointer, nil
}

func (m *fixtureMemory) close() error {
	var result error
	for _, v := range slices.Backward(m.pointers) {
		result = errors.Join(result, m.driver.MemFree(v))
	}
	return result
}

// TestCUBLASIsAskedForRepeatableResults: Open fixes the workspace before it loads a library, whether the load then
// succeeds or not, at the value the record measured, so another value needs the measurement again; a value the operator
// set stands, and where none is set the workspace is ours.
func TestCUBLASIsAskedForRepeatableResults(t *testing.T) {
	if lib, err := Open(); err == nil {
		testcheck.NoError(t, lib.Close())
	}
	if os.Getenv("CUBLAS_WORKSPACE_CONFIG") == "" {
		t.Fatal("the workspace is not set once cuBLAS was opened")
	}
	t.Setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
	testcheck.NoError(t, fixWorkspace())
	if got := os.Getenv("CUBLAS_WORKSPACE_CONFIG"); got != ":16:8" {
		t.Fatalf("the operator's workspace became %q", got)
	}
	testcheck.NoError(t, os.Unsetenv("CUBLAS_WORKSPACE_CONFIG"))
	testcheck.NoError(t, fixWorkspace())
	if got := os.Getenv("CUBLAS_WORKSPACE_CONFIG"); got != workspaceConfig {
		t.Fatalf("an unset workspace became %q, not %q", got, workspaceConfig)
	}
	record := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "docs", "verification", "repeatable-steps.txt")))(t)
	if !strings.Contains(string(record), "CUBLAS_WORKSPACE_CONFIG="+workspaceConfig) {
		t.Fatalf("the record measured no workspace of %s", workspaceConfig)
	}
}
