package latentvideo

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/device/hostworker"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// hostMemory stands in for the card's allocation and copy (deviceUpload): it hands out addresses in turn, fails the
// allocation or copy numbered fail, and counts what it holds.
type hostMemory struct {
	next                driver.DevicePtr
	allocations, copies int
	failAlloc, failCopy int
	live                []driver.DevicePtr
}

func (m *hostMemory) MemAlloc(uint64) (driver.DevicePtr, error) {
	if m.allocations++; m.allocations == m.failAlloc {
		return 0, errors.New("cuMemAlloc: injected")
	}
	m.next += 0x100
	m.live = append(m.live, m.next)
	return m.next, nil
}

func (m *hostMemory) MemcpyHtoD(driver.DevicePtr, []byte) error {
	if m.copies++; m.copies == m.failCopy {
		return errors.New("cuMemcpyHtoD: injected")
	}
	return nil
}

// TestVideoCleanupSurvivesCancellationAndPartialConstruction gives a video session's device state back whatever
// stopped it (SQA-782). An autoencoder's weight upload that fails at an allocation or a copy, part way through an
// operation's weights or after some, leaves every allocation it made in the session's hold, which its Close frees, and
// an upload that succeeds holds each once, which a binding failing after it leaves held too. A camera adapter closed
// under a cancelled request releases its programs and stops its session's worker.
func TestVideoCleanupSurvivesCancellationAndPartialConstruction(t *testing.T) {
	values := [][]float32{{1, 2}, {3}, {4, 5, 6}}
	for _, test := range []struct {
		name                string
		failAlloc, failCopy int
		wantErr             bool
	}{
		{name: "upload"},
		{name: "first allocation fails", failAlloc: 1, wantErr: true},
		{name: "later allocation fails", failAlloc: 3, wantErr: true},
		{name: "copy fails", failCopy: 2, wantErr: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			memory := &hostMemory{failAlloc: test.failAlloc, failCopy: test.failCopy}
			var owned []driver.DevicePtr
			var placed uint64
			pointers, err := upload(memory, values, &owned, &placed)
			if (err != nil) != test.wantErr {
				t.Fatalf("upload error = %v, want one: %t", err, test.wantErr)
			}
			if !slices.Equal(owned, memory.live) {
				t.Fatalf("the session holds %#x of the allocations %#x the card made; want all, once each", owned, memory.live)
			}
			if !test.wantErr && (!slices.Equal(pointers, memory.live) || placed != 24) {
				t.Fatalf("an upload placed %#x (%d bytes); want %#x (24 bytes)", pointers, placed, memory.live)
			}
		})
	}
	t.Run("cancelled camera adapter close", func(t *testing.T) {
		canceled, cancel := context.WithCancel(t.Context())
		cancel()
		builder := tensor.NewBuilder()
		input := builder.Input("input", dtype.F32, tensor.MustShape(2))
		output := builder.Scale(input, 2)
		testcheck.NoError(t, builder.Err())
		program := &graphruntime.ResidentProgram{IndexedGraph: testcheck.Must(executor.CompileIndexed(output))(t)}
		worker := hostworker.New()
		adapter := &WanCamAdapter{
			session:  graphruntime.NewResidentSessionOn(worker, nil),
			programs: map[[2]int]*wanCamAdapterProgram{{1, 1}: {resident: program, input: input, output: output}},
		}
		testcheck.NoError(t, adapter.Close(canceled))
		if program.Graph != nil || len(adapter.programs) != 0 {
			t.Fatal("a cancelled close left the adapter's program holding its graph")
		}
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("the adapter's worker still runs after a cancelled close")
		}
	})
}
