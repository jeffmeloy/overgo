package latentvideo

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/device/hostworker"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/recipe"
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

// TestMediaRuntimeOwnership gives a video session's device state back whatever
// stopped it (SQA-782). An autoencoder's weight upload that fails at an allocation or a copy, part way through an
// operation's weights or after some, leaves every allocation it made in the session's hold, which its Close frees, and
// an upload that succeeds holds each once, which a binding failing after it leaves held too. A camera adapter's close
// releases its programs and stops its session's worker.
func TestMediaRuntimeOwnership(t *testing.T) {
	t.Run("cancel before model lookup", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := LoadWanRuntime(ctx, nil, "", recipe.Program{}, WanRequest{}); !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled load reached the model: %v", err)
		}
	})
	t.Run("partial sessions", func(t *testing.T) {
		worker := hostworker.New()
		edit := new(referenceEditDenoiserCUDASession)
		edit.worker = worker
		for _, session := range []interface{ Close() error }{
			&Generator{denoiser: new(DenoiserCUDASession)},
			&referenceEditRuntime{denoiser: edit, encoder: new(vaeEncoderCUDASession)},
			&AutoencoderRuntime{decoder: new(vaeDecoderCUDASession)},
		} {
			for range 2 {
				if err := session.Close(); err != nil {
					t.Errorf("close of partially loaded %T: %v", session, err)
				}
			}
		}
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("partial initialization left the denoiser worker running")
		}
		if _, err := edit.MemoryStats(); err == nil {
			t.Error("closed denoiser reported memory")
		}
		if _, err := edit.ExecutionStats(); err == nil {
			t.Error("closed denoiser reported execution")
		}
	})
	t.Run("edit schedule identity", func(t *testing.T) {
		request := ReferenceEditRequest{Condition: ReferenceEditCondition{
			Timesteps: []int64{900}, Sigmas: []float32{0.8}, FramesPerChunk: 1, LocalAttention: 2,
		}}
		key := testcheck.Must(request.SessionKey())(t)
		request.Condition.Seed++
		request.Condition.TextContext = []float32{1}
		request.Condition.InitialNoise = []float32{2}
		request.Source.Pixels = []float32{3}
		if testcheck.Must(request.SessionKey())(t) != key {
			t.Fatal("request tensors or seed changed the resident schedule")
		}
		request.Condition.Warp = true
		if testcheck.Must(request.SessionKey())(t) == key {
			t.Error("warped network timesteps reused an unwarped session")
		}
		var recorded struct{ Warp bool }
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(request.Condition.Record()))(t), &recorded))
		if !recorded.Warp {
			t.Error("the mapped condition lost its timestep warp")
		}
	})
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
	t.Run("camera adapter close", func(t *testing.T) {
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
		runtime := &WanRuntime{camAdapter: adapter}
		released := errors.New("injected release error")
		runtime.held = func() error { return released }
		err := context.Canceled
		partial := runtime
		closeOnError(&partial, &err)
		if partial != nil || !errors.Is(err, context.Canceled) || !errors.Is(err, released) {
			t.Fatalf("canceled load returned runtime %p and error %v", partial, err)
		}
		testcheck.NoError(t, runtime.Close())
		if program.Graph != nil || len(adapter.programs) != 0 {
			t.Fatal("a close left the adapter's program holding its graph")
		}
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("the adapter's worker still runs after its close")
		}
	})
}
