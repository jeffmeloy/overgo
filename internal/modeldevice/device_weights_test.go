//go:build cudatest

package modeldevice

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"overgo/internal/testcheck"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/gguf"
	"overgo/internal/tensor/dtype"
)

// Do exposes loaded device pointers only inside the owning worker callback.
func (w *DeviceWeights) Do(
	ctx context.Context,
	function func(*device.State, map[string]DeviceTensor) error,
) error {
	if function == nil {
		return errors.New("device weights: nil callback")
	}
	if w == nil || w.deviceTensorStore == nil {
		return errors.New("device weights are closed")
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.closed {
		return errors.New("device weights are closed")
	}
	return w.worker.Do(ctx, func(state *device.State) error {
		return function(state, w.tensors)
	})
}

func TestDeviceWeightsIntegration(t *testing.T) {
	requireIntegration(t)
	var payload, encoded bytes.Buffer
	for value := uint32(1); value <= 4; value++ {
		testcheck.NoError(t, binary.Write(&payload, binary.LittleEndian, value))
	}
	testcheck.NoError(t, gguf.Write(&encoded, nil, []gguf.TensorData{{Name: "weight", Shape: []uint64{4}, Type: dtype.F32, Data: &payload}}, gguf.WriteOptions{}))
	data := encoded.Bytes()
	file, err := gguf.Parse(bytes.NewReader(data), uint64(len(data)), gguf.DefaultOptions())
	testcheck.NoError(t, err)
	worker := testcheck.Must(device.New(modelTestDeviceOrdinal))(t)
	defer worker.Close()
	weights := testcheck.Must(NewDeviceWeights(worker))(t)
	loader := NewLoader(file)
	loader.Raw(weights, file.Tensors)
	testcheck.NoError(t, loader.Load(t.Context(), nil))
	if _, loaded := weights.Lookup("weight"); !loaded {
		t.Fatal("weight was not loaded")
	}
	var downloaded = make([]byte, 16)
	err = weights.Do(t.Context(), func(state *device.State, tensors map[string]DeviceTensor) error {
		return state.Driver.MemcpyDtoH(downloaded, tensors["weight"].Pointer)
	})
	testcheck.NoError(t, err)
	for index := range 4 {
		value := binary.LittleEndian.Uint32(downloaded[index*4:])
		if value != uint32(index+1) {
			t.Fatalf("downloaded value %d = %d, want %d", index, value, index+1)
		}
	}
	testcheck.NoError(t, weights.Close())
}
