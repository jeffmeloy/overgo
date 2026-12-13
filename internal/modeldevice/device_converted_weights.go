// Package modeldevice loads model inventories into device memory and binds them as graph inputs.
package modeldevice

import (
	"encoding/binary"
	"errors"
	"fmt"

	"overgo/internal/binaryschema"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// convertedTensorEncoder encodes values to a store's storage type and
// returns the encoded bytes: the values' own when the storage is F32, else in
// scratch, which it grows to hold them.
type convertedTensorEncoder func(scratch *[]byte, values []float32) []byte

// DeviceConvertedWeights owns one converted CUDA tensor catalog.
type DeviceConvertedWeights struct {
	*deviceTensorStore
	storage       dtype.Type
	bytesPerValue uint64
	encode        convertedTensorEncoder
}

// NewDeviceConvertedWeights opens a store that converts tensors to storage on upload.
func NewDeviceConvertedWeights(worker *device.Worker, storage dtype.Type) (*DeviceConvertedWeights, error) {
	if worker == nil {
		return nil, errors.New("converted device weights require a CUDA worker")
	}
	bytesPerValue, valid := storage.ScalarBytes()
	if !valid {
		return nil, fmt.Errorf("converted device weights: %s scalar storage traits are unavailable", storage)
	}
	var encode convertedTensorEncoder
	switch storage {
	case dtype.F32:
		encode = encodeF32
	case dtype.BF16:
		encode = encodeBF16
	case dtype.F16:
		encode = encodeF16
	default:
		return nil, fmt.Errorf("converted device weights: unsupported storage %s", storage)
	}
	return &DeviceConvertedWeights{
		deviceTensorStore: newDeviceTensorStore(worker, storage.String()+" device"),
		storage:           storage, bytesPerValue: bytesPerValue, encode: encode,
	}, nil
}

// Input adds a graph input for a loaded tensor and returns its device pointer.
func (w *DeviceConvertedWeights) Input(builder *tensor.Builder, name string) (*tensor.Tensor, driver.DevicePtr, error) {
	value, ok := w.Lookup(name)
	if !ok {
		return nil, 0, fmt.Errorf("converted device tensor %q is not loaded", name)
	}
	node := builder.Input(name, w.storage, value.Shape)
	return node, value.Pointer, builder.Err()
}

// encodeF32 is the values' own bytes: the device takes F32 as decoded.
func encodeF32(_ *[]byte, values []float32) []byte {
	return driver.Bytes(values)
}

// encodeF16 rounds each value to its nearest f16, ties to even.
func encodeF16(scratch *[]byte, values []float32) []byte {
	return encodeHalves(scratch, values, quant.Float32ToFloat16)
}

func encodeBF16(scratch *[]byte, values []float32) []byte {
	return encodeHalves(scratch, values, dtype.Float32ToBF16)
}

// encodeHalves writes each value's 16-bit encoding, as half makes it, into
// scratch grown to hold them.
func encodeHalves(scratch *[]byte, values []float32, half func(float32) uint16) []byte {
	size := len(values) * binaryschema.Uint16Bytes
	if cap(*scratch) < size {
		*scratch = make([]byte, size)
	}
	storage := (*scratch)[:size]
	for index, value := range values {
		binary.LittleEndian.PutUint16(storage[index*binaryschema.Uint16Bytes:], half(value))
	}
	return storage
}
