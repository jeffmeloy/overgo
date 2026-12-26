package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"

	"overgo/internal/gguf"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// LoadHostTensor: reads and dequantizes one GGUF tensor
func LoadHostTensor(ctx context.Context, file *gguf.File, info gguf.TensorInfo) (reference.Value, error) {
	if file == nil {
		return reference.Value{}, errors.New("host tensor: GGUF file is nil")
	}
	if err := ctx.Err(); err != nil {
		return reference.Value{}, err
	}
	if info.Size > uint64(math.MaxInt) {
		return reference.Value{}, fmt.Errorf("host tensor %q storage exceeds addressable memory", info.Name)
	}
	storage := make([]byte, int(info.Size))
	if err := file.ReadTensorData(info, storage); err != nil {
		return reference.Value{}, fmt.Errorf("read host tensor %q: %w", info.Name, err)
	}
	if err := ctx.Err(); err != nil {
		return reference.Value{}, err
	}
	return DecodeHostTensor(info, storage)
}

// DecodeHostTensor dequantizes one tensor's storage bytes, as read from the file.
func DecodeHostTensor(info gguf.TensorInfo, storage []byte) (reference.Value, error) {
	shape, err := tensor.NewShape(info.Extents()...)
	if err != nil {
		return reference.Value{}, fmt.Errorf("host tensor %q shape: %w", info.Name, err)
	}
	elements, err := shape.Elements()
	if err != nil {
		return reference.Value{}, fmt.Errorf("host tensor %q elements: %w", info.Name, err)
	}
	data, err := quant.Dequantize(info.Type, storage, elements)
	if err != nil {
		return reference.Value{}, fmt.Errorf("dequantize host tensor %q: %w", info.Name, err)
	}
	return reference.Value{Shape: shape, Data: data}, nil
}

// DotRows: streams rank-2 output table and computes one logit per row
func DotRows(
	ctx context.Context,
	file *gguf.File,
	info gguf.TensorInfo,
	vector []float32,
) ([]float32, error) {
	if file == nil {
		return nil, errors.New("dot rows: GGUF file is nil")
	}
	layout, err := info.RowLayout()
	if err != nil {
		return nil, fmt.Errorf("dot rows: %w", err)
	}
	if uint64(len(vector)) != layout.ElementsPerRow {
		return nil, fmt.Errorf("dot rows: vector has %d values, need %d", len(vector), layout.ElementsPerRow)
	}
	if layout.Count > math.MaxUint32 || layout.Count > uint64(math.MaxInt) {
		return nil, errors.New("dot rows: row count is invalid")
	}
	capacity := min(uint64(WeightChunkSize)/layout.BytesPerRow, layout.Count)
	capacity = max(capacity, uint64(tensor.SingletonExtent))
	storageBytes := capacity * layout.BytesPerRow
	if storageBytes > uint64(math.MaxInt) || capacity > math.MaxUint64/layout.ElementsPerRow ||
		capacity*layout.ElementsPerRow > uint64(math.MaxInt) {
		return nil, errors.New("dot rows: chunk exceeds addressable memory")
	}
	storage := make([]byte, int(storageBytes))
	values := make([]float32, int(capacity*layout.ElementsPerRow))

	scores := make([]float32, int(layout.Count))
	for first := uint64(tensor.FirstOffset); first < layout.Count; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		count := capacity
		if remaining := layout.Count - first; count > remaining {
			count = remaining
		}
		chunk := storage[:count*layout.BytesPerRow]
		if err := file.ReadTensorRange(info, first*layout.BytesPerRow, chunk); err != nil {
			return nil, fmt.Errorf("read output rows at %d: %w", first, err)
		}
		chunkValues := values[:count*layout.ElementsPerRow]
		if err := quant.DequantizeInto(info.Type, chunk, chunkValues); err != nil {
			return nil, fmt.Errorf("dequantize output rows at %d: %w", first, err)
		}
		for row := uint64(tensor.FirstOffset); row < count; row++ {
			var dot float64
			offset := int(row * layout.ElementsPerRow)
			for column, input := range vector {
				dot += float64(chunkValues[offset+column]) * float64(input)
			}
			scores[first+row] = float32(dot)
		}
		first += count
	}
	return scores, nil
}

// LoadHostLayer materializes one releasable layer.
func LoadHostLayer(
	ctx context.Context,
	file *gguf.File,
	info LayerWeights,
) (HostLayer, error) {
	var result HostLayer
	if err := loadHostLayerGraphFields(ctx, file, &info, &result); err != nil {
		return HostLayer{}, err
	}
	return result, nil
}

// GraphInputs builds zero-copy graph feeds.
func (layer *HostLayer) GraphInputs(
	builder *tensor.Builder,
	inventory *LayerWeights,
) (LayerGraphWeights, tensor.InputBindings[reference.Value], error) {
	if layer == nil || inventory == nil {
		return LayerGraphWeights{}, nil, errors.New("host layer is nil")
	}
	if builder == nil {
		return LayerGraphWeights{}, nil, errors.New("host layer graph builder is nil")
	}
	var feeds tensor.InputBindings[reference.Value]
	result := LayerGraphWeights{}
	values := reflect.ValueOf(layer).Elem()
	err := BindLayerGraphInventory(inventory, &result, func(slot LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
		host := values.Field(slot.index).Interface().(*reference.Value)
		if host == nil {
			return nil, fmt.Errorf("missing host tensor %q", info.Name)
		}
		node := builder.Input(info.Name, dtype.F32, host.Shape)
		feeds.Add(node, *host)
		return node, nil
	})
	if err != nil {
		return LayerGraphWeights{}, nil, err
	}
	if err := builder.Err(); err != nil {
		return LayerGraphWeights{}, nil, err
	}
	return result, feeds, nil
}

// WeightChunkSize bounds one host or device weight upload chunk in bytes.
const WeightChunkSize = 16 << 20
