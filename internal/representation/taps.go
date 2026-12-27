package representation

import (
	"errors"
	"fmt"
	"iter"

	"overgo/internal/checked"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
)

// StackTaps joins complete layer matrices in token, requested tap and channel order.
func StackTaps(order []int32, values map[int32]reference.Value, width, tokens int) (reference.Value, error) {
	count, ok := checked.ProductInt(width, len(order), tokens)
	if width <= 0 || tokens <= 0 || !ok || count == 0 {
		return reference.Value{}, errors.New("representation: invalid tap extent")
	}
	for _, layer := range order {
		extent, rows, valid := values[layer].MatrixExtents()
		if !valid || extent != width || rows != tokens {
			return reference.Value{}, fmt.Errorf("representation: missing or incomplete layer %d", layer)
		}
	}
	result := reference.Value{Shape: tensor.MustShape(uint64(count/tokens), uint64(tokens)), Data: make([]float32, count)}
	for i, layer := range order {
		v := values[layer].Data
		rows, err := TapRows(result, len(order), i)
		if err != nil {
			return reference.Value{}, err
		}
		for token, row := range rows {
			copy(row, v[token*width:])
		}
	}
	return result, nil
}

// TapRows visits one requested tap's channel slice per token in order.
// Each slice aliases the stack and is capped at the row boundary.
func TapRows(stack reference.Value, taps, index int) (iter.Seq2[int, []float32], error) {
	stride, tokens, valid := stack.MatrixExtents()
	if !valid || taps <= 0 || index < 0 || index >= taps || stride%taps != 0 {
		return nil, errors.New("representation: invalid tap matrix or index")
	}
	width := stride / taps
	return func(yield func(int, []float32) bool) {
		for token := range tokens {
			start := token*stride + index*width
			end := start + width
			if !yield(token, stack.Data[start:end:end]) {
				return
			}
		}
	}, nil
}
