package representation

import (
	"errors"
	"fmt"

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
		for token := range tokens {
			start := (token*len(order) + i) * width
			copy(result.Data[start:start+width], v[token*width:])
		}
	}
	return result, nil
}
