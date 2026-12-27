package parity

import (
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/fixtureasset"
)

// Tensor binds a raw float32 asset to its shape, digest and optional probes.
type Tensor struct {
	Shape      []int     `json:"shape"`
	Sha256     string    `json:"sha256"`
	ProbeIndex []int     `json:"probe_index,omitempty"`
	ProbeValue []float64 `json:"probe_value,omitempty"`
	L2         float64   `json:"l2,omitempty"`
	Mean       float64   `json:"mean,omitempty"`
}

// Load verifies both the shape and digest before returning values.
func (tensor Tensor) Load(fixturesDir, asset string) ([]float32, error) {
	elements, ok := checked.ProductInt(tensor.Shape...)
	if !ok || len(tensor.Shape) == 0 || elements <= 0 {
		return nil, fmt.Errorf("%s has invalid shape %v", asset, tensor.Shape)
	}
	return fixtureasset.LoadF32(fixturesDir, asset, tensor.Sha256, elements)
}
