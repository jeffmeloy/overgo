package representation

import "overgo/internal/artifact"

// ProjectionEdit selects a linear map and an optional contiguous addition
// to its output or its weight. Offset counts elements in row-major order.
type ProjectionEdit struct {
	Site       string    `json:"site"`
	Offset     int       `json:"offset,omitzero"`
	Activation []float32 `json:"activation,omitempty"`
	Weight     []float32 `json:"weight,omitempty"`
}

// ProjectionReading holds the executed operands and output of one map.
// WeightBF16 contains the device's little-endian rows, one per output channel.
type ProjectionReading struct {
	Site       string      `json:"site"`
	Program    artifact.ID `json:"program"`
	Rows       int         `json:"rows"`
	Inputs     int         `json:"inputs"`
	Outputs    int         `json:"outputs"`
	Input      []float32   `json:"input"`
	WeightBF16 []byte      `json:"weight_bf16"`
	Output     []float32   `json:"output"`
	// Transfer readings retain the two pre-edit projections alongside the executed output.
	NativeOutput []float32 `json:"native_output,omitempty"`
	DonorInput   []float32 `json:"donor_input,omitempty"`
	DonorOutput  []float32 `json:"donor_output,omitempty"`
}
