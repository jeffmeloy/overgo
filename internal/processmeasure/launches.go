package processmeasure

import "context"

// AttentionShape is what an attention a run launched was: its query and key tokens, its query and key/value heads, the
// channels of a head, the sequences it took at once (a guidance pass batched beside its conditioned one is a second
// sequence), and what its scores were masked or biased by.
type AttentionShape struct {
	QueryTokens   uint32 `json:"query_tokens"`
	KeyTokens     uint32 `json:"key_tokens"`
	QueryHeads    uint32 `json:"query_heads"`
	KeyValueHeads uint32 `json:"key_value_heads"`
	Width         uint32 `json:"width"`
	Sequences     uint32 `json:"sequences"`
	KeyBias       bool   `json:"key_bias,omitzero"`
	Causal        bool   `json:"causal,omitzero"`
	BlockMask     bool   `json:"block_mask,omitzero"`
}

const (
	// LaunchPhaseKernel measures the kernel that computes the operation.
	LaunchPhaseKernel = "kernel"
	// LaunchPhasePreparation measures kernels that pack the operation's inputs.
	LaunchPhasePreparation = "preparation"
	// LaunchPhaseHostGap measures CPU time between submissions, which can overlap device work.
	LaunchPhaseHostGap = "host gap"
	// LaunchPhaseLibrary measures one library call between stream events.
	LaunchPhaseLibrary = "library interval"
	// LaunchPhaseStreamGap measures the interval between kernels on the device clock.
	LaunchPhaseStreamGap = "stream gap"
)

// Launch records elapsed milliseconds and count for one phase, operation,
// attention geometry and kernel or library call.
type Launch struct {
	read             *FloorReader
	Device           string          `json:"device,omitempty"`
	Work             LaunchWork      `json:"work,omitzero"`
	Floor            *LaunchFloor    `json:"floor,omitempty"`
	FloorUnavailable string          `json:"floor_unavailable,omitempty"`
	Part             string          `json:"part"`
	Attention        *AttentionShape `json:"attention,omitempty"`
	Phase            string          `json:"phase"`
	Kernel           string          `json:"kernel"`
	Launches         int             `json:"launches"`
	Milliseconds     float64         `json:"ms"`
}

// LaunchRecorder takes the launches of one workflow section, including its
// device workers. Independent sections can run concurrently.
type LaunchRecorder func(Launch)

// Recorder returns the section's launch recorder. An ordinary run has none.
func Recorder(ctx context.Context) LaunchRecorder {
	if ctx != nil {
		if stages, _ := ctx.Value(stagesKey{}).(*Stages); stages != nil {
			return stages.Launches
		}
	}
	return nil
}

// FloorReader fills the individual times of one matching device operation.
type FloorReader func(LaunchWork, []float64) error

// Add lends the worker's reader to the section only during this call. A raw
// recorder may keep the launch, but cannot keep the worker or its context.
func (record LaunchRecorder) Add(l Launch, read FloorReader) {
	if record != nil {
		if read != nil {
			l.read = &read
			defer func() { read = nil }()
		}
		record(l)
	}
}

// LaunchWork describes the actual call, including a staged product's chunk and
// output stride. A copy matches Bytes of total reads and writes. A product
// multiplies DType matrices (RightDType where different) to give Rows by
// Columns values of Output.
type LaunchWork struct {
	Bytes      uint64 `json:"bytes,omitzero"`
	Rows       uint32 `json:"rows"`
	Columns    uint32 `json:"columns,omitzero"`
	Inner      uint32 `json:"inner,omitzero"`
	Stride     uint32 `json:"stride,omitzero"`
	DType      string `json:"dtype"`
	RightDType string `json:"right_dtype,omitempty"`
	Output     string `json:"output_dtype"`
}

// LaunchFloor retains the five individual device readings in submission order.
// The median, consecutive spread and excess are totals over the group's launches.
type LaunchFloor struct {
	Kind         string     `json:"kind"`
	ReadsMS      [5]float64 `json:"reads_ms"`
	Milliseconds float64    `json:"ms"`
	SpreadMS     float64    `json:"spread_ms"`
	ExcessMS     float64    `json:"excess_ms"`
}
