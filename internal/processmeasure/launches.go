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
	// LaunchPhaseLibrary measures a stream interval containing library calls.
	LaunchPhaseLibrary = "library interval"
	// LaunchPhaseStreamGap measures the interval between kernels on the device clock.
	LaunchPhaseStreamGap = "stream gap"
)

// Launch records elapsed milliseconds and count for one phase, operation,
// attention geometry and kernel or intervening library sequence.
type Launch struct {
	Part         string          `json:"part"`
	Attention    *AttentionShape `json:"attention,omitempty"`
	Phase        string          `json:"phase"`
	Kernel       string          `json:"kernel"`
	Launches     int             `json:"launches"`
	Milliseconds float64         `json:"ms"`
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

// Add records a single timed launch or interval in the section.
func (record LaunchRecorder) Add(part string, attention *AttentionShape, phase, kernel string, milliseconds float64) {
	if record != nil {
		record(Launch{Part: part, Attention: attention, Phase: phase, Kernel: kernel, Launches: 1, Milliseconds: milliseconds})
	}
}
