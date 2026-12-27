// Package metric names the user scorecard's columns and the kinds of gap it
// files. It imports nothing, so a tool that only speaks of a metric -- the
// landing that measures a slice, a message that predicts one, a plan that
// declares the gaps its campaign takes -- does not link the store and the
// device stack the scorecard reads.
package metric

// Name names one scorecard column; a landing message predicts a metric by
// this exact name.
type Name string

// FirstOutput is how long a user waits for the first output.
const FirstOutput Name = "first-output"

// Throughput is how fast output arrives once it starts.
const Throughput Name = "throughput"

// Quality is the headline score on held-out evaluation cases.
const Quality Name = "held-out-quality"

// Failures is the share of attempts that failed.
const Failures Name = "failure-rate"

// Load is how long the model takes to load.
const Load Name = "load-time"

// PeakMemory is the most device memory the model held.
const PeakMemory Name = "peak-device-memory"

// PeakHostMemory is informational and stays outside the columns that file gaps.
const PeakHostMemory Name = "peak-host-memory"

// SetupSteps is how many steps took the model from registration to active.
const SetupSteps Name = "setup-steps"

// Columns is the column order: the order a user meets them.
var Columns = []Name{FirstOutput, Throughput, Quality, Failures, Load, PeakMemory, SetupSteps}

// GapKind names a kind of gap the scorecard files as a row, the middle of the
// gap's key: what a campaign's plan declares it takes (plan.Plan.CampaignGaps).
type GapKind string

// The kinds of gap. Their names order the rows: trained models that fall below
// their base, then failures a user met, then reference ceilings exceeded, then
// declines, then training targets no verdict meets, then served paths to
// compare with a reference output, then measurements to take, then held-out
// evaluations to define.
const (
	// BelowBase is a trained model's held-out quality below its base model's, judged against its base, not the reference.
	BelowBase GapKind = "below-base"
	// Failing is a failure-rate above zero.
	Failing GapKind = "failing"
	// Reference is a user-size cell worse than its declared external workflow's ceiling.
	Reference GapKind = "reference"
	// Regressed is a cell that declined against its reference by more than the reference allows.
	Regressed GapKind = "regressed"
	// Training is a declared training target no verdict meets; its key names the model.
	Training GapKind = "train"
	// Uncompared is a served path no reference output was compared with.
	Uncompared GapKind = "uncompared"
	// Unmeasured is a cell no reading of its own measures, which the next measurement cycle measures.
	Unmeasured GapKind = "unmeasured"
	// Unscored is a held-out quality whose evaluation is only proposed: an evaluation to build.
	Unscored GapKind = "unscored"
)

// GapKinds is every kind of gap, in the order their rows sort.
var GapKinds = []GapKind{BelowBase, Failing, Reference, Regressed, Training, Uncompared, Unmeasured, Unscored}

// Record is one scorecard slice as the benchmark prints it and a landing's
// trailer carries it. A record with only a slice, an identity and a model
// says what a run selected before it measured, so a crash keeps what it was
// measuring. A measured record carries the outputs and its metrics, a failed
// one the cause and a failure-rate of one; an unmeasured one says why the
// slice could not run. A metric the slice does not measure is absent, never
// zero.
type Record struct {
	Slice      string           `json:"slice,omitempty"`
	Identity   string           `json:"identity,omitempty"`
	Model      string           `json:"model,omitempty"`
	Outputs    string           `json:"outputs,omitempty"`
	Failure    string           `json:"failure,omitempty"`
	Unmeasured string           `json:"unmeasured,omitempty"`
	Metrics    map[Name]float64 `json:"metrics,omitempty"`
}
