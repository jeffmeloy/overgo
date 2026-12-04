package plan

import "overgo/internal/runrecord"

// CardCheckSetting is the environment variable the gate sets automatically when
// running a cycle-tag check (OnTheCard), without requiring it to be hand-typed
// in plan verify commands (SQA-620).
const CardCheckSetting = "OVERGO_CUDA_TEST=1"

// OnTheCard says a step's check runs on the graphics card: it builds with a
// cycle build tag (runrecord.CycleTags: modeltest or integration, SQA-620).
func OnTheCard(verify string) bool {
	parsed, err := runrecord.ParseVerify(verify)
	return err == nil && parsed.BuildsCycleTags()
}

// NeedsTheCard says the step's work needs the graphics card, derived solely
// from whether its check builds with a cycle tag (SQA-620).
func (step Step) NeedsTheCard() bool { return OnTheCard(step.Verify) }

// cardHolder names who holds the graphics card at this reading: the measurement
// run while it measures (MeasurementRun.HoldsTheCard), else empty. Background
// cycle lanes yield between tests and do not reorder dispatch (SQA-584).
func cardHolder(run MeasurementRun, recorded bool) string {
	if recorded && run.HoldsTheCard() {
		return "the measurement run"
	}
	return ""
}

// cardWaits says the step waits for the card at this reading: it needs the card and another holds it.
func (document Plan) cardWaits(step Step) bool {
	return document.cardHolder != "" && step.NeedsTheCard()
}
