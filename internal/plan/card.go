package plan

import (
	"slices"
	"strings"

	"overgo/internal/runrecord"
)

// CardCheckSetting is the environment variable the gate sets automatically when
// running a check on the card (OnTheCard), without requiring it to be hand-typed
// in plan verify commands (SQA-620).
const CardCheckSetting = "OVERGO_CUDA_TEST=1"

// OnTheCard says a step's check runs on the graphics card: it builds with a
// card tag (runrecord.CardTags: modeltest, integration or cudatest, SQA-620).
func OnTheCard(verify string) bool {
	parsed, err := runrecord.ParseVerify(verify)
	return err == nil && parsed.BuildsCardTags()
}

// JudgedByEveryModel says a step's check reads the whole scorecard a cycle publishes: one of its commands runs
// cmd/validate -scorecard naming no one gap (-gap, a decline's check, judged by its model's cells). A campaign's closing
// measurement is such a step (moss-close/run), and the run that passes it was started outside the session by a launcher
// of validate's phases, with neither the cycle's credit nor its execution identity, so a restart would measure again
// every cell it had finished (SQA-502). Only a field that begins with a dash names a flag, so a gap named like a
// flag (-gap gap) is still a gap read. Its check only reads a publication, so it is not OnTheCard: landing it takes no
// card lease and sets no CardCheckSetting; its work, the cycle that publishes, is what needs the card (NeedsTheCard).
func JudgedByEveryModel(verify string) bool {
	parsed, err := runrecord.ParseVerify(verify)
	return err == nil && slices.ContainsFunc(parsed.Segments, func(segment runrecord.VerifySegment) bool {
		if len(segment.Fields) < 3 || !slices.Equal(segment.Fields[:3], []string{"go", "run", "./cmd/validate"}) {
			return false
		}
		flags := map[string]bool{}
		for _, field := range segment.Fields[3:] {
			if flag, named := strings.CutPrefix(field, "-"); named {
				name, _, _ := strings.Cut(strings.TrimPrefix(flag, "-"), "=")
				flags[name] = true
			}
		}
		return flags["scorecard"] && !flags["gap"]
	})
}

// NeedsTheCard says the step's work needs the graphics card: its check builds with a card tag (OnTheCard, SQA-620),
// it is a full measurement whose work is a cycle of every model (JudgedByEveryModel, SQA-774), or it is marked as live
// card work its host check cannot show (CardWork: a profile whose verifier reads the receipts it recorded). A gap read
// (-scorecard -gap) and an unmarked host check need none. This orders work only; what a landing holds for the check is
// OnTheCard's.
func (step Step) NeedsTheCard() bool {
	return step.CardWork || OnTheCard(step.Verify) || JudgedByEveryModel(step.Verify)
}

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
