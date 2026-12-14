package scorecard

import (
	"fmt"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/tensorstats"
)

// CalibrationVerdict is what a record of a frozen control-against-control calibration shows
// (JudgeRestorationCalibration): the checks every restoration record's trials are held to (Trials: why it is rejected or
// short, each arm's starts and failures, each trial's costs); the noise envelope its readings give, read in the order
// they ran (ReadingAllowance, the one envelope every allowance of the scorecard is); its second arm's paired loss
// against its first, both the same commit, and that loss bounded against the cap at the frozen confidence; the trials
// an arm at which a true loss of the cap would be resolved at the frozen confidence and power
// (tensorstats.NoninferiorityTrials); the margin a comparison of the key applies once, the smaller of the noise and the
// cap; and whether the calibration is adequate, with why where it is not.
type CalibrationVerdict struct {
	Calibration, Record artifact.ID
	Trials              RestorationControlVerdict
	Noise               float64
	Estimate            tensorstats.LossEstimate
	Bound               tensorstats.LossBound
	Needed              int
	Margin              float64
	Adequate            bool
	Why                 []string
}

// JudgeRestorationCalibration judges a record of a frozen calibration by the serving attempts its trials handed off.
// Its trials are held to everything a matched control's are (JudgeRestorationControl: distinct attempts in the order
// they ran, one environment, matched starts, no fallback, five or more trials an arm, every reading read), its
// candidate being its control's own commit. It is adequate only where those hold and its power is computed, not
// asserted: with the trials an arm it froze and the deviation its own paired losses read, a true loss equal to its cap
// is resolved by the one-sided bound (tensorstats.NoninferiorityTrials at the frozen confidence and power needs no more
// trials than it froze), and its second arm, the same code as its first, is bound below the cap (tensorstats.BoundLoss).
// A calibration whose noise exceeds what its trials can resolve against its cap has inadequate power and grants no
// margin.
func JudgeRestorationCalibration(calibration runrecord.RestorationCalibration, record runrecord.RestorationRecord,
	attempts map[artifact.ID]runrecord.ServingObservation) CalibrationVerdict {
	protocol := calibration.Protocol()
	trials, compared := judgeTrials(protocol, record, attempts, true)
	verdict := CalibrationVerdict{Calibration: calibration.ID, Record: record.ID, Trials: trials}
	reading := protocol.Comparisons[0].Reading
	first, second := compared[runrecord.ArmControl], compared[runrecord.ArmCandidate]
	var ordered, losses []float64
	for index := range min(len(first), len(second)) {
		control, candidate := first[index].readings[reading], second[index].readings[reading]
		ordered, losses = append(ordered, control, candidate), append(losses, candidate-control)
	}
	why := func(format string, args ...any) { verdict.Why = append(verdict.Why, fmt.Sprintf(format, args...)) }
	estimate, estimated := tensorstats.EstimateLoss(losses)
	switch {
	case len(trials.Rejected) > 0 || len(trials.Short) > 0:
		why("its trials are no complete calibration: %s", strings.Join(append(append([]string{}, trials.Rejected...), trials.Short...), "; "))
	case !estimated:
		why("its %d pairs leave its loss no degree of freedom", len(losses))
	default:
		verdict.Noise = ReadingAllowance(ordered)
		verdict.Margin = min(verdict.Noise, calibration.Cap)
		verdict.Estimate = estimate
		verdict.Bound = tensorstats.BoundLoss(estimate, calibration.Cap, calibration.Confidence)
		verdict.Needed = tensorstats.NoninferiorityTrials(calibration.Cap, estimate.Deviation, calibration.Confidence, calibration.Power, 1)
		if verdict.Needed > protocol.Trials {
			why("a true loss of its cap, %g ms, is resolved only by %d trials an arm at confidence %g and power %g, more than the %d it froze: its power is inadequate",
				calibration.Cap, verdict.Needed, calibration.Confidence, calibration.Power, protocol.Trials)
		}
		if !verdict.Bound.Held {
			why("its second arm, the same commit as its first, is not bound below its cap: the loss reads up to %g ms at confidence %g, against a cap of %g ms",
				verdict.Bound.Upper, calibration.Confidence, calibration.Cap)
		}
	}
	verdict.Adequate = len(verdict.Why) == 0
	if !verdict.Adequate {
		verdict.Margin = 0
	}
	return verdict
}
