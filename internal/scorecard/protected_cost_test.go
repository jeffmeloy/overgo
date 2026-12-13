package scorecard

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testutil"
)

// TestAProtectedCostIsHeldByTheControlsOwnNoise holds a restoration control's protected costs to the rule every
// allowance of the scorecard is derived by, never to a bare rise of the median (no-made-up-thresholds). The harness
// shakedown of 2026-12-13 (Un-0 image, record 02fc990b33f6) read the control's processor time at 1613, 1641, 1605, 1715
// and 1587 ms and the candidate's at 1938, 1843, 1947, 1986 and 1827 ms, while the candidate's whole output fell from
// about 417 ms to 54: a 13% rise the control's own trials allow (its median plus eight times their consecutive spread,
// 2201 ms), so the candidate is restored, where the control's largest trial had read it regressed. A candidate whose
// processor time rises past that allowance, its timing back, has displaced its cost, which is no regression; a candidate
// slower than its margin regressed, whatever its costs.
func TestAProtectedCostIsHeldByTheControlsOwnNoise(t *testing.T) {
	t.Parallel()
	control, candidate := strings.Repeat("a", 40), strings.Repeat("c", 40)
	frozen := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)
	protocol := runrecord.RestorationProtocol{
		Comparisons: []runrecord.RestorationComparison{{Key: "scorecard-regressed-4f4c71f5d82471cf", Reading: runrecord.ReadingWholeOutput, Target: 93.03873200000018, Margin: 39.71570400000019}},
		Model:       testutil.ArtifactID(t, artifact.KindModel, "protected cost model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "protected cost recipe"),
		Task: recipe.TaskImageGen, Inputs: []runrecord.RestorationInput{{Path: "/models/un-0", Bytes: 119892}}, Control: control, Start: runrecord.LoadStartDropped,
		Trials: RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts, Stop: runrecord.RestorationEveryTrial,
		FrozenUnixNS: frozen.UnixNano(), ID: testutil.ArtifactID(t, artifact.KindEvidence, "protected cost protocol"),
	}
	controlWhole, controlCPU := []float64{416.6, 421.4, 394.8, 417.8, 412.5}, []float64{1613.2, 1641.3, 1604.5, 1714.6, 1586.7}
	shakedownWhole, shakedownCPU := []float64{54.0, 54.5, 53.4, 55.4, 55.5}, []float64{1938.2, 1843.0, 1946.6, 1985.6, 1826.7}
	judge := func(candidateWhole, candidateCPU []float64) RestorationControlVerdict {
		record := runrecord.RestorationRecord{Protocol: protocol.ID, Candidate: candidate,
			Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: control}, {Arm: runrecord.ArmCandidate, Commit: candidate}}}
		attempts := map[artifact.ID]runrecord.ServingObservation{}
		for index := range 2 * RestorationTrials {
			arm, code, whole, processor := runrecord.ArmControl, control, controlWhole[index/2], controlCPU[index/2]
			if index%2 == 1 {
				arm, code, whole, processor = runrecord.ArmCandidate, candidate, candidateWhole[index/2], candidateCPU[index/2]
			}
			id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("protected cost attempt %d", index))
			attempts[id] = runrecord.ServingObservation{ID: id, Model: protocol.Model, Recipe: protocol.Recipe, Task: protocol.Task, CodeCommit: code,
				Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: frozen.Add(time.Duration(index+1) * time.Second).UnixNano(), MeasuredNS: uint64(whole * float64(time.Millisecond)),
				Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(200 * time.Microsecond)}},
				// Un-0 runs on the host: each of the shakedown's attempts sampled its device at its finish, holding nothing.
				Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: uint64(whole * float64(time.Millisecond))}}}
			record.Trials = append(record.Trials, runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: 119892}, SetupNS: 1, Attempt: id,
				WallNS: uint64(time.Second), UserNS: uint64(processor * float64(time.Millisecond)), SystemNS: 1, PeakHostBytes: 917442560})
		}
		return JudgeRestorationControl(protocol, record, attempts)
	}
	processorHeld := func(verdict RestorationControlVerdict) bool {
		for _, cost := range verdict.Costs {
			if cost.Cost == runrecord.CostProcessor {
				return cost.Held
			}
		}
		return false
	}
	for _, test := range []struct {
		name             string
		whole, processor []float64
		outcome          ControlOutcome
		held             bool
	}{
		{"the shakedown's candidate, 13% more processor time within the control's own noise", shakedownWhole, shakedownCPU, ControlRestored, true},
		{"a candidate whose processor time rises past the control's noise", shakedownWhole, []float64{2600, 2650, 2580, 2700, 2620}, ControlOutcome("cost displaced"), false},
		{"a candidate slower than its margin, its costs held", []float64{470, 468, 472, 475, 466}, shakedownCPU, ControlRegressed, true},
		{"a candidate slower than its margin that raised its costs too", []float64{470, 468, 472, 475, 466}, []float64{2600, 2650, 2580, 2700, 2620}, ControlRegressed, false},
	} {
		verdict := judge(test.whole, test.processor)
		if verdict.Outcome != test.outcome || len(verdict.Comparisons) != 1 || verdict.Comparisons[0].Outcome != test.outcome || processorHeld(verdict) != test.held {
			t.Errorf("%s: judged %s (%+v, processor time held %t, %v %v); want %s with processor time held %t", test.name, verdict.Outcome, verdict.Comparisons, processorHeld(verdict),
				verdict.Rejected, verdict.Short, test.outcome, test.held)
		}
	}
}
