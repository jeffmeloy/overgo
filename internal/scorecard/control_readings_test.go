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

// TestARestorationControlCountsNoUnreadReading holds a restoration control to the readings its trials took (SQA-821):
// a trial whose attempt names no time to its whole output, or no load phase, where the protocol compares it, or no
// device peak, its device never sampled, where the protocol protects device memory, is short, never compared, so the
// record is inconclusive. A candidate whose whole output reads 0 ms had restored its key; a control whose builds, from
// before ServingObservation.Lost, dropped their failed device samples silently read a 0-byte peak a healthy candidate
// then displaced; and a candidate whose peak went unsampled held a cost it never measured. A run held on the host, every
// attempt's device sampled at its finish and holding nothing, reads 0 bytes as a reading, and restores.
func TestARestorationControlCountsNoUnreadReading(t *testing.T) {
	t.Parallel()
	control, candidate := strings.Repeat("a", 40), strings.Repeat("c", 40)
	frozen := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)
	const gibibyte = 1 << 30
	type attemptReadings struct {
		whole, load float64
		peak        uint64
		sampled     bool
	}
	judge := func(readings []runrecord.RestorationReading, read func(arm runrecord.RestorationArm, trial int) attemptReadings) RestorationControlVerdict {
		protocol := runrecord.RestorationProtocol{
			Model: testutil.ArtifactID(t, artifact.KindModel, "readings model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "readings recipe"),
			Task: recipe.TaskImageGen, Inputs: []runrecord.RestorationInput{{Path: "/models/readings", Bytes: 1000}}, Control: control, Start: runrecord.LoadStartDropped,
			Trials: RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts, Stop: runrecord.RestorationEveryTrial,
			FrozenUnixNS: frozen.UnixNano(), ID: testutil.ArtifactID(t, artifact.KindEvidence, "readings protocol"),
		}
		for _, reading := range readings {
			protocol.Comparisons = append(protocol.Comparisons, runrecord.RestorationComparison{Key: "scorecard-regressed-" + strings.ReplaceAll(string(reading), " ", "-"),
				Reading: reading, Target: 93, Margin: 40})
		}
		record := runrecord.RestorationRecord{Protocol: protocol.ID, Candidate: candidate,
			Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: control}, {Arm: runrecord.ArmCandidate, Commit: candidate}}}
		attempts := map[artifact.ID]runrecord.ServingObservation{}
		for index := range 2 * RestorationTrials {
			arm, code := runrecord.ArmControl, control
			if index%2 == 1 {
				arm, code = runrecord.ArmCandidate, candidate
			}
			took := read(arm, index/2)
			id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("readings attempt %d", index))
			observation := runrecord.ServingObservation{ID: id, Model: protocol.Model, Recipe: protocol.Recipe, Task: protocol.Task, CodeCommit: code,
				Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: frozen.Add(time.Duration(index+1) * time.Second).UnixNano(), MeasuredNS: uint64(took.whole * float64(time.Millisecond)),
				Resources: runrecord.ServingResources{PeakDeviceBytes: took.peak}}
			if took.load != 0 {
				observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(took.load * float64(time.Millisecond))}}
			}
			if took.sampled {
				observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: observation.MeasuredNS, DevicePeakBytes: took.peak}}
			}
			attempts[id] = observation
			record.Trials = append(record.Trials, runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: 1000}, SetupNS: 1, Attempt: id,
				WallNS: uint64(time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: gibibyte})
		}
		return JudgeRestorationControl(protocol, record, attempts)
	}
	// healthy is a trial read whole: the control's output in 417 ms, the candidate's in 54, each load 0.2 ms, each peak a
	// sampled gibibyte.
	healthy := func(arm runrecord.RestorationArm, _ int) attemptReadings {
		if arm == runrecord.ArmControl {
			return attemptReadings{whole: 417, load: 0.2, peak: gibibyte}
		}
		return attemptReadings{whole: 54, load: 0.2, peak: gibibyte}
	}
	except := func(arm runrecord.RestorationArm, trial int, change func(*attemptReadings)) func(runrecord.RestorationArm, int) attemptReadings {
		return func(at runrecord.RestorationArm, index int) attemptReadings {
			read := healthy(at, index)
			if at == arm && (trial < 0 || index == trial) {
				change(&read)
			}
			return read
		}
	}
	whole, both := []runrecord.RestorationReading{runrecord.ReadingWholeOutput}, []runrecord.RestorationReading{runrecord.ReadingWholeOutput, runrecord.ReadingLoad}
	for _, test := range []struct {
		name     string
		readings []runrecord.RestorationReading
		read     func(runrecord.RestorationArm, int) attemptReadings
		outcome  ControlOutcome
		says     string
	}{
		{"every trial read whole", both, healthy, ControlRestored, ""},
		{"a candidate whose whole output reads 0 ms", whole, except(runrecord.ArmCandidate, 2, func(read *attemptReadings) { read.whole = 0 }), ControlInconclusive,
			"trial 6's attempt names no time to the whole output"},
		{"a candidate that names no load phase", both, except(runrecord.ArmCandidate, 1, func(read *attemptReadings) { read.load = 0 }), ControlInconclusive,
			"trial 4's attempt names no load phase"},
		{"a control whose device peaks went unsampled", whole, except(runrecord.ArmControl, -1, func(read *attemptReadings) { read.peak = 0 }), ControlInconclusive,
			"trial 1's attempt names no device peak, its device never sampled"},
		{"a candidate whose device peak went unsampled", whole, except(runrecord.ArmCandidate, 4, func(read *attemptReadings) { read.peak = 0 }), ControlInconclusive,
			"trial 10's attempt names no device peak, its device never sampled"},
		{"a run held on the host, every device sampled at its finish and holding nothing", whole, func(arm runrecord.RestorationArm, index int) attemptReadings {
			read := healthy(arm, index)
			read.peak, read.sampled = 0, true
			return read
		}, ControlRestored, ""},
	} {
		verdict := judge(test.readings, test.read)
		said := strings.Join(append(append([]string{}, verdict.Rejected...), verdict.Short...), "; ")
		if verdict.Outcome != test.outcome || test.says != "" && !strings.Contains(said, test.says) {
			t.Errorf("%s: the control reads %s (%s); want %s, saying %q", test.name, verdict.Outcome, said, test.outcome, test.says)
		}
	}
}
