package scorecard

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// RestorationTrials is how many trials each arm of a restoration control runs: as many attempts as judge a cell under
// a new environment (OwnAttempts), so a control and its candidate are each read as the scorecard reads a cell it judges
// for the first time.
const RestorationTrials = fewestReadings

// ControlOutcome is what a restoration control says of one key, or of the whole record.
type ControlOutcome string

const (
	// ControlRestored is a candidate no slower than its control by more than the margin, raising no protected cost.
	ControlRestored ControlOutcome = "restored"
	// ControlRegressed is a candidate slower than its control by more than the margin.
	ControlRegressed ControlOutcome = "regressed"
	// ControlDisplaced is a candidate within its margin that raised a protected cost beyond what the control's own
	// trials allow: the timing's cost moved elsewhere, so it is not restored.
	ControlDisplaced ControlOutcome = "cost displaced"
	// ControlInconclusive is a record short of what the protocol froze: a trial missing, failed in both arms, or
	// started from another page-cache state, so fewer trials than judge a cell are compared.
	ControlInconclusive ControlOutcome = "inconclusive"
	// ControlRejected is a record that is no evidence for the protocol: measured under another one, on changed inputs,
	// out of its order, past its stop rule, by another commit, before the freeze, or by a fallback.
	ControlRejected ControlOutcome = "rejected"
)

// Complete says a record judged so measured all its protocol froze and decides its keys: restored, regressed or its cost
// displaced, as against one rejected or short of its protocol.
func (outcome ControlOutcome) Complete() bool {
	return outcome == ControlRestored || outcome == ControlRegressed || outcome == ControlDisplaced
}

// ControlComparison is one key's comparison: the reading, the target the plan holds it to, the margin, the medians of
// the two arms' compared trials, and the outcome.
type ControlComparison struct {
	Key                string
	Reading            runrecord.RestorationReading
	Target, Margin     float64
	Control, Candidate float64
	Outcome            ControlOutcome
}

// String reports both measurements and the allowance in their native unit.
func (c ControlComparison) String() string {
	unit := c.Reading.Unit()
	return fmt.Sprintf("%s %s control %.6g %s, candidate %.6g %s, margin %g %s: %s", c.Key, c.Reading, c.Control, unit, c.Candidate, unit, c.Margin, unit, c.Outcome)
}

// ControlCost is one protected cost: the control's median and the candidate's, how far the candidate may stand above
// the control (the allowance the control's own trials give, ReadingAllowance; for failures, failureNoise, their counts
// compared), and whether the candidate held it.
type ControlCost struct {
	Cost                          runrecord.RestorationCost
	Control, Candidate, Allowance float64
	Held                          bool
}

// ControlStarts are the trials of one arm by the page-cache state their load started from, as the run's own drop
// recorded it just before the arm's process started: dropped, partly or wholly resident, or unknown where nothing was
// recorded. Only trials started from the protocol's state are compared, and of a resident start only trials whose
// inputs were resident whole, to the count's own resolution (residentResolution); the others stay visible here.
type ControlStarts struct {
	Dropped, PartlyResident, Unknown []int
}

// RestorationControlVerdict is what a record of a frozen protocol shows: why it is no evidence (Rejected), why it is
// short of the protocol (Short), each key's comparison, each protected cost, each arm's trials by their start and the
// trials of each that failed, every trial's own costs, compared or not, and the outcome over all of them.
type RestorationControlVerdict struct {
	Protocol, Record artifact.ID
	Outcome          ControlOutcome
	Rejected, Short  []string
	Comparisons      []ControlComparison
	Costs            []ControlCost
	Starts           map[runrecord.RestorationArm]ControlStarts
	Failed           map[runrecord.RestorationArm][]int
	Trials           []ControlTrial
}

// ControlTrial is what one trial of a record cost, whether it was compared or not: its place and arm, the attempt it
// handed off, its process's wall, processor time and peak resident memory, its failure, whether its readings were
// compared, and why it was kept apart where it was, though it succeeded: a resident start it did not begin from, or
// work measured beside it. A failed, short, kept apart or rejected trial keeps its costs here, where no comparison
// reads them.
type ControlTrial struct {
	Sequence                           int
	Arm                                runrecord.RestorationArm
	Attempt                            artifact.ID
	WallNS, ProcessorNS, PeakHostBytes uint64
	Failure                            string
	Compared                           bool
	Apart                              string
}

// controlRead is what one compared trial read: each reading the protocol's comparisons take, and each cost.
type controlRead struct {
	readings map[string]float64
	costs    map[runrecord.RestorationCost]float64
}

// JudgeRestorationControl judges a record of a frozen protocol by the serving attempts its trials handed off
// (attempts, by identity). The record is rejected, and grants nothing, when it was measured under another protocol,
// its protocol freezes fewer trials than judge a cell (RestorationTrials), its candidate is the control's commit, an
// arm built another commit than its own, its trials ran out of the frozen order or past its stop rule, a trial ran on
// changed inputs or machine, two trials handed off one attempt (an attempt is one trial's, however many readings it
// supplies), an attempt started no later than the attempt of the trial before it, so the attempts ran in another order
// than the trials, the attempts ran in more than one environment, an attempt measured another cell, request or policy
// than the protocol's or was made by another commit than its arm's, a trial started before the protocol was frozen, or
// an attempt fell back to another residency or lost part of its record. A record judged again later is judged by the
// same rules, so a duplicate trial is rejected on replay as on its run. It is inconclusive when it ran fewer trials than the protocol froze, a trial
// handed off no attempt or recorded no wall, processor time or peak memory, an arm's build failed, or fewer than the
// frozen trials of an arm both succeeded, read every reading it compares (trialReadings), and started from the
// protocol's page-cache state: a partly resident or unrecorded start is kept apart (Starts), never compared with a
// dropped one, and where the protocol starts resident, a trial whose inputs were not resident whole as it began, to the
// count's own resolution (residentResolution), did not begin from that start, which the run prepares before each trial:
// it is kept apart, saying so (ControlTrial.Apart), and voids nothing, so a cold control is never compared with a warm
// candidate and the record is short only where too few trials of an arm remain. A trial measured beside other work is
// short, saying so, and once every check has read it, kept apart and never compared (ControlTrial.Apart). A trial that
// counts more resident bytes than its inputs hold is an impossible count, and rejects it. A failed trial is counted (Failed) and
// compared as a cost. Otherwise each key is regressed when its candidate's median is more than its control's median plus
// its margin, its cost displaced when it is not but a protected cost rose beyond what the control's own trials allow
// (judge), and restored when neither.
func JudgeRestorationControl(protocol runrecord.RestorationProtocol, record runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) RestorationControlVerdict {
	verdict, compared := judgeTrials(protocol, record, attempts, false)
	verdict.judge(protocol, compared)
	return verdict
}

// judgeTrials is everything JudgeRestorationControl checks of a record before it compares: why it is rejected or short,
// each arm's starts, failures and trials, and each arm's compared readings in the order they ran. Where selfControl
// holds, the record is a control-against-control calibration's (RestorationCalibration), whose candidate is its
// control's own commit and must be; otherwise a candidate that is the control's commit rejects it.
func judgeTrials(protocol runrecord.RestorationProtocol, record runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation,
	selfControl bool) (RestorationControlVerdict, map[runrecord.RestorationArm][]controlRead) {
	verdict := RestorationControlVerdict{Protocol: protocol.ID, Record: record.ID, Starts: map[runrecord.RestorationArm]ControlStarts{}, Failed: map[runrecord.RestorationArm][]int{}}
	reject := func(format string, args ...any) {
		verdict.Rejected = append(verdict.Rejected, fmt.Sprintf(format, args...))
	}
	short := func(format string, args ...any) { verdict.Short = append(verdict.Short, fmt.Sprintf(format, args...)) }
	if record.Protocol != protocol.ID {
		reject("it was measured under protocol %s, not %s: a protocol changed after it was frozen is another comparison", record.Protocol, protocol.ID)
	}
	if protocol.Trials < RestorationTrials {
		reject("its protocol freezes %d trials an arm, fewer than the %d that judge a cell", protocol.Trials, RestorationTrials)
	}
	switch {
	case !selfControl && record.Candidate == protocol.Control:
		reject("its candidate is the control's own commit %.12s", protocol.Control)
	case selfControl && record.Candidate != protocol.Control:
		reject("a calibration's candidate is its control's own commit %.12s, not %.12s", protocol.Control, record.Candidate)
	}
	commits := map[runrecord.RestorationArm]string{runrecord.ArmControl: protocol.Control, runrecord.ArmCandidate: record.Candidate}
	for _, arm := range []runrecord.RestorationArm{runrecord.ArmControl, runrecord.ArmCandidate} {
		at := slices.IndexFunc(record.Builds, func(build runrecord.RestorationBuild) bool { return build.Arm == arm })
		switch {
		case at < 0:
			short("its %s arm records no build", arm)
		case record.Builds[at].Commit != commits[arm]:
			reject("its %s arm built %.12s, not %.12s", arm, record.Builds[at].Commit, commits[arm])
		case record.Builds[at].Failure != "":
			short("its %s arm's build failed: %s", arm, record.Builds[at].Failure)
		}
	}
	frozen := 2 * protocol.Trials
	if len(record.Trials) > frozen {
		reject("it ran %d trials, more than the %d its stop rule (%s) allows", len(record.Trials), frozen, protocol.Stop)
	} else if len(record.Trials) < frozen {
		short("it ran %d of the %d trials its protocol froze", len(record.Trials), frozen)
	}
	compared := map[runrecord.RestorationArm][]controlRead{}
	residencies := map[recipe.RealizedResidency][]int{}
	environments := map[artifact.ID][]int{}
	handed := map[artifact.ID]int{}
	var before struct {
		sequence int
		started  int64
	}
trials:
	for index, trial := range record.Trials {
		verdict.Trials = append(verdict.Trials, ControlTrial{Sequence: trial.Sequence, Arm: trial.Arm, Attempt: trial.Attempt, WallNS: trial.WallNS,
			ProcessorNS: trial.UserNS + trial.SystemNS, PeakHostBytes: trial.PeakHostBytes, Failure: cmp.Or(trial.Failure, trial.Changed)})
		arm := runrecord.ArmControl
		if index%2 == 1 {
			arm = runrecord.ArmCandidate
		}
		if trial.Sequence != index+1 || trial.Arm != arm {
			reject("trial %d of the %s arm stands at place %d of the run, out of the frozen order (%s)", trial.Sequence, trial.Arm, index+1, protocol.Order)
			continue
		}
		if trial.Changed != "" {
			reject("trial %d found its frozen inputs or machine changed: %s", trial.Sequence, trial.Changed)
			continue
		}
		starts := verdict.Starts[arm]
		start := trial.Cache.Start()
		switch start {
		case runrecord.LoadStartDropped:
			starts.Dropped = append(starts.Dropped, trial.Sequence)
		case runrecord.LoadStartResident:
			starts.PartlyResident = append(starts.PartlyResident, trial.Sequence)
		default:
			starts.Unknown = append(starts.Unknown, trial.Sequence)
		}
		verdict.Starts[arm] = starts
		if trial.Cache.FileBytes != 0 && trial.Cache.FileBytes != protocol.InputBytes() {
			reject("trial %d's inputs held %d bytes, not the %d the protocol froze", trial.Sequence, trial.Cache.FileBytes, protocol.InputBytes())
		}
		if trial.Cache.ResidentBytes > trial.Cache.FileBytes {
			reject("trial %d counted %d of its inputs' %d bytes resident, more than they hold: an impossible count", trial.Sequence, trial.Cache.ResidentBytes, trial.Cache.FileBytes)
		}
		if trial.WallNS == 0 || trial.UserNS+trial.SystemNS == 0 || trial.PeakHostBytes == 0 {
			short("trial %d records no wall, processor time or peak memory of its process", trial.Sequence)
		}
		if len(trial.Competing) > 0 {
			short("trial %d was measured beside %s, so it is kept apart", trial.Sequence, strings.Join(trial.Competing, ", "))
		}
		if !trial.Attempt.Valid() {
			if trial.Failure != "" {
				verdict.Failed[arm] = append(verdict.Failed[arm], trial.Sequence)
			} else {
				short("trial %d handed off no serving attempt and records no failure", trial.Sequence)
			}
			continue
		}
		var requests []runrecord.ServingObservation
		for i, id := range trial.Attempts() {
			if first, again := handed[id]; again {
				reject("trial %d handed off attempt %s, which trial %d handed off already: an attempt is one trial's, counted once", trial.Sequence, id, first)
				continue trials
			}
			handed[id] = trial.Sequence
			observation, found := attempts[id]
			if found {
				if observation.StartedUnixNS <= before.started {
					reject("trial %d's attempt started at %d ns, no later than trial %d's at %d: its attempts ran in another order than its trials",
						trial.Sequence, observation.StartedUnixNS, before.sequence, before.started)
				}
				before.sequence, before.started = trial.Sequence, observation.StartedUnixNS
				environments[observation.Environment] = append(environments[observation.Environment], trial.Sequence)
			}
			if trial.Failure != "" {
				verdict.Failed[arm] = append(verdict.Failed[arm], trial.Sequence)
				continue trials
			}
			if !found {
				short("trial %d's serving attempt %s is not in the store", trial.Sequence, id)
				continue trials
			}
			if i > 0 && (protocol.Task != recipe.TaskInference || !observation.SessionReused) || i == 0 && protocol.Task == recipe.TaskInference && observation.SessionReused {
				reject("trial %d's request %d does not belong at this position on the load", trial.Sequence, i+1)
				continue trials
			}
			if differs := controlInputsDiffer(protocol, observation); differs != "" {
				reject("trial %d's attempt %s measured another %s than the protocol froze", trial.Sequence, observation.ID, differs)
				continue trials
			}
			if observation.CodeCommit != commits[arm] {
				reject("trial %d's attempt was made by commit %q, not its %s arm's %.12s", trial.Sequence, observation.CodeCommit, arm, commits[arm])
				continue trials
			}
			if observation.StartedUnixNS < protocol.FrozenUnixNS {
				reject("trial %d's attempt started before its protocol was frozen", trial.Sequence)
				continue trials
			}
			if fallback := controlFallback(observation); fallback != "" {
				reject("trial %d's attempt %s", trial.Sequence, fallback)
				continue trials
			}
			if observation.RealizedResidency != "" {
				residencies[observation.RealizedResidency] = append(residencies[observation.RealizedResidency], trial.Sequence)
			}
			switch observation.Outcome {
			case runrecord.OutcomeFailed:
				verdict.Failed[arm] = append(verdict.Failed[arm], trial.Sequence)
				continue trials
			case runrecord.OutcomeCancelled:
				short("trial %d's attempt was cancelled", trial.Sequence)
				continue trials
			}
			requests = append(requests, observation)
		}
		if start != protocol.Start {
			continue
		}
		if protocol.Start == runrecord.LoadStartResident && trial.Cache.ResidentBytes < trial.Cache.FileBytes &&
			trial.Cache.FileBytes-trial.Cache.ResidentBytes > residentResolution(protocol) {
			verdict.Trials[len(verdict.Trials)-1].Apart = fmt.Sprintf("trial %d began with %d of its inputs' %d bytes resident, not the whole resident start its protocol froze",
				trial.Sequence, trial.Cache.ResidentBytes, trial.Cache.FileBytes)
			continue
		}
		readings, peak, unread := trialReadings(protocol, requests)
		if unread != "" {
			short("trial %d's attempt %s", trial.Sequence, unread)
			continue
		}
		// A trial measured beside other work, every check above read, is kept apart and never compared: its cause stays
		// among the record's shortnesses, and the trial had been compared beside the line that said it was kept apart
		// (SQA-831).
		if len(trial.Competing) > 0 {
			verdict.Trials[len(verdict.Trials)-1].Apart = fmt.Sprintf("trial %d was measured beside %s", trial.Sequence, strings.Join(trial.Competing, ", "))
			continue
		}
		read := controlRead{readings: readings,
			costs: map[runrecord.RestorationCost]float64{runrecord.CostPeakDevice: float64(peak), runrecord.CostPeakHost: float64(trial.PeakHostBytes),
				runrecord.CostProcessor: float64(trial.UserNS + trial.SystemNS)},
		}
		compared[arm] = append(compared[arm], read)
		verdict.Trials[len(verdict.Trials)-1].Compared = true
	}
	if len(residencies) > 1 {
		reject("its attempts realized %d residencies, so some fell back: %v", len(residencies), residencies)
	}
	if len(environments) > 1 {
		reject("its attempts ran in %d environments, so its arms were not measured on one machine and its libraries: %v", len(environments), environments)
	}
	for _, arm := range []runrecord.RestorationArm{runrecord.ArmControl, runrecord.ArmCandidate} {
		if len(compared[arm]) < protocol.Trials {
			short("%d of its %s arm's trials succeeded from a %s start, fewer than the %d it froze", len(compared[arm]), arm, protocol.Start, protocol.Trials)
		}
	}
	return verdict, compared
}

// judge sets each comparison, each cost and the outcome from what each arm's compared trials read. A protected cost is
// held by the rule every allowance of the scorecard is derived by: the candidate's median stands no higher than the
// control's median by more than the control's own trials allow (ReadingAllowance, read in the order they ran), and a
// count of failures no higher than the control's by more than chance (failureNoise). A key whose timing is within its
// margin but whose candidate raised a protected cost displaced the cost: not restored, and no timing regression.
func (verdict *RestorationControlVerdict) judge(protocol runrecord.RestorationProtocol, compared map[runrecord.RestorationArm][]controlRead) {
	of := func(arm runrecord.RestorationArm, read func(controlRead) float64) []float64 {
		values := make([]float64, 0, len(compared[arm]))
		for _, one := range compared[arm] {
			values = append(values, read(one))
		}
		return values
	}
	judged := len(verdict.Rejected) == 0 && len(verdict.Short) == 0
	held := true
	for _, cost := range protocol.Protected {
		judgedCost := ControlCost{Cost: cost}
		if cost == runrecord.CostFailures {
			judgedCost.Control, judgedCost.Candidate = float64(len(verdict.Failed[runrecord.ArmControl])), float64(len(verdict.Failed[runrecord.ArmCandidate]))
			judgedCost.Allowance = failureNoise
			judgedCost.Held = judgedCost.Candidate <= judgedCost.Control+judgedCost.Allowance
		} else if judged {
			read := func(one controlRead) float64 { return one.costs[cost] }
			control := of(runrecord.ArmControl, read)
			judgedCost.Control, judgedCost.Candidate, judgedCost.Allowance = median(slices.Clone(control)), median(of(runrecord.ArmCandidate, read)), ReadingAllowance(control)
			judgedCost.Held = judgedCost.Candidate <= judgedCost.Control+judgedCost.Allowance
		}
		held = held && (judgedCost.Held || !judged && cost != runrecord.CostFailures)
		verdict.Costs = append(verdict.Costs, judgedCost)
	}
	outcome := ControlRestored
	for _, comparison := range protocol.Comparisons {
		judgedComparison := ControlComparison{Key: comparison.Key, Reading: comparison.Reading, Target: comparison.Target, Margin: comparison.Allowance(), Outcome: ControlInconclusive}
		if judged {
			read := func(one controlRead) float64 { return one.readings[comparison.Key] }
			judgedComparison.Control, judgedComparison.Candidate = median(of(runrecord.ArmControl, read)), median(of(runrecord.ArmCandidate, read))
			switch {
			case worse(comparison.Reading.Direction(), judgedComparison.Candidate, judgedComparison.Control, judgedComparison.Margin):
				judgedComparison.Outcome, outcome = ControlRegressed, ControlRegressed
			case !held:
				judgedComparison.Outcome = ControlDisplaced
				if outcome != ControlRegressed {
					outcome = ControlDisplaced
				}
			default:
				judgedComparison.Outcome = ControlRestored
			}
		}
		verdict.Comparisons = append(verdict.Comparisons, judgedComparison)
	}
	switch {
	case len(verdict.Rejected) > 0:
		verdict.Outcome = ControlRejected
	case len(verdict.Short) > 0 && held:
		verdict.Outcome = ControlInconclusive
	case len(verdict.Short) > 0:
		verdict.Outcome = ControlDisplaced
	default:
		verdict.Outcome = outcome
	}
}

// residentResolution is how far short of its inputs' bytes a resident start may count and still be whole: the page-cache
// count resolves a page of each input (processmeasure.PageCacheResident counts whole pages, the last of a file in part),
// so a start no further short than a page of each file is as whole as the count can tell. It is the count's own
// resolution, read from the inputs the protocol froze and the page the system maps, no tolerance chosen.
func residentResolution(protocol runrecord.RestorationProtocol) uint64 {
	return uint64(len(protocol.Inputs)) * uint64(os.Getpagesize())
}

// trialReadings matches each frozen request exactly once on this load.
// Every request contributes to the protected peak, including ones that
// supply no comparison. Missing samples cannot make a cost look smaller.
func trialReadings(protocol runrecord.RestorationProtocol, requests []runrecord.ServingObservation) (map[string]float64, uint64, string) {
	readings := map[string]float64{}
	var peak uint64
	var unread []string
	for i, observation := range requests {
		memory, sampled := devicePeakRead(observation)
		peak = max(peak, memory)
		if !sampled && slices.Contains(protocol.Protected, runrecord.CostPeakDevice) {
			unread = append(unread, "no device peak, its device never sampled")
		}
		for _, comparison := range protocol.Comparisons {
			if comparison.Request == (runrecord.ServingUsage{}) {
				if i != 0 {
					continue
				}
			} else if comparison.Request != observation.Usage {
				continue
			}
			value := AttemptReading(observation, comparison.Reading)
			if value == 0 {
				continue
			}
			if _, seen := readings[comparison.Key]; seen {
				unread = append(unread, "more than one "+string(comparison.Reading))
			}
			readings[comparison.Key] = value
		}
	}
	for _, comparison := range protocol.Comparisons {
		if readings[comparison.Key] == 0 {
			unread = append(unread, "no "+string(comparison.Reading))
		}
	}
	if len(unread) > 0 {
		return nil, 0, "names " + strings.Join(unread, " and ")
	}
	return readings, peak, ""
}

// controlInputsDiffer names what of the cell an attempt measured differs from the protocol's: its model, recipe, task,
// request (a person's size, the preset) or policy; empty where none does.
func controlInputsDiffer(protocol runrecord.RestorationProtocol, observation runrecord.ServingObservation) string {
	var differs []string
	for _, part := range []struct {
		name  string
		equal bool
	}{
		{"model", observation.Model == protocol.Model}, {"recipe", observation.Recipe == protocol.Recipe}, {"task", observation.Task == protocol.Task},
		{"request size", observation.UserSize == protocol.UserSize}, {"preset", observation.Preset == protocol.Preset}, {"policy", observation.Policy == protocol.Policy},
	} {
		if !part.equal {
			differs = append(differs, part.name)
		}
	}
	return strings.Join(differs, ", ")
}

// controlFallback says how an attempt fell back, where it did: a recipe's fallback residency, a preload that failed on
// memory and streamed, or the host reference path, or a record that lost part of what it measured; empty where it did
// not.
func controlFallback(observation runrecord.ServingObservation) string {
	switch {
	case observation.RealizedResidency == recipe.RealizedOOMStreamed || observation.RealizedResidency == recipe.RealizedHostReference:
		return fmt.Sprintf("fell back to the %s residency", observation.RealizedResidency)
	case len(observation.Lost) > 0:
		return "lost part of its record: " + strings.Join(observation.Lost, "; ")
	}
	return ""
}

// ControlReading identifies a restoration's exact scorecard measure on one historical attempt.
func (restoration Restoration) ControlReading(observation runrecord.ServingObservation) runrecord.RestorationReading {
	if observation.FamilyRequest != nil {
		return ""
	}
	source := restoration.Sources[0]
	switch {
	case restoration.Column == metric.Load:
		return runrecord.ReadingLoad
	case restoration.Column == metric.FirstOutput && source.TimesItsLoad:
		return runrecord.ReadingWholeOutput
	case observation.Task != recipe.TaskInference || observation.UserSize || source.ByHand || source.cell.excludesFillingExperts:
		return ""
	}
	length, long := longPrompt(observation.Task, observation.Usage.InputTokens-min(observation.Usage.InputTokens, observation.Usage.CachedTokens))
	var reading runrecord.RestorationReading
	switch {
	case !observation.SessionReused && !long && restoration.Column == metric.PeakMemory && restoration.Measure == "peak device memory":
		reading = runrecord.ReadingRequestPeak
	case observation.SessionReused && !long && restoration.Column == metric.Throughput && restoration.Measure == warmRateMetric:
		reading = runrecord.ReadingWarmRate
	case observation.SessionReused && length > 0 && restoration.Column == metric.PeakMemory && restoration.Measure == lengthPeakMetric(length):
		reading = runrecord.ReadingPromptPeak
	case observation.SessionReused && length > 0 && restoration.Column == metric.FirstOutput && restoration.Measure == lengthFirstMetric(length):
		reading = runrecord.ReadingPromptPrefill
	}
	if reading.Unit() != source.Unit || source.cell.Direction != "" && source.cell.Direction != reading.Direction() {
		return ""
	}
	return reading
}

// AttemptReading reads one request in the scorecard's units. A missing
// sample, an unknown measurement or a request of another kind gives no value.
func AttemptReading(observation runrecord.ServingObservation, reading runrecord.RestorationReading) float64 {
	if observation.FamilyRequest != nil {
		return 0
	}
	switch reading {
	case runrecord.ReadingWholeOutput:
		return milliseconds(observation.MeasuredNS)
	case runrecord.ReadingLoad:
		for _, phase := range observation.Phases {
			if phase.Phase == runrecord.PhaseLoad {
				return milliseconds(phase.DurationNS)
			}
		}
	case runrecord.ReadingWarmRate:
		if observation.SessionReused {
			return warmRate(observation)
		}
	case runrecord.ReadingPromptPrefill:
		if observation.SessionReused {
			return milliseconds(promptPrefill(observation))
		}
	case runrecord.ReadingRequestPeak, runrecord.ReadingPromptPeak:
		if observation.SessionReused == (reading == runrecord.ReadingPromptPeak) {
			return float64(observedPeak(observation))
		}
	}
	return 0
}

// SetAsideControls sets aside every serving attempt a restoration control's trials handed off, failed or not, as
// SetAsideCaptured does a covered run's: the control ran beside the run that measured it, which dropped its files,
// under a protocol of its own, so no reading, failure or attempt count of a live scorecard's cell is its.
func SetAsideControls(ctx context.Context, store *overgodb.Store, protocol artifact.ID, attempts []artifact.ID) (int, error) {
	return setAsideAttempts(ctx, store, attempts, []string{"a matched restoration control under protocol " + protocol.String()}, true)
}
