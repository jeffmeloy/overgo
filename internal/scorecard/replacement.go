package scorecard

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// causeUnrecordedStart is the cause a restoration is open for when the reading that set its target timed its load from
// a start its attempts did not record (History.Restored): its history cannot verify it, and such a restoration may
// be judged against an approved matched control instead (DecideReplacement).
const causeUnrecordedStart = "a target from an unrecorded load start"

// causeEnvironmentGone is the cause a restoration is open for when its cell differs from the reading that set its target
// in the serving environment, and in nothing else but a load start that reading did not record: after a change of driver
// or library no reading here can be judged against it, so an approved matched control, both of whose arms run in the
// environment there is now, may stand in, as may a value the owner accepted for that environment (DecideReplacement).
const causeEnvironmentGone = "a target from another environment alone"

// Unverifiable says the history cannot verify the restoration: it is open only because the reading that set its target
// timed its load from a start its attempts did not record, or was read in an environment the cell was not, independent
// of any control.
func (restoration Restoration) Unverifiable() bool {
	return restoration.Cause == causeUnrecordedStart || restoration.Cause == causeEnvironmentGone
}

// OpenByValue says the history finds the restoration not back at its target by its cell's value alone, under the
// conditions that set the target: the one cause an accepted value may hold (DecideReplacement).
func (restoration Restoration) OpenByValue() bool {
	return restoration.Cause == string(regressed)
}

// NeedsControl says the history lacks a load start or an exact comparison was requested for a filed load whose
// value alone missed its target. Unknown conditions, unbound targets and unrelated decisions grant no substitution.
func (restoration Restoration) NeedsControl(approvals []Replacement) bool {
	if restoration.Unverifiable() {
		return true
	}
	if !restoration.OpenByValue() || restoration.Column != metric.Load || restoration.Target.Record == "" ||
		len(restoration.Sources) != 1 || restoration.Sources[0].Start != runrecord.LoadStartDropped {
		return false
	}
	accepted, _ := acceptanceOf(approvals, restoration)
	return accepted == nil && slices.ContainsFunc(approvals, func(approval Replacement) bool {
		return approval.Key == restoration.Key && approval.Pin == restoration.Target && !approval.Accepts() && approval.answered()
	})
}

// Replacement is an approved replacement of one restoration key's pin, as the plan keeps it (plan.Replacement): the
// key, the pin it replaces and the frozen protocol of its matched control, or, naming no control, the value the owner
// accepts in its place (Accepts); why; the decision that approved it, and when the trunk began to hold the
// approval as it holds it now: a reapproval after the trunk dropped it starts a new interval. Landing is the landing
// that recorded the owner's answer, where its reader found it (decided.AnsweringLanding).
type Replacement struct {
	Key, Reason, Decision string
	Pin                   Target
	Control               artifact.ID
	Approved              time.Time
	Landing               string
	// Environment is the serving environment whose readings an accepted value holds for: none named is the one its
	// target was read under (acceptanceOf).
	Environment artifact.ID
}

// Accepts says the replacement names no matched control: its pin is the value the owner accepts in the key's target's
// place, its reason the attribution of the change.
func (replacement Replacement) Accepts() bool {
	return replacement.Control == artifact.ID{}
}

// answered says the trunk holds the owner's answer to the replacement: a decision named it and the trunk has held the
// approval since some time. A replacement a decision still asks for (plan.Decision.Replaces) names none, and approves
// nothing.
func (replacement Replacement) answered() bool {
	return replacement.Decision != "" && !replacement.Approved.IsZero()
}

// within says value stands within the replacement's accepted pin in direction: the same, or better.
func (replacement Replacement) within(direction runrecord.Direction, value float64) bool {
	return !worse(direction, value, replacement.Pin.Value, 0)
}

// ReplacementOutcome is what a restoration key's matched control says beside its history (DecideReplacement).
type ReplacementOutcome string

const (
	// ReplacementHeld is a key its history holds back at its target: no replacement is asked for.
	ReplacementHeld ReplacementOutcome = "held by its history"
	// ReplacementBarred is a key outside the scope of any applicable control.
	ReplacementBarred ReplacementOutcome = "judged by its history"
	// ReplacementBlocked is a key whose control cannot be had, for a recorded reason: accounted for, never restored.
	ReplacementBlocked ReplacementOutcome = "blocked"
	// ReplacementOmitted is a key with no frozen control and no recorded reason why.
	ReplacementOmitted ReplacementOutcome = "omitted"
	// ReplacementUnmeasured is a key whose frozen control has no record standing for the code judged.
	ReplacementUnmeasured ReplacementOutcome = "unmeasured"
	// ReplacementInconclusive is a key whose standing record is short of its protocol or rejected.
	ReplacementInconclusive ReplacementOutcome = "inconclusive"
	// ReplacementUnapproved is a key measured against a control no decision approves for its pin.
	ReplacementUnapproved ReplacementOutcome = "unapproved"
	// ReplacementLate is a key whose approval the trunk first held after its candidate began to be measured.
	ReplacementLate ReplacementOutcome = "approved late"
	// ReplacementRegressed is a key whose approved control shows its candidate slower than the margin allows: a loss.
	ReplacementRegressed ReplacementOutcome = "regressed"
	// ReplacementDisplaced is a key whose approved control shows its timing back while the candidate raised a protected
	// cost beyond what the control's own trials allow: not restored.
	ReplacementDisplaced ReplacementOutcome = "cost displaced"
	// ReplacementRestored is a key whose approved control, approved before its candidate was measured, shows it back.
	ReplacementRestored ReplacementOutcome = "restored"
	// ReplacementAccepted is a key its history finds not back at its target, whose cell stands within the value an
	// answered decision accepted in the target's place.
	ReplacementAccepted ReplacementOutcome = "accepted"
	// ReplacementPastAccepted is a key whose cell has moved past the value an answered decision accepted: a loss.
	ReplacementPastAccepted ReplacementOutcome = "past its accepted value"
)

// Accounted says the outcome accounts for its key in a restoration control check: held by its history, restored by an
// approved control, held within an accepted value, or blocked for a recorded reason. Every other outcome fails the
// check. Accounting grants nothing: only a held, restored or accepted key is restored (Restores).
func (outcome ReplacementOutcome) Accounted() bool {
	return outcome.Restores() || outcome == ReplacementBlocked
}

// Restores says the outcome holds its key back at its target: by its history, by an approved matched control, or
// within the value an answered decision accepted in its place.
func (outcome ReplacementOutcome) Restores() bool {
	return outcome == ReplacementHeld || outcome == ReplacementRestored || outcome == ReplacementAccepted
}

// ControlRecords is what the store holds of a key's matched control for the code judged: the protocol frozen for it,
// none where none is; the record that stands for the code judged and when the first candidate trial of any record that
// stands started, none where none stands; why the records that stand disagree, where they do; and every other record's
// verdict with why it does not stand.
type ControlRecords struct {
	Protocol         *runrecord.RestorationProtocol
	Standing         *RestorationControlVerdict
	CandidateStarted time.Time
	Conflict         string
	Others           []string
	// Stale says why the protocol frozen for the key is no control of it any more, none where it is: it builds another
	// commit than the one whose attempt set the target.
	Stale string
}

// ReplacedRestoration is a restoration target as its history says it (Restoration, which nothing here changes) and as
// its matched control says it beside that history: the outcome and why, the protocol and record it read, and the
// approval it was judged under, none where none applies.
type ReplacedRestoration struct {
	Restoration
	Outcome  ReplacementOutcome
	Why      string
	Records  ControlRecords
	Approval *Replacement
}

// DecideReplacement says what a restoration target's matched control, or an accepted value, says beside its history. A
// target its history holds stays held. One its history finds not back at its target by its value alone is accepted
// where an answered decision accepted a value in the target's place (Replacement.Accepts) and its cell stands within
// that value in its direction, and past its accepted value where it has moved beyond it; the history still says it is
// not back (Restorations). A filed load open by value can instead use
// its exact approved comparison from the same dropped start and with the original margin. Other than those loads,
// unrecorded starts and environments that alone are gone (causeEnvironmentGone), where a value accepted for the cell's
// own environment holds too and one accepted for another says nothing, the history alone judges the target. A target needing a control, and no
// protocol is frozen for, is blocked where blocker records why its control cannot be had and omitted where nothing
// does; one a protocol is frozen for is judged by its evidence, whatever a blocker says, and unmeasured where that
// protocol is stale (ControlRecords.Stale); unmeasured where no record of its protocol stands for the code judged;
// inconclusive where records that stand disagree (ControlRecords.Conflict), none overruling another, or the record that
// stands is short or rejected (ControlOutcome.Complete); unapproved where no decision approves replacing
// exactly its pin, the target value and filing the plan holds, with exactly the protocol the record measured; approved
// late where the trunk first held the approval no earlier than its candidate's first trial began; regressed where the
// approved control shows a loss; its cost displaced where it shows the timing back and a protected cost raised; and
// restored only where it shows neither.
func DecideReplacement(restoration Restoration, blocker string, records ControlRecords, approvals []Replacement) ReplacedRestoration {
	decided := ReplacedRestoration{Restoration: restoration, Records: records}
	say := func(outcome ReplacementOutcome, format string, args ...any) ReplacedRestoration {
		decided.Outcome, decided.Why = outcome, fmt.Sprintf(format, args...)
		return decided
	}
	accepted, elsewhere := acceptanceOf(approvals, restoration)
	switch {
	case restoration.Open == "":
		return say(ReplacementHeld, "its history holds its cell back at its target %v", restoration.Target)
	case (restoration.OpenByValue() || restoration.Cause == causeEnvironmentGone) && accepted != nil:
		decided.Approval = accepted
		if !accepted.within(restoration.direction, restoration.value) {
			return say(ReplacementPastAccepted, "its cell reads %.9g, past the value %v %s accepted", restoration.value, accepted.Pin, accepted.Decision)
		}
		return say(ReplacementAccepted, "accepted by %s at %s: %s", accepted.Decision, cmp.Or(accepted.Landing, "the trunk's plan of "+accepted.Approved.UTC().Format(time.RFC3339)),
			accepted.Reason)
	case !restoration.NeedsControl(approvals):
		return say(ReplacementBarred, "its history judges it, and a replacement rewrites no history: %s", restoration.Open)
	case restoration.OpenByValue() && records.Protocol == nil:
		return say(ReplacementUnmeasured, "no frozen comparison stands for the filed load")
	case records.Protocol == nil && blocker != "":
		return say(ReplacementBlocked, "%s%s", blocker, elsewhere)
	case records.Protocol == nil:
		return say(ReplacementOmitted, "no matched control is frozen for it and nothing records why%s", elsewhere)
	case records.Stale != "":
		return say(ReplacementUnmeasured, "%s", records.Stale)
	case records.Standing == nil:
		return say(ReplacementUnmeasured, "no record of its frozen protocol %s stands for the code judged%s", records.Protocol.ID, others(records.Others))
	case records.Conflict != "":
		return say(ReplacementInconclusive, "%s", records.Conflict)
	case !records.Standing.Outcome.Complete():
		return say(ReplacementInconclusive, "its record %s is %s: %s", records.Standing.Record, records.Standing.Outcome,
			strings.Join(append(append([]string{}, records.Standing.Rejected...), records.Standing.Short...), "; "))
	}
	approval, named := ApprovalOf(approvals, restoration.Key, restoration.Target, records.Protocol.ID)
	decided.Approval = approval
	switch {
	case decided.Approval == nil:
		return say(ReplacementUnapproved, "no decision approves replacing its pin %v with its control %s, the protocol its record %s measured%s",
			restoration.Target, records.Protocol.ID, records.Standing.Record, others(named))
	case !decided.Approval.Precedes(records.CandidateStarted):
		return say(ReplacementLate, "the trunk first held %s's approval at %s, not before its candidate's first trial began at %s", decided.Approval.Decision,
			decided.Approval.Approved.UTC().Format(time.RFC3339), records.CandidateStarted.UTC().Format(time.RFC3339))
	}
	verdict := records.Standing
	switch verdict.Outcome {
	case ControlRegressed:
		return say(ReplacementRegressed, "its approved control %s shows a loss: %s", records.Protocol.ID, comparisonsSaid(*verdict))
	case ControlDisplaced:
		return say(ReplacementDisplaced, "its approved control %s shows its timing back at the cost of another: %s", records.Protocol.ID, comparisonsSaid(*verdict))
	}
	return say(ReplacementRestored, "its approved control %s (%s) shows it back: %s", records.Protocol.ID, decided.Approval.Decision, comparisonsSaid(*verdict))
}

// ApprovalOf is the approval, of approvals, of replacing exactly key's pin, the target value and filing the plan holds,
// with exactly control, the full identity of a frozen protocol; none where none is. named says each other approval of
// key, which approves nothing here: of another pin, or another control. A launch, a plan and a judgment of a matched
// control all ask it, so none admits what another refuses.
func ApprovalOf(approvals []Replacement, key string, pin Target, control artifact.ID) (approval *Replacement, named []string) {
	for _, held := range approvals {
		if held.Key != key {
			continue
		}
		if held.Accepts() {
			named = append(named, fmt.Sprintf("%s accepts the value %v, which no control stands for", held.Decision, held.Pin))
			continue
		}
		if held.Pin != pin || held.Control != control {
			named = append(named, fmt.Sprintf("%s approves the pin %v with control %s", held.Decision, held.Pin, held.Control))
			continue
		}
		approval = &held
	}
	return approval, named
}

// acceptanceOf is the answered acceptance, of approvals, of a value in the restoration's target's place
// (Replacement.Accepts) for the environment its cell was read in, that environment named in it, none where none is: a
// replacement no decision has answered (Replacement.answered) accepts nothing, and a value accepted for the readings of
// one driver and library holds none of another's, which elsewhere says. An acceptance that names no environment was
// given for the one its target was read under.
func acceptanceOf(approvals []Replacement, restoration Restoration) (accepted *Replacement, elsewhere string) {
	var set artifact.ID
	if len(restoration.Sources) == 1 {
		set = restoration.Sources[0].cell.Environment
	}
	for _, held := range approvals {
		if held.Key != restoration.Key || !held.Accepts() || !held.answered() {
			continue
		}
		if held.Environment == (artifact.ID{}) {
			held.Environment = set
		}
		if held.Environment == restoration.environment {
			return &held, ""
		}
		elsewhere = fmt.Sprintf("; the value %v %s accepted is for readings under environment %s, and the owner accepts one for another by name", held.Pin, held.Decision, held.Environment)
	}
	return nil, elsewhere
}

// Precedes says the trunk held the approval, in the interval it has held it since, before started: a candidate first
// measured from started on is judged under it, and one measured earlier was measured before anyone approved its control.
func (replacement Replacement) Precedes(started time.Time) bool {
	return replacement.Approved.Before(started)
}

// others says, after a reason, the records or approvals that did not count, none where there are none.
func others(said []string) string {
	if len(said) == 0 {
		return ""
	}
	return "; not counted: " + strings.Join(said, "; ")
}

// comparisonsSaid says a verdict's comparisons and costs in a line.
func comparisonsSaid(verdict RestorationControlVerdict) string {
	var said []string
	for _, comparison := range verdict.Comparisons {
		said = append(said, fmt.Sprintf("%s %s control %.6g ms, candidate %.6g ms, margin %g ms: %s", comparison.Key, comparison.Reading, comparison.Control,
			comparison.Candidate, comparison.Margin, comparison.Outcome))
	}
	for _, cost := range verdict.Costs {
		if !cost.Held {
			said = append(said, fmt.Sprintf("%s rose from %.6g to %.6g, past the %.6g the control's trials allow", cost.Cost, cost.Control, cost.Candidate, cost.Allowance))
		}
	}
	return strings.Join(said, "; ")
}

// WithReplacements is the history with what each key's matched control, or accepted value, says beside it
// (DecideReplacement): a campaign's close and a decline's -gap read a key it restores by an approved control as
// restored, a cell an accepted value names that stands within it as accepted against every reference that finds it not
// back, and every other key as its history says it. What the history itself says of each target (Restorations) does
// not change.
func (history History) WithReplacements(replaced []ReplacedRestoration) History {
	history.replaced, history.accepted = map[string]ReplacementOutcome{}, map[string]Replacement{}
	for _, one := range replaced {
		history.replaced[one.Key] = one.Outcome
		if one.Approval != nil && one.Approval.Accepts() {
			history.accepted[one.Key] = *one.Approval
		}
	}
	return history
}

// unreplaced are findings without those the history's replacements hold (holds).
func (history History) unreplaced(findings []CampaignFinding) []CampaignFinding {
	return slices.DeleteFunc(findings, history.holds)
}

// holds says the history's replacements hold a finding: a decline, against a restoration target or a reference, of a
// cell whose key an answered decision accepted a value for, in the environment it was accepted for, while the cell, the
// one the finding judged, stands within that value; and a restoration target an approved matched control restores (ReplacementRestored). A key its history
// held (ReplacementHeld) holds no finding: a finding is of rows that history did not read, and a key another record
// held, read regressed or lost now, had read closed (SQA-854).
func (history History) holds(finding CampaignFinding) bool {
	keys := finding.keys
	if finding.Against == againstRestoration {
		keys = []string{finding.Key}
	}
	for _, key := range keys {
		if accepted, accepts := history.accepted[key]; accepts {
			return (finding.Verdict == regressed || finding.Cause == causeEnvironmentGone) && finding.environment == accepted.Environment && accepted.within(finding.direction, finding.value)
		}
	}
	return finding.Against == againstRestoration && history.replaced[finding.Key] == ReplacementRestored
}
