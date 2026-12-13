package scorecard

import (
	"fmt"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
)

// causeUnrecordedStart is the cause a restoration is open for when the reading that set its target timed its load from
// a start its attempts did not record (History.Restored): its history cannot verify it, and only such a restoration may
// be judged against an approved matched control instead (DecideReplacement).
const causeUnrecordedStart = "a target from an unrecorded load start"

// Unverifiable says the history cannot verify the restoration: it is open only because the reading that set its target
// timed its load from a start its attempts did not record, the one cause an approved matched control may stand in for.
func (restoration Restoration) Unverifiable() bool {
	return restoration.Cause == causeUnrecordedStart
}

// Replacement is an approved replacement of one restoration key's pin by its matched control, as the plan keeps it
// (plan.Replacement): the key, the pin it replaces, the frozen protocol of the control, why, the owner's decision that
// approved it, and when the trunk began to hold the approval as it holds it now: a reapproval after the trunk dropped it
// starts a new interval.
type Replacement struct {
	Key, Reason, Decision string
	Pin                   Target
	Control               artifact.ID
	Approved              time.Time
}

// ReplacementOutcome is what a restoration key's matched control says beside its history (DecideReplacement).
type ReplacementOutcome string

const (
	// ReplacementHeld is a key its history holds back at its target: no replacement is asked for.
	ReplacementHeld ReplacementOutcome = "held by its history"
	// ReplacementBarred is a key its history judges, open for a cause other than an unrecorded start: a replacement
	// cannot rewrite what the history can verify.
	ReplacementBarred ReplacementOutcome = "judged by its history"
	// ReplacementBlocked is a key whose control cannot be had, for a recorded reason: accounted for, never restored.
	ReplacementBlocked ReplacementOutcome = "blocked"
	// ReplacementOmitted is a key with no frozen control and no recorded reason why.
	ReplacementOmitted ReplacementOutcome = "omitted"
	// ReplacementUnmeasured is a key whose frozen control has no record standing for the code judged.
	ReplacementUnmeasured ReplacementOutcome = "unmeasured"
	// ReplacementInconclusive is a key whose standing record is short of its protocol or rejected.
	ReplacementInconclusive ReplacementOutcome = "inconclusive"
	// ReplacementUnapproved is a key measured against a control no owner's decision approves for its pin.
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
)

// Accounted says the outcome accounts for its key in a restoration control check: held by its history, restored by an
// approved control, or blocked for a recorded reason. Every other outcome fails the check. Accounting grants nothing:
// only a held or restored key is restored (Restores).
func (outcome ReplacementOutcome) Accounted() bool {
	return outcome == ReplacementHeld || outcome == ReplacementRestored || outcome == ReplacementBlocked
}

// Restores says the outcome holds its key back at its target: by its history, or by an approved matched control.
func (outcome ReplacementOutcome) Restores() bool {
	return outcome == ReplacementHeld || outcome == ReplacementRestored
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

// DecideReplacement says what a restoration target's matched control says beside its history. A target its history
// holds stays held, and one its history judges open for any cause but an unrecorded start stays judged by its history:
// replacement evidence verifies no history and rewrites none. A target its history cannot verify, and no protocol is
// frozen for, is blocked where blocker records why its control cannot be had and omitted where nothing does; one a
// protocol is frozen for is judged by its evidence, whatever a blocker says, and unmeasured where that protocol is stale
// (ControlRecords.Stale);
// unmeasured where no record of its protocol stands for the code judged; inconclusive where records that stand disagree
// (ControlRecords.Conflict), none overruling another, or the record that stands is short or rejected
// (ControlOutcome.Complete); unapproved where no owner's decision approves replacing exactly its pin, the target value and
// filing the plan holds, with exactly the protocol the record measured; approved late where the trunk first held the
// approval no earlier than its candidate's first trial began; regressed where the approved control shows a loss; its cost
// displaced where it shows the timing back and a protected cost raised; and restored only where it shows neither.
func DecideReplacement(restoration Restoration, blocker string, records ControlRecords, approvals []Replacement) ReplacedRestoration {
	decided := ReplacedRestoration{Restoration: restoration, Records: records}
	say := func(outcome ReplacementOutcome, format string, args ...any) ReplacedRestoration {
		decided.Outcome, decided.Why = outcome, fmt.Sprintf(format, args...)
		return decided
	}
	switch {
	case restoration.Open == "":
		return say(ReplacementHeld, "its history holds its cell back at its target %v", restoration.Target)
	case !restoration.Unverifiable():
		return say(ReplacementBarred, "its history judges it, and a replacement rewrites no history: %s", restoration.Open)
	case records.Protocol == nil && blocker != "":
		return say(ReplacementBlocked, "%s", blocker)
	case records.Protocol == nil:
		return say(ReplacementOmitted, "no matched control is frozen for it and nothing records why")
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
		return say(ReplacementUnapproved, "no owner's scope-change decision approves replacing its pin %v with its control %s, the protocol its record %s measured%s",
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
		if held.Pin != pin || held.Control != control {
			named = append(named, fmt.Sprintf("%s approves the pin %v with control %s", held.Decision, held.Pin, held.Control))
			continue
		}
		approval = &held
	}
	return approval, named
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

// WithReplacements is the history with what each key's matched control says beside it (DecideReplacement): a campaign's
// close and a decline's -gap read a key it restores by an approved control as restored, and every other key as its
// history says it. What the history itself says of each target (Restorations) does not change.
func (history History) WithReplacements(replaced []ReplacedRestoration) History {
	history.replaced = map[string]ReplacementOutcome{}
	for _, one := range replaced {
		history.replaced[one.Key] = one.Outcome
	}
	return history
}

// unreplaced are findings without those of keys an approved matched control restores (WithReplacements).
func (history History) unreplaced(findings []CampaignFinding) []CampaignFinding {
	var kept []CampaignFinding
	for _, finding := range findings {
		if finding.Against != againstRestoration || !history.replaced[finding.Key].Restores() {
			kept = append(kept, finding)
		}
	}
	return kept
}
