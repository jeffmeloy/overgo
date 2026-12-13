package main

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
)

// substitutionDecision is the plan's decision -substitution-allowance answers: while the plan holds it open, a key whose
// margin is a substitution's and that no protocol is frozen for is blocked for that recorded reason.
const substitutionDecision = "substitution-allowance"

// approvalsOf are the replacements the checkout's plan at root approves (plan.Plan.Replacements), each with when the
// trunk first held it: the time of the first commit since pinned, of the plan's first-parent history, whose plan holds
// the same approval. An approval no commit holds, the checkout's alone, is not on the trunk and approves nothing yet;
// one whose control names no artifact is refused. The plan at root is returned beside them. A checkout that holds no
// pinned revision has no history since it, and approves nothing. A plan whose replacements are not each one key's, with
// a pin, a control and a reason (plan.ValidateReplacements), is refused: a blanket answer approves nothing.
func approvalsOf(ctx context.Context, root, pinned string) ([]scorecard.Replacement, plan.Plan, error) {
	document, err := plan.Load(filepath.Join(root, plan.Path))
	if err == nil {
		err = plan.ValidateReplacements(document)
	}
	if err != nil || len(document.Replacements) == 0 {
		return nil, document, err
	}
	// rev-parse --verify --quiet says a revision the checkout does not hold by exiting 1 and saying nothing.
	held, err := gitauthority.Matches(ctx, root, "rev-parse", "--verify", "--quiet", pinned+"^{commit}")
	if err != nil || len(held) == 0 {
		return nil, document, err
	}
	revisions, err := gitauthority.Query(ctx, root, "log", "--first-parent", "--reverse", "--format=%H %ct", pinned+"..HEAD", "--", plan.Path)
	if err != nil {
		return nil, document, err
	}
	first := map[plan.Replacement]time.Time{}
	for line := range strings.Lines(string(revisions)) {
		revision, seconds, _ := strings.Cut(strings.TrimSpace(line), " ")
		at, err := strconv.ParseInt(seconds, 10, 64)
		if err != nil {
			return nil, document, fmt.Errorf("the plan's history names %q: %w", line, err)
		}
		data, err := gitauthority.Query(ctx, root, "show", revision+":"+plan.Path)
		if err != nil {
			return nil, document, err
		}
		var held struct {
			Replacements []plan.Replacement `json:"replacements"`
		}
		if err := json.Unmarshal(data, &held); err != nil {
			return nil, document, fmt.Errorf("%s:%s: %w", revision, plan.Path, err)
		}
		for _, replacement := range held.Replacements {
			if _, kept := first[replacement]; !kept {
				first[replacement] = time.Unix(at, 0)
			}
		}
	}
	var approvals []scorecard.Replacement
	for _, replacement := range document.Replacements {
		approved, landed := first[replacement]
		if !landed {
			continue
		}
		pin, err := scorecard.ParseTarget(replacement.Pin, replacement.Filing)
		if err != nil {
			return nil, document, fmt.Errorf("the approval of %s by %s: %w", replacement.Key, replacement.Decision, err)
		}
		control, err := artifact.ParseID(replacement.Control)
		if err != nil {
			return nil, document, fmt.Errorf("the approval of %s by %s names control %q: %w", replacement.Key, replacement.Decision, replacement.Control, err)
		}
		approvals = append(approvals, scorecard.Replacement{Key: replacement.Key, Reason: replacement.Reason, Decision: replacement.Decision, Pin: pin, Control: control, Approved: approved})
	}
	return approvals, document, nil
}

// replacedRestorations is what each restoration target of targets says beside its history, as -check-restoration-controls,
// a decline's -gap, a campaign's close and its replay all read it (scorecard.DecideReplacement): the history's own
// verdict, untouched; a recorded blocker where the key's control cannot be had (controlDrafts' reason, or a substitution's
// margin while the plan holds substitutionDecision open); the records of the protocol frozen for the key in store, the
// one that stands for the commit judged (recordStands) and the others; and the approvals the plan at root keeps since
// pinned (approvalsOf). Approvals are read only where the history cannot verify some target.
func replacedRestorations(ctx context.Context, root string, store artifact.Reader, history scorecard.History, targets map[string]scorecard.Target,
	judged, pinned string) ([]scorecard.ReplacedRestoration, error) {
	restorations, err := history.Restorations(targets)
	if err != nil || !slices.ContainsFunc(restorations, scorecard.Restoration.Unverifiable) {
		replaced := make([]scorecard.ReplacedRestoration, len(restorations))
		for index, restoration := range restorations {
			replaced[index] = scorecard.DecideReplacement(restoration, "", scorecard.ControlRecords{}, nil)
		}
		return replaced, err
	}
	approvals, document, err := approvalsOf(ctx, root, pinned)
	if err != nil {
		return nil, err
	}
	drafts, blockers, err := controlDrafts(ctx, store, restorations, "")
	if err != nil {
		return nil, err
	}
	awaiting := slices.ContainsFunc(document.Decisions, func(decision plan.Decision) bool { return decision.ID == substitutionDecision && decision.Answer == "" })
	for _, draft := range drafts {
		for _, key := range draft.awaiting {
			if awaiting {
				blockers[key] = "its margin is a substitution's, which awaits the owner's decision " + substitutionDecision
			}
		}
	}
	code := sync.OnceValues(func() (*codeReach, error) { return newCodeReach(ctx, root) })
	replaced := make([]scorecard.ReplacedRestoration, 0, len(restorations))
	controls := map[string]string{}
	for _, draft := range drafts {
		for _, key := range draft.keys() {
			controls[key] = draft.control
		}
	}
	for _, restoration := range restorations {
		records, err := controlRecords(ctx, store, code, restoration.Key, judged)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", restoration.Key, err)
		}
		switch control := controls[restoration.Key]; {
		case records.Protocol == nil || records.Protocol.Control == control:
		case control == "":
			records.Stale = fmt.Sprintf("its frozen protocol %s builds %.12s, and no one commit's attempt set its target now: %s", records.Protocol.ID, records.Protocol.Control,
				cmp.Or(blockers[restoration.Key], "no draft names one"))
		default:
			records.Stale = fmt.Sprintf("its frozen protocol %s builds %.12s, not %.12s, whose attempt set its target: freeze it again", records.Protocol.ID,
				records.Protocol.Control, control)
		}
		replaced = append(replaced, scorecard.DecideReplacement(restoration, blockers[restoration.Key], records, approvals))
	}
	return replaced, nil
}

// controlRecords is what store holds of key's matched control for the commit judged (scorecard.ControlRecords): the
// protocol frozen for it, and of its records, judged by scorecard.JudgeRestorationControl, the newest-measured that stands
// for judged (recordStands), with when its candidate's first trial began, the others said with why they do not count.
func controlRecords(ctx context.Context, store artifact.Reader, code func() (*codeReach, error), key, judged string) (scorecard.ControlRecords, error) {
	var records scorecard.ControlRecords
	protocol, found, err := runrecord.RestorationProtocolOf(ctx, store, key)
	if err != nil || !found {
		return records, err
	}
	records.Protocol = &protocol
	published, err := runrecord.RestorationRecordsOf(ctx, store, protocol.ID)
	if err != nil {
		return records, err
	}
	for _, record := range published {
		attempts := map[artifact.ID]runrecord.ServingObservation{}
		var started time.Time
		for _, trial := range record.Trials {
			observation, found, err := runrecord.ReadServingObservation(ctx, store, trial.Attempt)
			if err != nil {
				return records, err
			}
			if !found {
				continue
			}
			attempts[trial.Attempt] = observation
			if at := time.Unix(0, observation.StartedUnixNS); trial.Arm == runrecord.ArmCandidate && (started.IsZero() || at.Before(started)) {
				started = at
			}
		}
		verdict := scorecard.JudgeRestorationControl(protocol, record, attempts)
		why, err := recordStands(code, protocol, record.Candidate, judged)
		switch {
		case err != nil:
			return records, err
		case why == "" && (records.Standing == nil || started.After(records.CandidateStarted)):
			if records.Standing != nil {
				records.Others = append(records.Others, fmt.Sprintf("record %s, %s, measured before %s", records.Standing.Record, records.Standing.Outcome, record.ID))
			}
			records.Standing, records.CandidateStarted = &verdict, started
		case why == "":
			records.Others = append(records.Others, fmt.Sprintf("record %s, %s, measured before %s", record.ID, verdict.Outcome, records.Standing.Record))
		default:
			records.Others = append(records.Others, fmt.Sprintf("record %s, %s: %s", record.ID, verdict.Outcome, why))
		}
	}
	return records, nil
}

// recordStands says why a record whose candidate built commit candidate does not stand for the commit judged, empty
// where it does: it is judged's own, or no change between the two moves the code the protocol's command builds, by the
// rule a cell's choice and credit read (codeReach.moved), so a landing that moves nothing the candidate ran leaves its
// control standing. A change that cannot be read moves it.
func recordStands(code func() (*codeReach, error), protocol runrecord.RestorationProtocol, candidate, judged string) (string, error) {
	if candidate == judged {
		return "", nil
	}
	if judged == "" {
		return "no commit is judged", nil
	}
	reach, err := code()
	if err != nil {
		return "", err
	}
	build := commandBuild(append([]string{"run", protocol.Package}, protocol.Arguments...))
	changed, err := reach.changedTo(candidate, judged)
	if err != nil {
		return fmt.Sprintf("the changes from its candidate %.12s to %.12s cannot be read: %v", candidate, judged, err), nil
	}
	moved, err := reach.moved(build, judged, candidate, changed, nil)
	if err != nil || moved {
		return fmt.Sprintf("a change from its candidate %.12s to %.12s moves the code %s builds", candidate, judged, strings.Join(build, " ")), nil
	}
	return "", nil
}

// checkRestorationControls runs -check-restoration-controls column: for every restoration target the plan has held
// since pinned (restorationTargets) whose cell's column is column, and every one no published record names a cell of,
// whose column is unknown, it says what the history says (Restoration.Open, kept visible whatever else holds) and what
// its matched control says beside it for the checkout's commit (replacedRestorations), and fails unless each is accounted
// for: held by its history, restored by a control the owner approved before its candidate was measured, or blocked for a
// recorded reason (scorecard.ReplacementOutcome.Accounted). It opens the store read-only and writes nothing; the
// accounting grants no restoration and no cycle credit.
func checkRestorationControls(ctx context.Context, output io.Writer, root, storeRoot, column string, args []string) error {
	if !slices.Contains(metric.Columns, metric.Name(column)) {
		return fmt.Errorf("-check-restoration-controls takes a scorecard column (%v), not %q", metric.Columns, column)
	}
	if len(args) > 1 {
		return fmt.Errorf("-check-restoration-controls takes at most a pinned plan revision after the column, not %q", args)
	}
	pinned := restorationPlan
	if len(args) == 1 {
		pinned = args[0]
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return err
	}
	defer store.Close()
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
	if err != nil {
		return err
	}
	targets, err := restorationTargets(ctx, root, pinned)
	if err != nil {
		return err
	}
	replaced, err := replacedRestorations(ctx, root, store, history, targets, strings.TrimSpace(string(head)), pinned)
	if err != nil {
		return err
	}
	replaced = slices.DeleteFunc(replaced, func(one scorecard.ReplacedRestoration) bool {
		return one.Column != metric.Name(column) && one.Column != ""
	})
	counts := map[scorecard.ReplacementOutcome]int{}
	var failing []string
	for index := range replaced {
		one := &replaced[index]
		if one.Column == "" {
			one.Outcome, one.Why = scorecard.ReplacementOmitted, "no published record names its cell, so no control says of it what "+column+" holds"
		}
		counts[one.Outcome]++
		if !one.Outcome.Accounted() {
			failing = append(failing, fmt.Sprintf("%s: %s: %s", one.Key, one.Outcome, one.Why))
		}
	}
	said := make([]string, 0, len(counts))
	for _, outcome := range slices.Sorted(maps.Keys(counts)) {
		said = append(said, fmt.Sprintf("%d %s", counts[outcome], outcome))
	}
	fmt.Fprintf(output, "restoration controls of %s for %.12s: %d keys (%s); the accounting grants no restoration and no cycle credit\n", column, head, len(replaced),
		cmp.Or(strings.Join(said, ", "), "none"))
	for _, one := range replaced {
		history := cmp.Or(one.Open, "it holds its cell back at its target")
		fmt.Fprintf(output, "- %s %s %s %s %q: target %v\n  history: %s\n  control: %s: %s\n", one.Key, one.Row, one.Task, one.Column, one.Measure, one.Target, history, one.Outcome, one.Why)
	}
	if len(failing) > 0 {
		return fmt.Errorf("-check-restoration-controls %s: %d of %d keys are not accounted for:\n  %s", column, len(failing), len(replaced), strings.Join(failing, "\n  "))
	}
	return nil
}

// replacementLines says, for each key an approved matched control restores, that it does and what its history still
// says, as a campaign's close and a decline's -gap print it beside their verdict.
func replacementLines(output io.Writer, replaced []scorecard.ReplacedRestoration) {
	for _, one := range replaced {
		if one.Outcome == scorecard.ReplacementRestored {
			fmt.Fprintf(output, "%s is restored by its approved replacement: %s; its history still says: %s\n", one.Key, one.Why, one.Open)
		}
	}
}
