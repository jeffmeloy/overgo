package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/decided"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
)

// substitutionDecision is the plan's decision -substitution-allowance answers: while the plan holds it open, a key whose
// margin is a substitution's and that no protocol is frozen for is blocked for that recorded reason.
const substitutionDecision = "substitution-allowance"

// acceptedWorkflows checks only the workflow levels held in the committed
// campaign. A parity gap without one still needs a local external reference.
// The closing publication checks them all, even after their steps land.
func acceptedWorkflows(ctx context.Context, root string, history scorecard.History, current scorecard.Record, key string, output io.Writer) ([]scorecard.Answer, error) {
	live, err := plan.Load(filepath.Join(root, plan.Path))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	trunk := landing.TrunkBranch(ctx, root)
	standing, err := plan.Standing(ctx, root, trunk)
	if err != nil {
		return nil, err
	}
	live = standing.Apply(live)
	data, err := gitauthority.Query(ctx, root, "show", trunk+":"+plan.Path)
	if err != nil {
		return nil, err
	}
	committed, err := plan.Parse(data)
	if err != nil {
		return nil, err
	}
	committed = standing.Apply(committed)
	var answers []scorecard.Answer
	for _, p := range committed.Replacements {
		if !p.Accepts() || !scorecard.WorkflowKey(p.Key) || key != "" && p.Key != key {
			continue
		}
		scope, err := committed.Closing()
		if err != nil {
			return nil, err
		}
		through, _ := history.Through(scope.Name)
		baseline, exists := through.Newest()
		if !exists || baseline.Commit != scope.Commit || baseline.Digest != scope.Digest ||
			live.ClosingBaseline == nil || *live.ClosingBaseline != scope || !slices.Contains(live.Replacements, p) {
			return nil, fmt.Errorf("%s needs its committed acceptance and baseline %s", p.Key, scope.Name)
		}
		answer, err := current.AcceptedWorkflow(baseline, p.Key, p.Environment, p.Pin)
		if err != nil {
			return nil, err
		}
		answers = append(answers, answer)
		fmt.Fprintf(output, "%s %s: %g %s, accepted level %g %s (delta %+.6g). External parity is separate.\n",
			p.Key, answer.Row.Name, answer.Cell.Value, answer.Cell.Unit, p.Pin, answer.Cell.Unit, answer.Cell.Value-p.Pin)
	}
	return answers, nil
}

// approvalsOf are the replacements the checkout's plan at root approves (plan.Plan.Replacements) that the trunk holds
// now, each with when the trunk began to hold it as it does: the time of the first commit of the trunk's first-parent
// history since pinned from which every commit after it that wrote the plan held the same approval. The trunk is the
// repository's trunk branch (landing.TrunkBranch), whichever branch the checkout is on. An approval no commit holds, the
// checkout's alone, one only a branch off the trunk holds, and one the trunk's plan held and then dropped approve
// nothing; one the trunk dropped and holds again is approved from when it was given again, and one whose control names
// no artifact is refused. An accepted value, which names no control (plan.Replacement.Accepts), carries the landing on
// the trunk that recorded the recorded answer to its decision (decided.AnsweringLanding): filed in one landing and
// answered in a later one; one the trunk holds that no landing answered is refused, the plan claiming what its history
// does not hold. The plan at root is returned beside them. A checkout that holds no pinned revision has no
// history since it, and approves nothing. A plan whose replacements are not each one key's, with a finite pin and a
// reason (plan.ValidateReplacements), is refused: a blanket answer approves nothing. A launch, a plan and a judgment of a
// matched control all read approvals here, and match them by scorecard.ApprovalOf. A checkout with no plan approves
// nothing.
func approvalsOf(ctx context.Context, root, pinned string) ([]scorecard.Replacement, plan.Plan, error) {
	document, err := plan.Load(filepath.Join(root, plan.Path))
	if errors.Is(err, fs.ErrNotExist) {
		// A checkout that holds no plan holds no approval: its keys are judged by their history alone.
		return nil, plan.Plan{}, nil
	}
	if err == nil {
		standing, readErr := plan.Standing(ctx, root, landing.TrunkBranch(ctx, root))
		if readErr != nil {
			return nil, document, readErr
		}
		document = standing.Apply(document)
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
	trunk := "HEAD"
	if branch := landing.TrunkBranch(ctx, root); branch != trunk {
		trunk = "refs/heads/" + branch
	}
	revisions, err := gitauthority.Query(ctx, root, "log", "--first-parent", "--reverse", "--format=%H %ct %(trailers:key="+plan.VerificationTrailer+",valueonly,separator=%x2c)", pinned+".."+trunk, "--", plan.Path)
	if err != nil {
		return nil, document, err
	}
	// since holds each approval the trunk's plan holds as of the revision read, from when it has held it unbroken.
	var archive plan.Verification
	since := map[plan.Replacement]time.Time{}
	for line := range strings.Lines(string(revisions)) {
		revision, seconds, _ := strings.Cut(strings.TrimSpace(line), " ")
		seconds, record, _ := strings.Cut(seconds, " ")
		if record != "" {
			archive, err = plan.ReadVerification(ctx, root, record)
			if err != nil {
				return nil, document, err
			}
		}
		at, err := strconv.ParseInt(seconds, 10, 64)
		if err != nil {
			return nil, document, fmt.Errorf("the plan's history names %q: %w", line, err)
		}
		data, err := gitauthority.Query(ctx, root, "show", revision+":"+plan.Path)
		if err != nil {
			return nil, document, err
		}
		var held plan.Verification
		if err := json.Unmarshal(data, &held); err != nil {
			return nil, document, fmt.Errorf("%s:%s: %w", revision, plan.Path, err)
		}
		kept := map[plan.Replacement]time.Time{}
		for _, replacement := range archive.Apply(plan.Plan{ClosingBaseline: held.ClosingBaseline, Replacements: held.Replacements}).Replacements {
			kept[replacement] = cmp.Or(since[replacement], time.Unix(at, 0))
		}
		since = kept
	}
	var approvals []scorecard.Replacement
	for _, replacement := range document.Replacements {
		approved, landed := since[replacement]
		if !landed || scorecard.WorkflowKey(replacement.Key) {
			continue
		}
		pin, err := scorecard.ParseTarget(replacement.Pin, replacement.Filing)
		if err != nil {
			return nil, document, fmt.Errorf("the approval of %s by %s: %w", replacement.Key, replacement.Decision, err)
		}
		approval := scorecard.Replacement{Key: replacement.Key, Reason: replacement.Reason, Decision: replacement.Decision, Pin: pin, Approved: approved}
		if replacement.Accepts() {
			// The trunk holds an acceptance from the landing that recorded its answer: one no landing answered was never
			// asked, and the plan claims what its history does not hold.
			if approval.Landing, _, _, err = decided.AnsweringLanding(ctx, root, replacement.Decision); err != nil {
				return nil, document, fmt.Errorf("the acceptance of %s by %s: %w", replacement.Key, replacement.Decision, err)
			}
			if replacement.Environment != "" {
				if approval.Environment, err = artifact.ParseID(replacement.Environment); err != nil {
					return nil, document, fmt.Errorf("the acceptance of %s by %s names environment %q: %w", replacement.Key, replacement.Decision, replacement.Environment, err)
				}
			}
			approvals = append(approvals, approval)
			continue
		}
		if approval.Control, err = artifact.ParseID(replacement.Control); err != nil {
			return nil, document, fmt.Errorf("the approval of %s by %s names control %q: %w", replacement.Key, replacement.Decision, replacement.Control, err)
		}
		approvals = append(approvals, approval)
	}
	return approvals, document, nil
}

// controlRefusal says why protocol may not run, against any candidate, at now: each key it decides needs an approval the
// trunk holds of replacing exactly its pin, as the plan has held it since pinned (targets), with exactly the protocol's
// identity, given before now (scorecard.ApprovalOf, scorecard.Replacement.Precedes). A key with none is named with the
// approvals of it that do not count, and a protocol any key of which has none runs for none of them: its trials would
// measure every key it decides, and a key measured before its approval is judged approved late for good. Empty where
// every key has one.
func controlRefusal(protocol runrecord.RestorationProtocol, targets map[string]scorecard.Target, approvals []scorecard.Replacement, now time.Time) string {
	var refused []string
	for _, comparison := range protocol.Comparisons {
		target, filed := targets[comparison.Key]
		approval, named := scorecard.ApprovalOf(approvals, comparison.Key, target, protocol.ID)
		switch {
		case !filed:
			refused = append(refused, fmt.Sprintf("%s: the plan holds no target for it", comparison.Key))
		case approval == nil:
			why := fmt.Sprintf("%s: no decision on the trunk approves replacing its pin %v with %s", comparison.Key, target, protocol.ID)
			if len(named) != 0 {
				why += " (" + strings.Join(named, "; ") + ")"
			}
			refused = append(refused, why)
		case !approval.Precedes(now):
			refused = append(refused, fmt.Sprintf("%s: the trunk holds %s's approval only from %s", comparison.Key, approval.Decision, approval.Approved.UTC().Format(time.RFC3339)))
		}
	}
	return strings.Join(refused, "; ")
}

// controlAdmission is controlRefusal at now for the checkout at root, its approvals read since pinned (approvalsOf) and
// its keys' pins as the plan holds them since pinned (restorationTargets), each read once. A plan whose pins cannot be
// read admits nothing: the error says why.
func controlAdmission(ctx context.Context, root, pinned string) (func(runrecord.RestorationProtocol) string, error) {
	approvals, _, err := approvalsOf(ctx, root, pinned)
	if err != nil {
		return nil, err
	}
	targets, err := restorationTargets(ctx, root, pinned)
	if err != nil {
		return nil, fmt.Errorf("no pin the plan holds since %s can be read: %w", pinned, err)
	}
	now := time.Now()
	return func(protocol runrecord.RestorationProtocol) string {
		return controlRefusal(protocol, targets, approvals, now)
	}, nil
}

// replacedRestorations is what each restoration target of targets says beside its history, as -check-restoration-controls,
// a decline's -gap, a campaign's close and its replay all read it (scorecard.DecideReplacement): the history's own
// verdict, untouched; a recorded blocker where the key's control cannot be had (controlDrafts' reason, or a substitution's
// margin while the plan holds substitutionDecision open); the records of the protocol frozen for the key in store, the
// one that stands for the commit judged (recordStands) and the others; and the approvals the plan at root keeps since
// pinned (approvalsOf), a matched control's or an accepted value's. Approvals are read wherever the history holds some
// target open. Only keys needing a control read its records, including when a gap asks about just one filed load.
func replacedRestorations(ctx context.Context, root string, store artifact.Reader, history scorecard.History, targets map[string]scorecard.Target,
	judged, pinned string) ([]scorecard.ReplacedRestoration, error) {
	restorations, err := history.Restorations(targets)
	decideAlone := func(approvals []scorecard.Replacement) []scorecard.ReplacedRestoration {
		replaced := make([]scorecard.ReplacedRestoration, len(restorations))
		for index, restoration := range restorations {
			replaced[index] = scorecard.DecideReplacement(restoration, "", scorecard.ControlRecords{}, approvals)
		}
		return replaced
	}
	if err != nil || !slices.ContainsFunc(restorations, func(restoration scorecard.Restoration) bool { return restoration.Open != "" }) {
		return decideAlone(nil), err
	}
	approvals, document, err := approvalsOf(ctx, root, pinned)
	if err != nil {
		return nil, err
	}
	needsControl := func(restoration scorecard.Restoration) bool { return restoration.NeedsControl(approvals) }
	if !slices.ContainsFunc(restorations, needsControl) {
		return decideAlone(approvals), nil
	}
	drafts, blockers, err := controlDrafts(ctx, store, restorations, "")
	if err != nil {
		return nil, err
	}
	awaiting := slices.ContainsFunc(document.Decisions, func(decision plan.Decision) bool { return decision.ID == substitutionDecision && decision.Answer == "" })
	for _, draft := range drafts {
		for _, key := range draft.awaiting {
			if awaiting {
				blockers[key] = "its margin is a substitution's, which requires the lead to resolve decision " + substitutionDecision
			}
		}
	}
	code := sync.OnceValues(func() (*codeReach, error) { return newCodeReach(ctx, root) })
	machine := sync.OnceValues(controlMachine)
	replaced := make([]scorecard.ReplacedRestoration, 0, len(restorations))
	controls := map[string]*controlDraft{}
	for _, draft := range drafts {
		for _, key := range draft.keys() {
			controls[key] = &draft
		}
	}
	for _, restoration := range restorations {
		if !needsControl(restoration) {
			replaced = append(replaced, scorecard.DecideReplacement(restoration, "", scorecard.ControlRecords{}, approvals))
			continue
		}
		records, err := controlRecords(ctx, store, code, restoration.Key, judged)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", restoration.Key, err)
		}
		draft := controls[restoration.Key]
		switch protocol := records.Protocol; {
		case protocol == nil:
		case draft == nil:
			records.Stale = fmt.Sprintf("its frozen protocol %s builds %.12s, and no one commit's attempt set its target now: %s", records.Protocol.ID, records.Protocol.Control,
				cmp.Or(blockers[restoration.Key], "no draft names one"))
		case protocol.Control != draft.control:
			records.Stale = fmt.Sprintf("its frozen protocol %s builds %.12s, not %.12s, whose attempt set its target: freeze it again", protocol.ID,
				protocol.Control, draft.control)
		case draft.task == recipe.TaskInference && !draft.matchesRequest(*protocol, restoration.Key):
			records.Stale = fmt.Sprintf("protocol %s differs from the filed request, metric, inputs or allowance", protocol.ID)
		case restoration.OpenByValue() && (protocol.Start != restoration.Sources[0].Start || len(protocol.Comparisons) != 1 ||
			!slices.Contains(draft.comparisons, protocol.Comparisons[0]) || protocol.Comparisons[0].Key != restoration.Key ||
			protocol.Model != draft.model || protocol.Recipe != draft.recipe || protocol.Task != draft.task ||
			protocol.Preset != draft.preset || protocol.Policy != draft.policy || protocol.UserSize != draft.userSize):
			records.Stale = fmt.Sprintf("protocol %s differs from the filed load, its start or its allowance", protocol.ID)
		}
		// A new calibration moves its own alias alone. The older comparison
		// can still have a passing record but no longer decides this key.
		if records.Protocol != nil && records.Stale == "" {
			calibration, found, err := runrecord.RestorationCalibrationOf(ctx, store, restoration.Key)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", restoration.Key, err)
			}
			if found {
				why, err := calibrationSuperseded(ctx, root, machine, calibration, draft.control)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", restoration.Key, err)
				}
				if calibrationDecides(&calibration, *records.Protocol, true, why) {
					records.Stale = fmt.Sprintf("comparison %s no longer stands under calibration %s: %s", records.Protocol.ID,
						calibration.ID, cmp.Or(why, "the calibration was frozen after the comparison"))
				}
			}
		}
		replaced = append(replaced, scorecard.DecideReplacement(restoration, blockers[restoration.Key], records, approvals))
	}
	return replaced, nil
}

// matchesRequest checks the exact term for this key. A shared protocol
// may also carry the other readings of the same inference load.
func (draft controlDraft) matchesRequest(protocol runrecord.RestorationProtocol, key string) bool {
	return protocol.Model == draft.model && protocol.Recipe == draft.recipe && protocol.Task == draft.task &&
		protocol.Preset == draft.preset && protocol.Policy == draft.policy && protocol.UserSize == draft.userSize &&
		protocol.Start == runrecord.LoadStartDropped &&
		slices.ContainsFunc(protocol.Comparisons, func(c runrecord.RestorationComparison) bool {
			return c.Key == key && slices.Contains(draft.comparisons, c)
		})
}

// controlRecords is what store holds of key's matched control for the commit judged (scorecard.ControlRecords): the
// protocol frozen for it and, of its records, those that stand for judged (standingRecords): the first of them decides,
// with when the first candidate trial of any of them began, and where they disagree the conflict says so; every other
// record is said with why it does not count.
func controlRecords(ctx context.Context, store artifact.Reader, code func() (*codeReach, error), key, judged string) (scorecard.ControlRecords, error) {
	var records scorecard.ControlRecords
	protocol, found, err := runrecord.RestorationProtocolOf(ctx, store, key)
	if err != nil || !found {
		return records, err
	}
	records.Protocol = &protocol
	standing, others, err := standingRecords(ctx, store, code, protocol, judged)
	if err != nil || len(standing) == 0 {
		records.Others = recordsSaid(others)
		return records, err
	}
	records.Standing, records.CandidateStarted, records.Conflict = &standing[0].verdict, standing[0].started, standingConflict(standing)
	for _, beside := range standing[1:] {
		records.Others = append(records.Others, fmt.Sprintf("record %s, %s, stands beside %s", beside.verdict.Record, beside.verdict.Outcome, standing[0].verdict.Record))
	}
	records.Others = append(records.Others, recordsSaid(others)...)
	return records, nil
}

// judgedRecord is one record of a protocol as standingRecords reads it: its verdict (scorecard.JudgeRestorationControl),
// when its first candidate trial began, and why it does not stand, empty where it does.
type judgedRecord struct {
	verdict scorecard.RestorationControlVerdict
	started time.Time
	why     string
}

// standingRecords judges every record store holds of protocol and parts them by the one rule a plan, a run, a decline's
// -gap, -check-restoration-controls and a certification all read (restoration-evidence/admission). A record stands for
// the commit judged where it is evidence of the protocol, judged anything but rejected, measured a trial, is not short
// only by the work measured beside it (contendedOnly), and where recordStands says it measured the code judged runs. A
// record the work beside it alone kept short says nothing of the code; it stays among the rest, saying so, and stands
// for no commit: the series at 44b9ab95e published Nemotron's and Wan's controls short only by a session's compile
// beside their trials, and they refused every run after them (SQA-831). Those that stand are judged together, none overruling another
// (standingConflict), the one whose candidate began first leading, then by identity; the rest keep why they do not
// stand. The order the store lists them in changes nothing. A run starts only where none stands (runControls): a new
// run needs a recorded change, an input or the machine its trials found changed, a protocol frozen anew, or a change
// that moves the code it builds.
func standingRecords(ctx context.Context, store artifact.Reader, code func() (*codeReach, error), protocol runrecord.RestorationProtocol,
	judged string) (standing, others []judgedRecord, err error) {
	published, err := runrecord.RestorationRecordsOf(ctx, store, protocol.ID)
	if err != nil {
		return nil, nil, err
	}
	// A store by itself can describe history. A checkout can reuse it
	// only on the machine on which the two arms were compared.
	var elsewhere bool
	if code != nil {
		here, err := controlMachine()
		if err != nil {
			return nil, nil, err
		}
		elsewhere = protocol.Machine != here
	}
	for _, record := range published {
		attempts, err := trialAttempts(ctx, store, record)
		if err != nil {
			return nil, nil, err
		}
		one := judgedRecord{verdict: scorecard.JudgeRestorationControl(protocol, record, attempts)}
		for _, trial := range record.Trials {
			observation, found := attempts[trial.Attempt]
			if at := time.Unix(0, observation.StartedUnixNS); found && trial.Arm == runrecord.ArmCandidate && (one.started.IsZero() || at.Before(one.started)) {
				one.started = at
			}
		}
		switch {
		case elsewhere:
			one.why = "the protocol was frozen on another machine"
		case one.verdict.Outcome == scorecard.ControlRejected:
			one.why = "no evidence of its protocol: " + strings.Join(one.verdict.Rejected, "; ")
		case contendedOnly(protocol, record, one.verdict, one.verdict.Outcome == scorecard.ControlInconclusive) != "":
			one.why = contendedOnly(protocol, record, one.verdict, one.verdict.Outcome == scorecard.ControlInconclusive)
		case len(attempts) == 0:
			one.why = "it measured no trial"
		default:
			if one.why, err = recordStands(code, protocol, record.Candidate, judged); err != nil {
				return nil, nil, err
			}
		}
		if one.why == "" {
			standing = append(standing, one)
		} else {
			others = append(others, one)
		}
	}
	first := func(a, b judgedRecord) int {
		return cmp.Or(a.started.Compare(b.started), strings.Compare(a.verdict.Record.String(), b.verdict.Record.String()))
	}
	slices.SortFunc(standing, first)
	slices.SortFunc(others, first)
	return standing, others, nil
}

// contendedOnly says why record, judged verdict under protocol, is short only by the work measured beside its trials,
// and so stands for no commit; empty for any other record. short is whether its judge found it short of a verdict: a
// matched control judged inconclusive, a calibration whose trials are short (calibrationStanding), whose trials' verdict
// carries no outcome of its own. It says so only where every guard holds, so no loss, displaced cost, failure or other
// shortness is ever set aside with it (SQA-831): the record is short and nothing of it rejected, no trial of either arm
// failed, both arms built, every trial the protocol froze ran, at least one ran beside other work, and every trial that
// ran beside none was compared and recorded its process's wall, processor time and peak memory, the one shortness the
// judge reads of a trial it still compares.
func contendedOnly(protocol runrecord.RestorationProtocol, record runrecord.RestorationRecord, verdict scorecard.RestorationControlVerdict, short bool) string {
	built := func(arm runrecord.RestorationArm) bool {
		return slices.ContainsFunc(record.Builds, func(build runrecord.RestorationBuild) bool { return build.Arm == arm && build.Failure == "" })
	}
	if !short || len(verdict.Rejected) != 0 ||
		len(verdict.Failed[runrecord.ArmControl])+len(verdict.Failed[runrecord.ArmCandidate]) != 0 || !built(runrecord.ArmControl) || !built(runrecord.ArmCandidate) ||
		len(record.Trials) != 2*protocol.Trials {
		return ""
	}
	compared := map[int]bool{}
	for _, trial := range verdict.Trials {
		compared[trial.Sequence] = trial.Compared
	}
	var beside []string
	for _, trial := range record.Trials {
		switch {
		case len(trial.Competing) > 0:
			beside = append(beside, fmt.Sprintf("trial %d beside %s", trial.Sequence, strings.Join(trial.Competing, ", ")))
		case !compared[trial.Sequence], trial.WallNS == 0 || trial.UserNS+trial.SystemNS == 0 || trial.PeakHostBytes == 0:
			return ""
		}
	}
	if len(beside) == 0 {
		return ""
	}
	return "short only by the work measured beside it, which says nothing of its code, so it stands for no commit and the control may run again: " +
		strings.Join(beside, "; ")
}

// standingConflict says why records that stand together disagree, empty where each reads what the first does, its
// outcome and every comparison's (verdictSaid): none overrules another, so a loss or an inconclusive record beside a
// restored one keeps its keys inconclusive, whichever was measured last.
func standingConflict(standing []judgedRecord) string {
	if !slices.ContainsFunc(standing, func(one judgedRecord) bool { return verdictSaid(one.verdict) != verdictSaid(standing[0].verdict) }) {
		return ""
	}
	said := make([]string, len(standing))
	for index, one := range standing {
		said[index] = fmt.Sprintf("%s (%s)", one.verdict.Record, verdictSaid(one.verdict))
	}
	return "the records that stand for the code judged disagree, and none overrules another: " + strings.Join(said, ", ")
}

// verdictSaid is a verdict's outcome and each comparison's, the terms two records agree or disagree in.
func verdictSaid(verdict scorecard.RestorationControlVerdict) string {
	said := []string{string(verdict.Outcome)}
	for _, comparison := range verdict.Comparisons {
		said = append(said, comparison.Key+" "+string(comparison.Outcome))
	}
	return strings.Join(said, ", ")
}

// recordsSaid says each record that does not stand, with its verdict and why.
func recordsSaid(others []judgedRecord) []string {
	said := make([]string, len(others))
	for index, one := range others {
		said[index] = fmt.Sprintf("record %s, %s: %s", one.verdict.Record, one.verdict.Outcome, one.why)
	}
	return said
}

// recordStands says why a record whose candidate built commit candidate does not stand for the commit judged, empty
// where it does: it is judged's own, or no change between the two moves the code the protocol's command builds, by the
// rule a cell's choice and credit read (codeReach.moved), so a landing that moves nothing the candidate ran leaves its
// control standing. A change that cannot be read moves it, and so does any where no checkout is read (code is nil).
func recordStands(code func() (*codeReach, error), protocol runrecord.RestorationProtocol, candidate, judged string) (string, error) {
	if candidate == judged {
		return "", nil
	}
	if judged == "" {
		return "no commit is judged", nil
	}
	if code == nil {
		return fmt.Sprintf("it measured %.12s, and no checkout is read to say whether a change since moves the code it builds", candidate), nil
	}
	reach, err := code()
	if err != nil {
		return fmt.Sprintf("the changes from its candidate %.12s to %.12s cannot be read: %v", candidate, judged, err), nil
	}
	build := commandBuild(append([]string{"run", protocol.Package}, protocol.Arguments...))
	changed, err := reach.changedTo(candidate, judged)
	if err != nil {
		return fmt.Sprintf("the changes from its candidate %.12s to %.12s cannot be read: %v", candidate, judged, err), nil
	}
	moved, err := reach.moved(build, judged, candidate, changed, nil)
	if err != nil {
		return fmt.Sprintf("whether a change from its candidate %.12s to %.12s moves the code %s builds cannot be told: %v", candidate, judged, strings.Join(build, " "), err), nil
	}
	if moved {
		return fmt.Sprintf("a change from its candidate %.12s to %.12s moves the code %s builds", candidate, judged, strings.Join(build, " ")), nil
	}
	return "", nil
}

// claimLines says each restoration trial's claim open in store (runrecord.OpenRestorationClaims): the trial, the cell it
// holds at its commit, whose attempts there read as set aside while it is open, and the run that clears it, resuming the
// run that left it at that run's candidate and closing it at any other (clearOrphanedClaims), so a claim a run left open
// never holds a cell silently. -check-restoration-controls, a decline's -gap and a plan of
// controls each say them.
func claimLines(ctx context.Context, output io.Writer, store *overgodb.Store) error {
	claims, err := runrecord.OpenRestorationClaims(ctx, store)
	if err != nil {
		return err
	}
	for _, claim := range claims {
		keys, err := claimedKeys(ctx, store, claim)
		if err != nil {
			return err
		}
		fmt.Fprintf(output, "open restoration claim %s: trial %d (%s arm) of %s holds the cell of model %s, recipe %s at %.12s, its attempts there set aside "+
			"until the next run of its keys clears it: go run ./cmd/validate -restoration-controls run -keys %s; at the candidate whose run left it, that run "+
			"resumes, and at any other commit the run closes it, its attempts kept aside, once no other run of the protocol is running\n", claim.ID, claim.Sequence,
			claim.Arm, claim.Protocol, claim.Model, claim.Recipe, claim.Commit, strings.Join(keys, ","))
	}
	return nil
}

// claimedKeys are the keys whose run claimed claim's trial: its protocol's, or, where the claim is a calibration's
// trial, the one key the calibration's terms decide (runrecord.RestorationCalibration, whose identity its trials' claims
// name). A claim an interrupted calibration left had failed every claim's line with its document's media type, and the
// gap check, -check-restoration-controls and a plan with it (SQA-833).
func claimedKeys(ctx context.Context, store artifact.Reader, claim runrecord.RestorationClaim) ([]string, error) {
	terms, err := runrecord.RequireRestorationProtocol(ctx, store, claim.Protocol)
	if err != nil {
		content, found, readErr := artifact.ReadContent(ctx, store, claim.Protocol)
		if readErr != nil || !found || content.Descriptor.MediaType != runrecord.RestorationCalibrationMediaType {
			return nil, errors.Join(readErr, err)
		}
		var calibration runrecord.RestorationCalibration
		if decodeErr := json.Unmarshal(content.Data, &calibration); decodeErr != nil {
			return nil, fmt.Errorf("restoration claim %s: its calibration %s: %w", claim.ID, claim.Protocol, decodeErr)
		}
		terms = calibration.Terms
	}
	keys := make([]string, len(terms.Comparisons))
	for index, comparison := range terms.Comparisons {
		keys[index] = comparison.Key
	}
	return keys, nil
}

// checkRestorationControls runs -check-restoration-controls column: for every restoration target the plan has held
// since pinned (restorationTargets) whose cell's column is column, and every one no published record names a cell of,
// whose column is unknown, it says what the history says (Restoration.Open, kept visible whatever else holds) and what
// its matched control says beside it for the checkout's commit (replacedRestorations), and fails unless each is accounted
// for: held by its history, restored by a control approved before its candidate was measured, or blocked for a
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
	if err := claimLines(ctx, output, store); err != nil {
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

// replacementLines says, for each key an approved matched control restores or an answered acceptance holds, that it
// does, by whose decision, and what its history still says, as a campaign's close and a decline's -gap print it beside
// their verdict.
func replacementLines(output io.Writer, replaced []scorecard.ReplacedRestoration) {
	for _, one := range replaced {
		switch one.Outcome {
		case scorecard.ReplacementRestored:
			fmt.Fprintf(output, "%s is restored by its approved replacement: %s; its history still says: %s\n", one.Key, one.Why, one.Open)
		case scorecard.ReplacementAccepted:
			fmt.Fprintf(output, "%s is held within its accepted value, %s; its history still says: %s\n", one.Key, one.Why, one.Open)
		}
	}
}
