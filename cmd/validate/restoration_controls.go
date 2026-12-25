package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/decided"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/hfconvert"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/servingattempt"
	"overgo/internal/tensorstats"
	"overgo/internal/trainingworkflow"
)

// The verbs of -restoration-controls.
const (
	// restorationPlanVerb prints, for each restoration target, the control a plan reuses or the commands that measure
	// it, smallest first; it reads and writes nothing else.
	restorationPlanVerb = "plan"
	// restorationFreezeVerb freezes and publishes the protocol of each named key's control.
	restorationFreezeVerb = "freeze"
	// restorationRunVerb runs each named key's frozen protocol once and publishes what it measured.
	restorationRunVerb = "run"
)

// substitutionMode refuses a substitution allowance a freeze or plan cannot take: the three-attempt allowance the
// owner rejected and any mode no answer named.
func substitutionMode(mode string) error {
	switch mode {
	case "", substitutionBare, substitutionCalibrated:
		return nil
	case substitutionRejected:
		return fmt.Errorf("-substitution-allowance %s: the owner's decision substitution-allowance rejected the allowance three attempts measure (86be5a6fb); give %s or %s",
			mode, substitutionBare, substitutionCalibrated)
	}
	return fmt.Errorf("-substitution-allowance takes %s or %s, not %q", substitutionBare, substitutionCalibrated, mode)
}

// The owner's decisions a calibration is frozen and judged by: one practical cap for each substitution that needs
// calibrating, one confidence and power for every paired judge, and the trials an arm every calibration runs.
const (
	// capDecisionPrefix opens the decision that answers a substitution key's practical cap (capDecision).
	capDecisionPrefix = "practical-cap-"
	// levelsDecision answers the one-sided confidence and the power every paired judge reads.
	levelsDecision = "paired-judge-levels"
	// roundsDecision answers how many trials an arm a calibration runs.
	roundsDecision = "paired-calibration-rounds"
)

// capDecision is the decision that answers key's practical cap: practical-cap- and the first twelve of the digits
// after the key's last hyphen, as the decisions were filed (d370b75f5).
func capDecision(key string) string {
	digits := key[strings.LastIndex(key, "-")+1:]
	return capDecisionPrefix + digits[:min(len(digits), 12)]
}

// ownerAnswer is the owner's answer to decision id as the trunk recorded it, and the landing that recorded it
// (decided.AnsweringLanding): an error, which says why, where no landing on the checkout's first-parent history
// answered it, so a key that needs it stops.
func ownerAnswer(ctx context.Context, root, id string) (commit, answer string, err error) {
	commit, _, answer, err = decided.AnsweringLanding(ctx, root, id)
	return commit, answer, err
}

// answeredRounds is the trials an arm an answer to roundsDecision states first ("16 trials an arm: ..."), no fewer
// than the floor of independent readings a calibration takes (scorecard.RestorationTrials).
func answeredRounds(answer string) (int, error) {
	var rounds int
	if _, err := fmt.Sscanf(answer, "%d", &rounds); err != nil || rounds < scorecard.RestorationTrials {
		return 0, errors.Join(err, fmt.Errorf("the answer %q states no trials an arm of %d or more, the floor a calibration takes", answer, scorecard.RestorationTrials))
	}
	return rounds, nil
}

// answeredCap is the practical cap, in milliseconds, an answer to a cap decision states first ("4.255 ms: ...").
func answeredCap(answer string) (float64, error) {
	var cap float64
	if _, err := fmt.Sscanf(answer, "%g ms", &cap); err != nil || !(cap > 0) || math.IsInf(cap, 0) {
		return 0, errors.Join(err, fmt.Errorf("the answer %q states no practical cap in milliseconds above none", answer))
	}
	return cap, nil
}

// answeredLevels are the one-sided confidence and the power an answer to levelsDecision states ("one-sided
// confidence 0.95 and power 0.80: ...").
func answeredLevels(answer string) (confidence, power float64, err error) {
	read := func(name string) (float64, error) {
		_, after, found := strings.Cut(answer, name+" ")
		var level float64
		if _, err := fmt.Sscanf(after, "%g", &level); !found || err != nil || !tensorstats.ValidLevel(level) {
			return 0, errors.Join(err, fmt.Errorf("the answer %q states no %s that decides something", answer, name))
		}
		return level, nil
	}
	if confidence, err = read("confidence"); err == nil {
		power, err = read("power")
	}
	return confidence, power, err
}

// calibrationStanding is the calibration frozen for key and the record that stands of it: of its records judged
// (scorecard.JudgeRestorationCalibration) that stand, the earliest whose first trial began first, ties broken by
// identity, never the order the store lists them in; nil where none is frozen or none stands. A record stands as a
// matched control's does (standingRecords): nothing of it rejected, a trial measured, and not short only by the work
// measured beside its trials (contendedOnly), which says nothing of its code, so its calibration runs again. Every
// record had stood, the earliest deciding, so a first calibration a compile beside its trials kept short, or one no
// evidence of its terms, refused every clean run after it (SQA-833).
func calibrationStanding(ctx context.Context, store artifact.Reader, key string) (*runrecord.RestorationCalibration, *scorecard.CalibrationVerdict, error) {
	calibration, found, err := runrecord.RestorationCalibrationOf(ctx, store, key)
	if err != nil || !found {
		return nil, nil, err
	}
	records, err := runrecord.RestorationRecordsOf(ctx, store, calibration.ID)
	if err != nil {
		return &calibration, nil, err
	}
	var standing *scorecard.CalibrationVerdict
	var began int64
	for _, record := range records {
		attempts, err := trialAttempts(ctx, store, record)
		if err != nil {
			return &calibration, nil, err
		}
		first := int64(math.MaxInt64)
		for _, observation := range attempts {
			first = min(first, observation.StartedUnixNS)
		}
		verdict := scorecard.JudgeRestorationCalibration(calibration, record, attempts)
		if len(verdict.Trials.Rejected) > 0 || len(attempts) == 0 || contendedOnly(calibration.Protocol(), record, verdict.Trials, len(verdict.Trials.Short) > 0) != "" {
			continue
		}
		if standing == nil || first < began || first == began && artifact.CompareID(record.ID, standing.Record) < 0 {
			standing, began = &verdict, first
		}
	}
	return &calibration, standing, nil
}

// restorationOptions are what -restoration-controls is asked: its verb, the keys it acts on (every target's where
// none), the allowance a substitution carries, for a plan the commit judged (the checkout's where none), and the plan
// revision the targets are held since (restorationPlan where none).
type restorationOptions struct {
	verb, substitution, candidate, pinned string
	keys                                  []string
}

// controlDraft is a control a restoration target asks for, before it is frozen: the comparisons of the keys it decides,
// the cell the attempts that set their targets measured, the commit those attempts ran, the keys whose margin awaits the
// substitution allowance, where each field came from, and the median wall of those attempts, the longest of its keys'.
type controlDraft struct {
	comparisons           []runrecord.RestorationComparison
	model, recipe, policy artifact.ID
	task                  recipe.Task
	userSize              bool
	preset                media.Preset
	control               string
	awaiting              []string
	sources               map[string]string
	wall                  time.Duration
	// substitution marks a key whose target was set to a reading by hand; calibration is the calibration frozen for
	// it, calibrated the verdict of the record that stands of it (calibrationStanding), superseded why that calibration
	// no longer stands on the owner's answers it froze (answeredDrafts), and trials the trials an arm its comparison
	// freezes, its calibration's, none where it takes scorecard.RestorationTrials.
	substitution bool
	calibration  *runrecord.RestorationCalibration
	calibrated   *scorecard.CalibrationVerdict
	superseded   string
	trials       int
}

// keys are the keys the draft decides, in its comparisons' order.
func (draft controlDraft) keys() []string {
	keys := make([]string, len(draft.comparisons))
	for index, comparison := range draft.comparisons {
		keys[index] = comparison.Key
	}
	return keys
}

// controlDrafts are the controls the restorations ask for, each built from the commit of the attempt whose reading is
// its target's value, keys that set their targets from one cell under one commit sharing one control, as two readings of
// one attempt share it; and, by key, why a restoration asks for none that can be frozen: a target set by no reading or by
// several, a column no control reads, attempts that measured different cells or name no commit, a value no one commit's
// attempts read. A target set to a reading by hand takes the
// margin substitution names (substitutionBare, or substitutionCalibrated where an adequate calibration of it stands),
// and awaits it where it names none or no adequate calibration stands.
func controlDrafts(ctx context.Context, store artifact.Reader, restorations []scorecard.Restoration, substitution string) ([]controlDraft, map[string]string, error) {
	var drafts []controlDraft
	unresolved := map[string]string{}
	for _, restoration := range restorations {
		draft, why, err := draftOf(ctx, store, restoration, substitution)
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", restoration.Key, err)
		}
		if why != "" {
			unresolved[restoration.Key] = why
			continue
		}
		at := slices.IndexFunc(drafts, func(held controlDraft) bool {
			return held.model == draft.model && held.recipe == draft.recipe && held.task == draft.task && held.userSize == draft.userSize &&
				held.preset == draft.preset && held.policy == draft.policy && held.control == draft.control
		})
		if at < 0 {
			drafts = append(drafts, draft)
			continue
		}
		held := &drafts[at]
		held.comparisons = append(held.comparisons, draft.comparisons...)
		held.awaiting = append(held.awaiting, draft.awaiting...)
		held.wall = max(held.wall, draft.wall)
		held.sources["comparisons"] += "; " + draft.sources["comparisons"]
	}
	return drafts, unresolved, nil
}

// draftOf is the control one restoration asks for, or why it asks for none that can be frozen.
func draftOf(ctx context.Context, store artifact.Reader, restoration scorecard.Restoration, substitution string) (controlDraft, string, error) {
	if len(restoration.Sources) != 1 {
		return controlDraft{}, fmt.Sprintf("%d readings set its target, so no one cell and commit is its control", len(restoration.Sources)), nil
	}
	source := restoration.Sources[0]
	if len(source.Attempts) == 0 {
		return controlDraft{}, "the reading that set its target names no attempt", nil
	}
	observations := make([]runrecord.ServingObservation, 0, len(source.Attempts))
	for _, attempt := range source.Attempts {
		observation, found, err := runrecord.ReadServingObservation(ctx, store, attempt)
		switch {
		case err != nil:
			return controlDraft{}, "", err
		case !found:
			return controlDraft{}, fmt.Sprintf("attempt %s, which set its target, has no serving record in the store", attempt), nil
		}
		observations = append(observations, observation)
	}
	slices.SortFunc(observations, func(a, b runrecord.ServingObservation) int { return cmp.Compare(a.StartedUnixNS, b.StartedUnixNS) })
	first := observations[0]
	reading := restoration.ControlReading(first)
	if reading == "" {
		return controlDraft{}, fmt.Sprintf("its %s timing %q includes no load a control's start decides and names no supported inference request", restoration.Column, restoration.Measure), nil
	}
	inference := reading != runrecord.ReadingLoad && reading != runrecord.ReadingWholeOutput
	for _, observation := range observations {
		switch {
		case observation.Model != first.Model || observation.Recipe != first.Recipe || observation.Task != first.Task || observation.UserSize != first.UserSize ||
			observation.Preset != first.Preset || observation.Policy != first.Policy ||
			inference && (observation.Usage != first.Usage || restoration.ControlReading(observation) != reading || observation.Environment != first.Environment ||
				observation.Outcome != runrecord.OutcomeSucceeded || len(observation.Lost) != 0):
			return controlDraft{}, fmt.Sprintf("the attempts that set its target measured different cells (%s and %s)", first.ID, observation.ID), nil
		case observation.CodeCommit == "":
			return controlDraft{}, fmt.Sprintf("attempt %s, which set its target, names no commit to build its control from", observation.ID), nil
		}
	}
	walls := make([]float64, len(observations))
	var setBy []runrecord.ServingObservation
	for index, observation := range observations {
		walls[index] = float64(observation.MeasuredNS)
		value := scorecard.AttemptReading(observation, reading)
		if inference && value == 0 {
			return controlDraft{}, fmt.Sprintf("attempt %s has no %s", observation.ID, reading), nil
		}
		if value == source.Value && (!inference || !source.LevelAttempt.Valid() || source.LevelAttempt == observation.ID) {
			setBy = append(setBy, observation)
		}
	}
	// The control is the code whose attempt's reading the target's value is: a reference's level is the median of three
	// consecutive readings, one of them, and a reading set by hand is its run's median attempt. The newest attempt had
	// stood in for it, and on Un-0's picture that was a commit already past the slowdown its target was filed against.
	commits := map[string]bool{}
	for _, observation := range setBy {
		commits[observation.CodeCommit] = true
	}
	switch len(commits) {
	case 0:
		return controlDraft{}, fmt.Sprintf("no attempt that set its target read its value %g, so no one commit's code set it", source.Value), nil
	case 1:
	default:
		return controlDraft{}, fmt.Sprintf("attempts of %d commits read its target's value %g (%s), so no one commit's code set it", len(commits), source.Value,
			strings.Join(slices.Sorted(maps.Keys(commits)), ", ")), nil
	}
	set := setBy[0]
	draft := controlDraft{model: first.Model, recipe: first.Recipe, policy: first.Policy, task: first.Task, userSize: first.UserSize, preset: first.Preset,
		control: set.CodeCommit}
	draft.wall = time.Duration(tensorstats.Median(walls))
	margin, from := source.Allowed, fmt.Sprintf("the allowance %s gave it", source.From)
	if source.ByHand {
		draft.substitution = true
		switch substitution {
		case substitutionBare:
			margin, from = 0, "the bare reading it was set to by hand (-substitution-allowance bare)"
		case substitutionCalibrated:
			calibration, calibrated, err := calibrationStanding(ctx, store, restoration.Key)
			if err != nil {
				return controlDraft{}, "", err
			}
			draft.calibration, draft.calibrated = calibration, calibrated
			if calibrated != nil && calibrated.Adequate {
				margin = calibrated.Margin
				from = fmt.Sprintf("the smaller of the noise its calibration %s's record %s read, %g ms, and its practical cap %g ms (%s, recorded at %.12s), applied once (-substitution-allowance calibrated)",
					calibration.ID, calibrated.Record, calibrated.Noise, calibration.Cap, calibration.CapDecision, calibration.CapCommit)
				draft.trials = calibration.Terms.Trials
			} else {
				margin, from = 0, "its calibration, of which no adequate record stands yet (-substitution-allowance calibrated)"
				draft.awaiting = []string{restoration.Key}
			}
		default:
			margin, from = 0, "the substitution allowance, bare or calibrated, which no freeze is given yet"
			draft.awaiting = []string{restoration.Key}
		}
	}
	comparison := runrecord.RestorationComparison{Key: restoration.Key, Reading: reading, Target: restoration.Target.Value, Margin: margin}
	if inference {
		comparison.Request = set.Usage
		if reading.Unit() != "ms" {
			comparison.Margin, comparison.Tolerance = 0, margin
		}
	}
	draft.comparisons = []runrecord.RestorationComparison{comparison}
	sameCell := fmt.Sprintf("the %d serving attempts that set the targets, which all name it", len(observations))
	draft.sources = map[string]string{
		"comparisons": fmt.Sprintf("%s: target %g as the plan holds it, margin %g %s, %s", restoration.Key, restoration.Target.Value, margin, reading.Unit(), from),
		"model":       sameCell, "recipe": sameCell, "task": sameCell, "user_size": sameCell, "preset": sameCell, "policy": sameCell,
		"control": fmt.Sprintf("the commit the attempt whose reading is the target's value %g, %s started %s, ran", source.Value, set.ID,
			time.Unix(0, set.StartedUnixNS).UTC().Format(time.RFC3339)),
	}
	if inference {
		draft.sources["comparisons"] += fmt.Sprintf(", %s from %s", requestName(comparison), set.ID)
	}
	return draft, "", nil
}

// requestName distinguishes comparisons sharing a load at different prompt sizes.
func requestName(comparison runrecord.RestorationComparison) string {
	if r := comparison.Request; r.InputTokens != 0 {
		return fmt.Sprintf("%s (%d input, %d cached, %d output tokens)", comparison.Reading, r.InputTokens, r.CachedTokens, r.OutputTokens)
	}
	return string(comparison.Reading)
}

// controlStanding is what the store holds of a draft's control: the protocol frozen for its keys, none where none is,
// why its keys stand under different protocols where they do, the record that stands for the candidate commit and its
// verdict (standingRecords), why the records that stand disagree where they do, and every other record's verdict, kept
// as history.
type controlStanding struct {
	protocol *runrecord.RestorationProtocol
	split    string
	reused   *scorecard.RestorationControlVerdict
	conflict string
	history  []scorecard.RestorationControlVerdict
}

// trialAttempts are the serving attempts the trials of record handed off, read from store by their identities, a trial
// that handed off none skipped; an attempt the store does not hold is left out, for the judge to say
// (scorecard.JudgeRestorationControl), and one it cannot read is the error. controlEvidence, controlRecords and
// publishControl each read a record's attempts through it.
func trialAttempts(ctx context.Context, store artifact.Reader, record runrecord.RestorationRecord) (map[artifact.ID]runrecord.ServingObservation, error) {
	attempts := map[artifact.ID]runrecord.ServingObservation{}
	for _, trial := range record.Trials {
		for _, id := range trial.Attempts() {
			observation, found, err := runrecord.ReadServingObservation(ctx, store, id)
			if err != nil {
				return nil, fmt.Errorf("trial %d's attempt %s: %w", trial.Sequence, id, err)
			}
			if found {
				attempts[id] = observation
			}
		}
	}
	return attempts, nil
}

// controlEvidence is what the store holds of the control that decides keys, for candidate: the record that stands by the
// one rule a run and a judgment read too (standingRecords), of the protocol frozen now for every key and no other,
// measured for candidate or for code no change since moves, and evidence of its protocol, whatever its outcome, with
// any conflict among the records that stand; every other record is history, which the plan shows and never reuses. code,
// where given, reads which changes move the code a protocol builds; with none, as with a store read alone, only
// candidate's own records stand. No serving attempt outside a record is evidence, whatever its value: the live
// scorecard's attempts ran under no frozen protocol and no control beside them.
func controlEvidence(ctx context.Context, store artifact.Reader, keys []string, candidate string, code ...func() (*codeReach, error)) (controlStanding, error) {
	var standing controlStanding
	for _, key := range keys {
		protocol, found, err := runrecord.RestorationProtocolOf(ctx, store, key)
		switch {
		case err != nil:
			return standing, err
		case !found && standing.protocol != nil, found && standing.protocol != nil && protocol.ID != standing.protocol.ID:
			standing.split = fmt.Sprintf("the keys %s stand under different frozen protocols, so no record decides them all", strings.Join(keys, ", "))
			return standing, nil
		case found:
			standing.protocol = &protocol
		}
	}
	if standing.protocol == nil {
		return standing, nil
	}
	var reach func() (*codeReach, error)
	if len(code) != 0 {
		reach = code[0]
	}
	stand, others, err := standingRecords(ctx, store, reach, *standing.protocol, candidate)
	if err != nil {
		return standing, err
	}
	if len(stand) != 0 {
		standing.reused, standing.conflict, stand = &stand[0].verdict, standingConflict(stand), stand[1:]
	}
	for _, one := range slices.Concat(stand, others) {
		standing.history = append(standing.history, one.verdict)
	}
	return standing, nil
}

// restorationControls runs -restoration-controls: plan reads the store read-only and prints, smallest first, the
// control each restoration target reuses or the commands that measure it; freeze publishes each named key's protocol;
// run measures each named key's frozen protocol once and publishes what it measured.
func restorationControls(ctx context.Context, output io.Writer, root string, roots dataroot.Roots, options restorationOptions) error {
	switch options.verb {
	case restorationPlanVerb, restorationFreezeVerb:
		if err := substitutionMode(options.substitution); err != nil {
			return err
		}
	case restorationRunVerb:
		return runControls(ctx, output, root, roots, cmp.Or(options.pinned, restorationPlan), options.keys)
	default:
		return fmt.Errorf("-restoration-controls takes %s, %s or %s, not %q", restorationPlanVerb, restorationFreezeVerb, restorationRunVerb, options.verb)
	}
	reader, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	history, err := scorecard.ReadHistory(ctx, reader, scorecard.Directory(roots.Store))
	if err == nil {
		var targets map[string]scorecard.Target
		if targets, err = restorationTargets(ctx, root, cmp.Or(options.pinned, restorationPlan)); err == nil {
			var drafts []controlDraft
			var unresolved map[string]string
			var restorations []scorecard.Restoration
			if restorations, err = history.Restorations(targets); err == nil {
				drafts, unresolved, err = controlDrafts(ctx, reader, restorations, options.substitution)
			}
			if err == nil {
				err = answeredDrafts(ctx, root, drafts)
			}
			if err == nil {
				drafts, unresolved = selectedDrafts(drafts, unresolved, options.keys)
				if options.verb == restorationPlanVerb {
					err = planControls(ctx, output, root, reader, drafts, unresolved, targets, options)
				} else {
					err = errors.Join(reader.Close(), freezeControls(ctx, output, root, roots, drafts, unresolved, options.substitution))
					return err
				}
			}
		}
	}
	return errors.Join(err, reader.Close())
}

// answeredDrafts holds each draft's calibration to the owner's answers it froze (calibrationAnswered) and to the terms
// a reader knows without listing the cell's files, this machine and the commit that set its target (calibrationMoved),
// whatever its record says: a draft whose calibration no longer stands on them awaits a calibration frozen anew
// (supersede), so a plan fails on it and a freeze freezes the calibration again (freezeCalibration), never a comparison
// from superseded answers or another machine's or commit's calibration. An adequate calibration had given its comparison
// its margin and trials after its cap, levels or rounds were answered anew (SQA-833), or after its machine or control
// commit moved (SQA-836).
func answeredDrafts(ctx context.Context, root string, drafts []controlDraft) error {
	machine := sync.OnceValues(controlMachine)
	for index := range drafts {
		draft := &drafts[index]
		if draft.calibration == nil {
			continue
		}
		why, err := calibrationSuperseded(ctx, root, machine, *draft.calibration, draft.control)
		if err != nil {
			return err
		}
		if why != "" {
			draft.supersede(why)
		}
	}
	return nil
}

// supersede marks the draft's calibration as standing no longer, why says, so its key awaits a calibration frozen anew:
// its margin none and its trials the default, whatever its record says.
func (draft *controlDraft) supersede(why string) {
	key := draft.calibration.Terms.Comparisons[0].Key
	draft.superseded, draft.trials = why, 0
	if !slices.Contains(draft.awaiting, key) {
		draft.awaiting = append(draft.awaiting, key)
	}
	for at := range draft.comparisons {
		if draft.comparisons[at].Key == key {
			draft.comparisons[at].Margin = 0
		}
	}
}

// calibrationSuperseded says why calibration no longer stands, empty where it does: on the owner's answers it froze
// (calibrationAnswered), then on this machine, machine read once by its caller, and on control, the commit that set its
// key's target (calibrationMoved). A run, which knows no such commit, gives the calibration's own.
func calibrationSuperseded(ctx context.Context, root string, machine func() (string, error), calibration runrecord.RestorationCalibration, control string) (string, error) {
	why, err := calibrationAnswered(ctx, root, calibration)
	if err != nil || why != "" {
		return why, err
	}
	current, err := machine()
	if err != nil {
		return "", err
	}
	return calibrationMoved(calibration, current, control)
}

// calibrationDecides says whether a key's calibration, and not the comparison protocol frozen for it, decides what a run
// and a plan do for the key: where no comparison is frozen (found false); where the calibration was frozen after it, as
// one frozen anew on moved terms or answers is (freezeCalibration), which moves only the calibration's own alias
// (runrecord.RestorationCalibrationAlias); or where the calibration no longer stands (superseded), so the margin the
// comparison was frozen with is stale. A comparison frozen from an adequate calibration still standing was frozen after
// it, and decides. A refrozen calibration had been masked by the comparison its predecessor gave a margin: a run ran or
// refused that comparison, and a plan reused it (SQA-837).
func calibrationDecides(calibration *runrecord.RestorationCalibration, protocol runrecord.RestorationProtocol, found bool, superseded string) bool {
	return calibration != nil && (!found || calibration.Terms.FrozenUnixNS > protocol.FrozenUnixNS || superseded != "")
}

// calibrationMoved says why calibration was frozen on another machine or another control commit than machine and
// control, empty where it was frozen on these: its terms with them in place of its own are the terms it froze
// (sameTerms). They are the terms a plan or a run knows without listing the cell's files; a freeze compares every term
// (freezeCalibration). A calibration frozen on another machine had stood: its trials, refused there (controlChanges),
// left its key with no run and no freeze (SQA-836).
func calibrationMoved(calibration runrecord.RestorationCalibration, machine, control string) (string, error) {
	now := calibration.Terms
	now.Machine, now.Control = machine, control
	same, err := sameTerms(calibration.Terms, now)
	switch {
	case err != nil || same:
		return "", err
	case calibration.Terms.Control != control:
		return fmt.Sprintf("it builds %.12s, not %.12s, whose attempt set its target; freeze it again", calibration.Terms.Control, control), nil
	}
	return "it was frozen on another machine than this one (plan.MachineIdentity and the host's name); freeze it again", nil
}

// selectedDrafts are the drafts and unresolved keys keys name, every one where keys names none; a draft one of whose
// keys keys names is kept whole, as its control decides them together.
func selectedDrafts(drafts []controlDraft, unresolved map[string]string, keys []string) ([]controlDraft, map[string]string) {
	if len(keys) == 0 {
		return drafts, unresolved
	}
	drafts = slices.DeleteFunc(slices.Clone(drafts), func(draft controlDraft) bool {
		return !slices.ContainsFunc(draft.keys(), func(key string) bool { return slices.Contains(keys, key) })
	})
	unresolved = maps.Clone(unresolved)
	maps.DeleteFunc(unresolved, func(key, _ string) bool { return !slices.Contains(keys, key) })
	return drafts, unresolved
}

// planControls prints, smallest expected wall first, each draft's control: the record reused for the candidate where
// one is exact evidence (controlEvidence), or the freeze and run that measure it with the wall its trials are expected
// to take, two arms of scorecard.RestorationTrials trials at the median wall of the attempts that set its targets; the
// records kept as history; and, last, each key no control can be frozen for, with why.
func planControls(ctx context.Context, output io.Writer, root string, store *overgodb.Store, drafts []controlDraft, unresolved map[string]string,
	targets map[string]scorecard.Target, options restorationOptions) error {
	candidate := options.candidate
	if candidate == "" {
		head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
		if err != nil {
			return err
		}
		candidate = strings.TrimSpace(string(head))
	}
	// The plan's approvals are read once, where a frozen protocol asks for them (approvalsOf).
	type approved struct {
		approvals []scorecard.Replacement
		document  plan.Plan
	}
	approvals := sync.OnceValues(func() (approved, error) {
		approvals, document, err := approvalsOf(ctx, root, cmp.Or(options.pinned, restorationPlan))
		return approved{approvals, document}, err
	})
	now := time.Now()
	code := sync.OnceValues(func() (*codeReach, error) { return newCodeReach(ctx, root) })
	slices.SortStableFunc(drafts, func(a, b controlDraft) int { return cmp.Compare(a.wall, b.wall) })
	keys := len(unresolved)
	for _, draft := range drafts {
		keys += len(draft.comparisons)
	}
	fmt.Fprintf(output, "restoration controls for %.12s: %d controls for %d keys, %d keys no control can be frozen for; a plan grants nothing\n",
		candidate, len(drafts), keys, len(unresolved))
	if err := claimLines(ctx, output, store); err != nil {
		return err
	}
	var missing []string
	for index, draft := range drafts {
		keys := draft.keys()
		standing, err := controlEvidence(ctx, store, keys, candidate, code)
		if err != nil {
			return err
		}
		// A substitution whose calibration decides it (calibrationDecides) has no comparison yet: the one frozen before
		// the calibration is neither reused nor approved, and the plan freezes and runs as for a key with none.
		var outrun *runrecord.RestorationProtocol
		if draft.substitution && options.substitution == substitutionCalibrated && standing.protocol != nil &&
			calibrationDecides(draft.calibration, *standing.protocol, true, draft.superseded) {
			outrun, standing = standing.protocol, controlStanding{}
		}
		trials := time.Duration(2*scorecard.RestorationTrials) * draft.wall
		request := draft.preset.String()
		if !draft.preset.Ran() {
			request = "its verified request"
		}
		if draft.userSize {
			request += " at a person's size"
		}
		fmt.Fprintf(output, "%d. %s: control %.12s, %s %s, expected trials wall %s (2 arms x %d trials x %s)\n", index+1, strings.Join(keys, ", "), draft.control,
			draft.task, request, trials.Round(time.Second), scorecard.RestorationTrials, draft.wall.Round(time.Millisecond))
		for _, comparison := range draft.comparisons {
			fmt.Fprintf(output, "   %s %s: target %g, margin %g %s\n", comparison.Key, requestName(comparison), comparison.Target, comparison.Allowance(), comparison.Reading.Unit())
		}
		if draft.substitution && options.substitution == substitutionCalibrated {
			why, err := calibrationPlanned(ctx, output, root, draft)
			if err != nil {
				return err
			}
			if why != "" {
				missing = append(missing, keys[0]+": "+why)
			}
		}
		if outrun != nil {
			why := "was frozen after it"
			if draft.superseded != "" {
				why = "no longer stands, and gave it a stale margin"
			}
			fmt.Fprintf(output, "   its comparison %s no longer decides it: its calibration %s %s\n", outrun.ID, draft.calibration.ID, why)
		}
		stale := standing.protocol != nil && standing.protocol.Control != draft.control
		if stale {
			fmt.Fprintf(output, "   its frozen protocol %s builds %.12s, not %.12s, whose attempt set its target: freeze it again\n", standing.protocol.ID,
				standing.protocol.Control, draft.control)
		} else if standing.protocol != nil && draft.task == recipe.TaskInference && slices.ContainsFunc(keys, func(key string) bool { return !draft.matchesRequest(*standing.protocol, key) }) {
			stale = true
			fmt.Fprintf(output, "   its frozen protocol %s differs from the original requests or allowances: freeze it again\n", standing.protocol.ID)
		} else if standing.protocol != nil && standing.reused == nil && standing.conflict == "" {
			here, err := controlMachine()
			if err != nil {
				return err
			}
			if stale = standing.protocol.Machine != here; stale {
				fmt.Fprintf(output, "   its frozen protocol %s was frozen on another machine than this one (plan.MachineIdentity and the host's name): freeze it again\n", standing.protocol.ID)
			}
		}
		// Reuse needs no freeze, even where a command cannot be formed now.
		switch {
		case stale:
		case standing.split != "":
			fmt.Fprintf(output, "   refused: %s; freeze them again together\n", standing.split)
		case standing.conflict != "":
			fmt.Fprintf(output, "   inconclusive: %s; a new run needs a recorded change\n", standing.conflict)
			continue
		case standing.reused != nil:
			fmt.Fprintf(output, "   reuses %s: %s\n", standing.reused.Record, standing.reused.Outcome)
			continue
		}
		active, found, err := modelrecipe.ActiveRecord(ctx, store, draft.model, draft.task)
		if err != nil {
			return err
		}
		if !found || active.Definition.ID != draft.recipe {
			fmt.Fprintf(output, "   no freeze: the model's active %s recipe is %s, not the %s its targets were set under, so no command measures that cell now\n",
				draft.task, active.Definition.ID, draft.recipe)
			continue
		}
		for _, verdict := range standing.history {
			fmt.Fprintf(output, "   history %s: %s %s\n", verdict.Record, verdict.Outcome, strings.Join(slices.Concat(verdict.Rejected, verdict.Short), "; "))
		}
		freeze := "go run ./cmd/validate -restoration-controls freeze -keys " + strings.Join(keys, ",")
		switch {
		case draft.substitution && options.substitution == substitutionCalibrated:
			freeze += " -substitution-allowance " + substitutionCalibrated
		case len(draft.awaiting) > 0:
			freeze += " -substitution-allowance <" + substitutionBare + "|" + substitutionCalibrated + ">"
		}
		if standing.protocol == nil || stale || len(draft.awaiting) > 0 {
			fmt.Fprintf(output, "   %s\n", freeze)
		}
		if standing.protocol != nil && !stale {
			// The lead's pretrial decision that approves this control names it and each key's pin (plan.Replacement),
			// blocks the steps it gates (plan.ReplacementGates), and is answered and on the trunk before the run starts
			// (controlRefusal), so before it measures its candidate (scorecard.DecideReplacement).
			held, err := approvals()
			if err != nil {
				return err
			}
			for _, comparison := range draft.comparisons {
				approval, _ := scorecard.ApprovalOf(held.approvals, comparison.Key, targets[comparison.Key], standing.protocol.ID)
				if approval != nil && approval.Precedes(now) {
					continue
				}
				if err := printControlDecision(output, held.document, comparison, targets[comparison.Key], *standing.protocol, now); err != nil {
					return err
				}
			}
			if why := controlRefusal(*standing.protocol, targets, held.approvals, now); why != "" {
				fmt.Fprintf(output, "   record the lead's decision on the trunk before running: %s\n", why)
				continue
			}
		}
		fmt.Fprintf(output, "   go run ./cmd/validate -restoration-controls run -keys %s\n", strings.Join(keys, ","))
	}
	for _, key := range slices.Sorted(maps.Keys(unresolved)) {
		fmt.Fprintf(output, "- %s: no control: %s\n", key, unresolved[key])
	}
	if len(missing) > 0 {
		return fmt.Errorf("-restoration-controls plan -substitution-allowance %s: %d substitutions have no adequate frozen calibration record, and calibrated planning needs every one's:\n  %s",
			substitutionCalibrated, len(missing), strings.Join(missing, "\n  "))
	}
	return nil
}

// printControlDecision prepares the exact input to plan -add, leaving the lead to decide before any trial.
// A pending decision or an answer waiting to land already names the next action.
func printControlDecision(output io.Writer, document plan.Plan, comparison runrecord.RestorationComparison, target scorecard.Target,
	protocol runrecord.RestorationProtocol, now time.Time) error {
	for _, pending := range document.Decisions {
		if pending.Replaces != nil && pending.Replaces.Key == comparison.Key {
			_, err := fmt.Fprintf(output, "   decision %s already covers %s. See go run ./cmd/plan -decisions\n", pending.ID, comparison.Key)
			return err
		}
	}
	for _, replacement := range document.Replacements {
		if replacement.Key == comparison.Key && replacement.Control == protocol.ID.String() {
			_, err := fmt.Fprintf(output, "   check the filing and landing of decision %s for %s\n", replacement.Decision, comparison.Key)
			return err
		}
	}
	decision := plan.Decision{
		ID:       "compare-" + strings.TrimPrefix(comparison.Key, "scorecard-regressed-") + "-" + protocol.ID.DigestHex()[:12],
		Question: fmt.Sprintf("Compare %s against %.12s with %d trials per build or keep %g %s?", comparison.Key, protocol.Control, protocol.Trials, target.Value, comparison.Reading.Unit()),
		Options:  []string{plan.ReplaceThePin, plan.KeepThePin}, Recommendation: plan.ReplaceThePin, Asked: now.UTC().Format(time.DateOnly),
		Replaces: &plan.Replacement{Key: comparison.Key, Pin: target.Value, Filing: target.Filing(), Control: protocol.ID.String(),
			Reason: fmt.Sprintf("Measure %s on both builds from the same %s start with the frozen %g %s allowance and all protected costs.", requestName(comparison), protocol.Start, comparison.Allowance(), comparison.Reading.Unit())},
	}
	for _, gated := range plan.ReplacementGates(document, comparison.Key) {
		decision.Blocks = append(decision.Blocks, gated.String())
	}
	data, err := json.Marshal(map[string][]plan.Decision{"decisions": {decision}})
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "   before the run, the lead decides. Input for go run ./cmd/plan -add -from -\n%s\n", data)
	return err
}

// calibrationPlanned prints a substitution's calibration as a calibrated plan reads it: the owner's practical cap for
// the key, the calibration frozen for it and the verdict of the record that stands of it (scorecard.CalibrationVerdict);
// and says why it has no adequate frozen calibration record, empty where it has one that still stands on the answers it
// froze (answeredDrafts).
func calibrationPlanned(ctx context.Context, output io.Writer, root string, draft controlDraft) (string, error) {
	key := draft.keys()[0]
	if commit, answer, err := ownerAnswer(ctx, root, capDecision(key)); err != nil {
		fmt.Fprintf(output, "   stops: no calibration of it can be frozen: %v\n", err)
	} else {
		fmt.Fprintf(output, "   practical cap: %s (%s, recorded at %.12s)\n", answer, capDecision(key), commit)
	}
	switch {
	case draft.calibration == nil:
		return "no calibration is frozen for it", nil
	case draft.superseded != "":
		fmt.Fprintf(output, "   calibration %s no longer stands: %s\n", draft.calibration.ID, draft.superseded)
		return "its calibration " + draft.calibration.ID.String() + " no longer stands: " + draft.superseded, nil
	case draft.calibrated == nil:
		fmt.Fprintf(output, "   calibration %s, %d trials an arm: not run yet\n", draft.calibration.ID, draft.calibration.Terms.Trials)
		return "its calibration " + draft.calibration.ID.String() + " has no record", nil
	}
	var said bytes.Buffer
	calibrationSaid(&said, *draft.calibration, *draft.calibrated)
	for line := range strings.Lines(said.String()) {
		fmt.Fprintf(output, "   %s", line)
	}
	if !draft.calibrated.Adequate {
		return "its calibration's record " + draft.calibrated.Record.String() + " is not adequate: " + strings.Join(draft.calibrated.Why, "; "), nil
	}
	return "", nil
}

// freezeControls freezes and publishes the protocol of each draft: the cell's command as a run measures it, the files
// its load reads and the start that load is timed from (loadListing), the machine as plan.MachineIdentity reads it,
// scorecard's RestorationTrials trials an arm in the one order, stop rule and set of protected costs a control has, at
// the time it is frozen. A draft whose margin awaits the substitution allowance is refused, and so is a key no control
// can be frozen for, with every other draft frozen; under substitution calibrated, a substitution whose calibration no
// adequate record of stands has its calibration frozen instead (freezeCalibration), and a protocol frozen with a
// calibrated margin says the lead decision its new identity needs before a candidate is timed.
func freezeControls(ctx context.Context, output io.Writer, root string, roots dataroot.Roots, drafts []controlDraft, unresolved map[string]string, substitution string) error {
	var refused []string
	for _, key := range slices.Sorted(maps.Keys(unresolved)) {
		refused = append(refused, key+": "+unresolved[key])
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	cells, err := controlCells(ctx, store)
	if err != nil {
		return err
	}
	for _, draft := range drafts {
		// A substitution's calibration stands only on the terms and answers it froze: an adequate one on other terms is
		// frozen anew, and gives its comparison no margin.
		if substitution == substitutionCalibrated && (len(draft.awaiting) > 0 || draft.calibration != nil) {
			standing, err := freezeCalibration(ctx, output, root, roots, store, cells, draft)
			if err != nil {
				refused = append(refused, strings.Join(draft.keys(), ", ")+": "+err.Error())
			}
			if err != nil || !standing || len(draft.awaiting) > 0 {
				continue
			}
		}
		if len(draft.awaiting) > 0 {
			refused = append(refused, strings.Join(draft.awaiting, ", ")+": a substitution's margin is the owner's decision substitution-allowance; give -substitution-allowance "+substitutionBare+" or "+substitutionCalibrated)
			continue
		}
		protocol, err := frozenProtocol(ctx, root, roots, cells, draft)
		var kept bool
		if err == nil {
			var after int64
			if draft.calibration != nil {
				after = draft.calibration.Terms.FrozenUnixNS
			}
			protocol, kept, err = unchangedFreeze(ctx, store, draft.keys(), protocol, after)
		}
		if err == nil && !kept {
			protocol, err = runrecord.PublishRestorationProtocol(ctx, store, protocol)
		}
		if err != nil {
			refused = append(refused, strings.Join(draft.keys(), ", ")+": "+err.Error())
			continue
		}
		if kept {
			fmt.Fprintf(output, "kept %s for %s: nothing it froze has changed, so its records and the approvals that name it still stand\n", protocol.ID,
				strings.Join(draft.keys(), ", "))
			continue
		}
		fmt.Fprintf(output, "froze %s for %s: control %.12s, %d inputs of %d bytes, %d trials an arm\n", protocol.ID, strings.Join(draft.keys(), ", "), protocol.Control,
			len(protocol.Inputs), protocol.InputBytes(), protocol.Trials)
		if draft.calibrated != nil {
			fmt.Fprintf(output, "  a new identity carries no approval: before a candidate is timed, the lead's decision replacing %s's pin names %s\n",
				strings.Join(draft.keys(), ", "), protocol.ID)
		}
	}
	if len(refused) > 0 {
		return fmt.Errorf("-restoration-controls freeze: %d refused:\n  %s", len(refused), strings.Join(refused, "\n  "))
	}
	return nil
}

// unchangedFreeze is the protocol frozen already for every one of keys where it freezes the terms a freeze makes now
// (sameTerms), frozen after after, the freeze of the calibration a comparison takes its margin from: a retry keeps it,
// its identity, its keys' aliases and so the records and approvals that name it, where a second freeze of the same terms
// would make a new identity no approval names, as one after a landing did, its account of its inputs naming another
// checkout. Otherwise it is protocol, to publish. A comparison frozen before its calibration is never kept, its terms
// alike or not: kept, it would stay the older, and the calibration would decide its key for ever (calibrationDecides).
func unchangedFreeze(ctx context.Context, store artifact.Reader, keys []string, protocol runrecord.RestorationProtocol, after int64) (runrecord.RestorationProtocol, bool, error) {
	var standing *runrecord.RestorationProtocol
	for _, key := range keys {
		frozen, found, err := runrecord.RestorationProtocolOf(ctx, store, key)
		if err != nil || !found || standing != nil && frozen.ID != standing.ID || frozen.FrozenUnixNS < after {
			return protocol, false, err
		}
		standing = &frozen
	}
	same, err := sameTerms(*standing, protocol)
	if err != nil || !same {
		return protocol, false, err
	}
	return *standing, true, nil
}

// sameTerms says whether now, the protocol a freeze makes now, freezes the terms frozen froze: its identity, taken at
// frozen's clock and with frozen's account of where each field came from (Sources, which names the checkout a freeze
// read and so moves with every landing), is frozen's own (runrecord.NewRestorationProtocol). Any other term, a
// comparison, the cell, an input, the machine, the control commit, the command, the start or the trials, makes it
// another. It is the one comparison of frozen terms: a protocol's retry (unchangedFreeze) and a calibration's terms
// (calibrationMoved, freezeCalibration) read it.
func sameTerms(frozen, now runrecord.RestorationProtocol) (bool, error) {
	again := now
	again.FrozenUnixNS, again.Sources = frozen.FrozenUnixNS, frozen.Sources
	again, err := runrecord.NewRestorationProtocol(again)
	if err != nil {
		return false, err
	}
	held, err := runrecord.NewRestorationProtocol(frozen)
	if err != nil {
		return false, err
	}
	return again.ID == held.ID, nil
}

// freezeCalibration freezes the control-against-control calibration of a substitution draft (draft.substitution) whose
// key no calibration standing on the terms and answers a freeze reads now is frozen for: its terms as a control's
// (frozenProtocol), its key's comparison without a margin, both arms building the commit that set its target, at the
// trials an arm every calibration runs (roundsDecision), judged by the owner's practical cap for the key (capDecision)
// and the confidence and power every paired judge reads (levelsDecision), each read from the landing that recorded its
// answer (ownerAnswer). A key whose cap, levels or rounds no landing answered stops, said so. It says whether the
// calibration frozen for the key stands, kept: one that still stands on the answers it froze (answeredDrafts) and on the
// terms a freeze makes now (sameTerms) is kept, unrun for its run, inadequate because its own trials, not a new freeze,
// say why, as a record whose power is inadequate at the decided rounds stops its key; and an adequate one gives its
// comparison its margin (freezeControls). One that does not, run or not, is frozen anew. A calibration had been kept
// whatever its terms, so one frozen on another machine, inputs or control commit was refused every run and every
// freeze, and an adequate one gave its comparison another machine's margin (SQA-836).
func freezeCalibration(ctx context.Context, output io.Writer, root string, roots dataroot.Roots, store *overgodb.Store, cells []ModelValidation, draft controlDraft) (bool, error) {
	key := draft.keys()[0]
	var answers [3]struct{ commit, answer string }
	for index, decision := range []string{capDecision(key), levelsDecision, roundsDecision} {
		commit, answer, err := ownerAnswer(ctx, root, decision)
		if err != nil {
			return false, fmt.Errorf("the key stops: %w", err)
		}
		answers[index].commit, answers[index].answer = commit, answer
	}
	cap, err := answeredCap(answers[0].answer)
	if err != nil {
		return false, err
	}
	confidence, power, err := answeredLevels(answers[1].answer)
	if err != nil {
		return false, err
	}
	rounds, err := answeredRounds(answers[2].answer)
	if err != nil {
		return false, err
	}
	// The calibration's comparison carries no margin, whatever an adequate record of it gave the draft's.
	draft.trials, draft.comparisons = rounds, slices.Clone(draft.comparisons)
	for at := range draft.comparisons {
		if draft.comparisons[at].Key == key {
			draft.comparisons[at].Margin = 0
		}
	}
	terms, err := frozenProtocol(ctx, root, roots, cells, draft)
	if err != nil {
		return false, err
	}
	terms.Sources["trials"] = fmt.Sprintf("%d, decided %s at %.12s", rounds, roundsDecision, answers[2].commit)
	superseded := draft.superseded
	if draft.calibration != nil && superseded == "" {
		same, err := sameTerms(draft.calibration.Terms, terms)
		switch {
		case err != nil:
			return false, err
		case same && draft.calibrated == nil:
			fmt.Fprintf(output, "kept calibration %s for %s: it awaits its run (-restoration-controls run -keys %s)\n", draft.calibration.ID, key, key)
			return true, nil
		case same && !draft.calibrated.Adequate:
			fmt.Fprintf(output, "kept calibration %s for %s: its record %s is no adequate calibration: %s\n", draft.calibration.ID, key, draft.calibrated.Record,
				strings.Join(draft.calibrated.Why, "; "))
			return true, nil
		case same:
			return true, nil
		}
		superseded = "its terms are not those a freeze makes now: its machine, inputs, command, start, control commit or comparison moved"
	}
	if superseded != "" {
		terms.Sources["comparisons"] = fmt.Sprintf("%s: target %g as the plan holds it, margin 0 ms, its calibration %s no longer standing (%s)",
			key, draft.comparisons[0].Target, draft.calibration.ID, superseded)
	}
	calibration, err := runrecord.PublishRestorationCalibration(ctx, store, runrecord.RestorationCalibration{Version: artifact.InitialDocumentVersion, Terms: terms,
		Cap: cap, CapDecision: capDecision(key), CapCommit: answers[0].commit, Confidence: confidence, Power: power, LevelsDecision: levelsDecision,
		LevelsCommit: answers[1].commit, RoundsDecision: roundsDecision, RoundsCommit: answers[2].commit})
	if err != nil {
		return false, err
	}
	fmt.Fprintf(output, "froze calibration %s for %s: both arms %.12s, cap %g ms (%s at %.12s), confidence %g and power %g (%s at %.12s), %d trials an arm (%s at %.12s)\n",
		calibration.ID, key, terms.Control, cap, calibration.CapDecision, answers[0].commit, confidence, power, levelsDecision, answers[1].commit, rounds, roundsDecision,
		answers[2].commit)
	if superseded != "" {
		fmt.Fprintf(output, "  in place of %s, which no longer stands: %s\n", draft.calibration.ID, superseded)
	}
	return false, nil
}

// calibrationAnswered says why a calibration no longer stands on the answers it froze, empty where it does: its cap's,
// levels' and rounds' decisions must still be answered by the landings it names, with the values it froze
// (ownerAnswer).
func calibrationAnswered(ctx context.Context, root string, calibration runrecord.RestorationCalibration) (string, error) {
	for _, held := range []struct {
		decision, commit string
		read             func(string) (bool, error)
	}{
		{calibration.CapDecision, calibration.CapCommit, func(answer string) (bool, error) {
			cap, err := answeredCap(answer)
			return cap == calibration.Cap, err
		}},
		{calibration.LevelsDecision, calibration.LevelsCommit, func(answer string) (bool, error) {
			confidence, power, err := answeredLevels(answer)
			return confidence == calibration.Confidence && power == calibration.Power, err
		}},
		{calibration.RoundsDecision, calibration.RoundsCommit, func(answer string) (bool, error) {
			rounds, err := answeredRounds(answer)
			return rounds == calibration.Terms.Trials, err
		}},
	} {
		commit, answer, err := ownerAnswer(ctx, root, held.decision)
		same := false
		if err == nil {
			same, err = held.read(answer)
		}
		if err != nil {
			return fmt.Sprintf("whether the owner's decision %s is still answered as it froze, by %.12s, cannot be told: %v", held.decision, held.commit, err), nil
		}
		if commit != held.commit || !same {
			return fmt.Sprintf("the owner's decision %s is no longer answered as it froze, by %.12s; freeze it again", held.decision, held.commit), nil
		}
	}
	return "", nil
}

// controlCells are the registered cells a control can freeze, each given the command validate -run measures it by: a
// training proof the command its recipe keeps (groundTraining), the one the attempts that set its targets ran, since
// a proof's command is that recorded command bounded to the proof's steps (trainingRun). A freeze had read the cells
// ungrounded, so a training proof's command named no recorded run and was refused.
func controlCells(ctx context.Context, store *overgodb.Store) ([]ModelValidation, error) {
	cells, err := registeredCells(ctx, store)
	if err != nil {
		return nil, err
	}
	return cells, groundTraining(ctx, store, cells)
}

// frozenProtocol is the protocol a draft freezes now (freezeControls).
func frozenProtocol(ctx context.Context, root string, roots dataroot.Roots, cells []ModelValidation, draft controlDraft) (runrecord.RestorationProtocol, error) {
	at := slices.IndexFunc(cells, func(cell ModelValidation) bool {
		return cell.Model == draft.model && cell.Recipe == draft.recipe && cell.Kind == draft.task && timedValidation(cell.Validation) &&
			(cell.Validation == imageUserSize || cell.Validation == videoUserSize) == draft.userSize
	})
	if at < 0 {
		return runrecord.RestorationProtocol{}, fmt.Errorf("no registered cell of model %s measures recipe %s now, so no command runs the cell the targets were set on", draft.model, draft.recipe)
	}
	name, args, _, err := cellCommand(cells[at], roots.Store)
	if err != nil {
		return runrecord.RestorationProtocol{}, err
	}
	listing, start, startSource, err := loadListing(cells[at], name, args)
	if err != nil {
		return runrecord.RestorationProtocol{}, err
	}
	var listed, said bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: "go", Args: listing, Dir: root, Env: mergeEnvironment(os.Environ(), []string{dataroot.Env + "=" + filepath.Dir(roots.Store)}),
		Stdout: &listed, Stderr: &said})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("go %s: exit %d: %s", strings.Join(listing, " "), receipt.ExitCode, strings.TrimSpace(said.String()))
	}
	var inputs []runrecord.RestorationInput
	if err == nil {
		err = json.Unmarshal(listed.Bytes(), &inputs)
	}
	if err != nil {
		return runrecord.RestorationProtocol{}, err
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return runrecord.RestorationProtocol{}, err
	}
	machine, err := controlMachine()
	if err != nil {
		return runrecord.RestorationProtocol{}, err
	}
	sources := maps.Clone(draft.sources)
	maps.Copy(sources, map[string]string{
		"inputs":    fmt.Sprintf("go %s, the files the cell's load reads, from the checkout at %.12s", strings.Join(listing[1:], " "), strings.TrimSpace(string(head))),
		"machine":   "plan.MachineIdentity and the host's name, as the freeze read them",
		"package":   "the cell's command as validate -run measures it (cellCommand)",
		"arguments": "the cell's command as validate -run measures it (cellCommand)",
		"start":     startSource,
		"trials":    "scorecard.RestorationTrials, the attempts that judge a cell under a new environment",
	})
	// A native view has no GGUF file to list. Rebuild its image identity
	// without the memo and bind the same directory as the cycle's cell.
	if len(inputs) == 0 && draft.task == recipe.TaskInference {
		path := cells[at].Location
		view, err := modelartifact.FromGGUFPath(ctx, path, hfconvert.OpenDirectory)
		if err != nil {
			return runrecord.RestorationProtocol{}, err
		}
		if view.Manifest.ID != draft.model || len(runrecord.LoadFiles(view)) != 0 {
			return runrecord.RestorationProtocol{}, fmt.Errorf("%s is not the directory view of %s", path, draft.model)
		}
		inputs, err = viewFiles(path)
		if err != nil {
			return runrecord.RestorationProtocol{}, err
		}
		sources["inputs"] = fmt.Sprintf("the files of %s serving the verified directory view %s", path, draft.model)
	}
	if draft.trials != 0 {
		sources["trials"] = fmt.Sprintf("%d, the trials an arm its calibration froze, at which a loss of its practical cap is resolved", draft.trials)
	}
	maps.Copy(sources, map[string]string{
		"order":          "the one order a restoration control runs",
		"protected":      "every cost a restoration control protects (runrecord.RestorationCosts)",
		"stop":           "the one stop rule a restoration control runs by",
		"frozen_unix_ns": "the freeze's clock, before any trial",
	})
	return runrecord.RestorationProtocol{
		Version: artifact.InitialDocumentVersion, Comparisons: draft.comparisons, Model: draft.model, Recipe: draft.recipe, Task: draft.task, UserSize: draft.userSize,
		Preset: draft.preset, Policy: draft.policy, Inputs: inputs, Machine: machine, Control: draft.control, Package: args[1], Arguments: args[2:],
		Start: start, Trials: cmp.Or(draft.trials, scorecard.RestorationTrials), Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts,
		Stop: runrecord.RestorationEveryTrial, FrozenUnixNS: time.Now().UnixNano(), Sources: sources,
	}, nil
}

// loadListing is the command that names the files the load of cell, measured by the command name args, reads
// (runrecord.WriteLoadFiles), the start a control's trials time that load from, and where that start came from: a
// serving cell's recipe measure lists them by recipe load-files and drops them before its clock, so its trials start
// from a drop; a training proof's cmd/train lists them by -load-files and drops none, so its trials start partly
// resident, each recording how much of them is. Any other command is no load a control can build and run.
func loadListing(cell ModelValidation, name string, args []string) ([]string, runrecord.LoadStart, string, error) {
	switch {
	case name == "go" && len(args) >= 3 && args[0] == "run" && args[2] == "measure":
		return slices.Concat([]string{"run", args[1], "load-files"}, args[3:]), runrecord.LoadStartDropped,
			"dropped, the start a serving cell's load is timed from (cmd/recipe droppedLoad)", nil
	case cell.Validation == trainingProof && name == "go" && len(args) >= 2 && args[0] == "run":
		return slices.Concat(args, []string{"-load-files"}), runrecord.LoadStartResident,
			"partly resident: a training load drops none of its files (cmd/train), so each trial records how much of them is resident before its clock", nil
	}
	return nil, "", "", fmt.Errorf("the cell's command %s %s is no recipe measure or training proof a control can build and run", name, strings.Join(args, " "))
}

// controlMachine is the machine a control runs on, as a freeze and every trial read it: the host's name and
// plan.MachineIdentity's words, the GPU driver, the cards and the device libraries a process there may load.
func controlMachine() (string, error) {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return "", err
	}
	return "host " + machine.Host + "\n" + plan.MachineIdentity(), nil
}

// viewFiles binds the individual files behind a logical model image, including
// configuration and tokenizer data. Added and removed paths change the list.
func viewFiles(path string) ([]runrecord.RestorationInput, error) {
	files := map[string]artifact.ID{}
	if err := modelFiles(path, files); err != nil {
		return nil, err
	}
	var inputs []runrecord.RestorationInput
	for _, file := range slices.Sorted(maps.Keys(files)) {
		info, err := os.Stat(file)
		if err != nil {
			return nil, err
		}
		id, err := artifact.IdentifyFile(artifact.KindFile, file)
		if err != nil {
			return nil, err
		}
		inputs = append(inputs, runrecord.RestorationInput{Path: file, Bytes: uint64(info.Size()), File: id})
	}
	return inputs, nil
}

// controlIdentities are the identities the store records of a protocol's inputs, by path: for each input, the one
// artifact among the protocol's model and the components of its model's manifest that the store locates at the input's
// path. An input none of them is located at, or more than one, has no recorded identity its bytes can be verified
// against, so the control does not run (runControl).
func controlIdentities(ctx context.Context, store artifact.Reader, protocol runrecord.RestorationProtocol) (map[string]artifact.ID, error) {
	owners := []artifact.ID{protocol.Model}
	manifest, found, err := store.Manifest(ctx, protocol.Model)
	if err != nil {
		return nil, err
	}
	if found {
		for _, component := range manifest.Components {
			owners = append(owners, component.Artifact)
		}
	}
	located := map[string][]artifact.ID{}
	view := len(protocol.Inputs) > 0 && protocol.Inputs[0].File.Valid()
	for _, owner := range owners {
		locations, err := store.Locations(ctx, owner)
		if err != nil {
			return nil, err
		}
		for _, location := range locations {
			if view && owner != protocol.Model && location.Kind == artifact.LocationDirectory && len(protocol.Arguments) != 0 && location.Value == protocol.Arguments[len(protocol.Arguments)-1] {
				for _, input := range protocol.Inputs {
					located[input.Path] = []artifact.ID{input.File}
				}
			}
			if location.Kind == artifact.LocationFile && !slices.Contains(located[location.Value], owner) {
				located[location.Value] = append(located[location.Value], owner)
			}
		}
	}
	identities := map[string]artifact.ID{}
	var unknown []string
	for _, input := range protocol.Inputs {
		if owners := located[input.Path]; len(owners) == 1 {
			identities[input.Path] = owners[0]
		} else {
			unknown = append(unknown, fmt.Sprintf("%s (%d recorded identities)", input.Path, len(owners)))
		}
	}
	if len(unknown) > 0 {
		return nil, fmt.Errorf("the store records no single identity of %s among the files of model %s, so their bytes cannot be verified before a trial",
			strings.Join(unknown, ", "), protocol.Model)
	}
	return identities, nil
}

// controlChanges says what of the protocol's machine and inputs differs now: the machine, an input gone or of another
// size, or an input whose bytes are not those of the identity the store records of it (identities, controlIdentities),
// a change of the same size included; empty where nothing does. It reads every input whole, outside any trial's
// timing and before its cache preparation. Where the protocol starts from dropped files, that preparation drops what
// the read left cached and the trial records what stayed resident after the drop, so a residue makes the start partly
// resident and keeps the trial apart (scorecard.JudgeRestorationControl): the read cannot change a dropped start that
// is compared. Where it starts resident, as a training proof's does, the read leaves every input resident, as each
// trial's own load leaves it for the next, so the first trial starts as the others do and the judge compares their
// recorded resident bytes, which must match.
func controlChanges(protocol runrecord.RestorationProtocol, identities map[string]artifact.ID) string {
	var changed []string
	switch machine, err := controlMachine(); {
	case err != nil:
		changed = append(changed, fmt.Sprintf("the machine, unread: %v", err))
	case machine != protocol.Machine:
		changed = append(changed, "the machine: its identity differs")
	}
	if len(protocol.Inputs) > 0 && protocol.Inputs[0].File.Valid() {
		live, err := viewFiles(protocol.Arguments[len(protocol.Arguments)-1])
		if err != nil {
			changed = append(changed, err.Error())
		} else if !slices.Equal(protocol.Inputs, live) {
			changed = append(changed, "the directory view's files differ from the frozen inputs")
		}
		return strings.Join(changed, "; ")
	}
	for _, input := range protocol.Inputs {
		info, err := os.Stat(input.Path)
		switch {
		case err != nil:
			changed = append(changed, fmt.Sprintf("%s (%v)", input.Path, err))
		case uint64(info.Size()) != input.Bytes:
			changed = append(changed, fmt.Sprintf("%s holds %d bytes, not %d", input.Path, info.Size(), input.Bytes))
		case !identities[input.Path].Valid():
			changed = append(changed, fmt.Sprintf("%s has no recorded identity to verify its bytes against", input.Path))
		default:
			want := identities[input.Path]
			if read, err := artifact.IdentifyFile(want.Kind(), input.Path); err != nil {
				changed = append(changed, fmt.Sprintf("%s, unread: %v", input.Path, err))
			} else if read != want {
				changed = append(changed, fmt.Sprintf("%s holds other bytes than the store records of it: %s, not %s", input.Path, read, want))
			}
		}
	}
	return strings.Join(changed, "; ")
}

// runControls runs, once each, the protocols frozen for keys, every key naming one, against the checkout's commit as
// candidate. It runs none, and makes no worktree, build or trial, unless the trunk approves every key of every one of
// them for its pin as the plan holds it since pinned and for exactly that protocol (controlAdmission): the protocol a
// key's alias binds now, so an approval of one frozen before it approves nothing. Nor does it run one a record of which
// stands for the candidate already (standingRecords), as a plan reuses it: a new run needs a recorded change. A key its
// calibration decides (runrecord.RestorationCalibration, calibrationDecides), none of its comparison frozen, or frozen
// before it, or frozen from it while it no longer stands, runs that calibration, control against control, its candidate
// the commit its control builds; it times no candidate and needs no approval. One a record of
// stands already (calibrationStanding) is not run again, adequate or not, and nor is one that no longer stands on the
// owner's answers it froze (calibrationAnswered) or was frozen on another machine (calibrationMoved): each says why, and
// the freeze that makes a new one. An inadequate calibration had run all its trials again, and the record they made stood for
// nothing, the earliest standing (SQA-833).
func runControls(ctx context.Context, output io.Writer, root string, roots dataroot.Roots, pinned string, keys []string) error {
	if len(keys) == 0 {
		return errors.New("-restoration-controls run takes -keys: the keys whose frozen protocols it runs")
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	candidate := strings.TrimSpace(string(head))
	reader, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	var protocols []runrecord.RestorationProtocol
	calibrations := map[artifact.ID]*runrecord.RestorationCalibration{}
	var stopped []string
	machine := sync.OnceValues(controlMachine)
	for _, key := range keys {
		protocol, found, err := runrecord.RestorationProtocolOf(ctx, reader, key)
		var calibration *runrecord.RestorationCalibration
		var calibrated *scorecard.CalibrationVerdict
		var superseded string
		if err == nil {
			calibration, calibrated, err = calibrationStanding(ctx, reader, key)
		}
		// A run knows the machine and not the commit a target's attempt set: its trials on another machine than the
		// calibration froze would each be refused (controlChanges).
		if err == nil && calibration != nil {
			superseded, err = calibrationSuperseded(ctx, root, machine, *calibration, calibration.Terms.Control)
		}
		if err == nil && calibrationDecides(calibration, protocol, found, superseded) {
			refreeze := fmt.Sprintf("-restoration-controls freeze -substitution-allowance %s -keys %s", substitutionCalibrated, key)
			if found {
				refreeze += fmt.Sprintf("; its comparison %s no longer decides it", protocol.ID)
			}
			switch {
			case superseded != "":
				stopped = append(stopped, fmt.Sprintf("%s: its calibration %s no longer stands on the answers and terms it froze: %s (%s)", key, calibration.ID, superseded, refreeze))
				continue
			case calibrated != nil && calibrated.Adequate:
				fmt.Fprintf(output, "restoration calibration %s for %s: not run: its record %s is adequate; freeze its comparison (%s)\n", calibration.ID, key, calibrated.Record, refreeze)
				continue
			case calibrated != nil:
				// Its terms run again would only pick among readings of the same code: a new calibration waits on the owner's
				// answers it froze moving, and is frozen anew from them (answeredDrafts).
				stopped = append(stopped, fmt.Sprintf("%s: its calibration %s has a record that stands, %s, and is no adequate calibration: %s; it runs again only once frozen anew from answers the owner moved (%s)",
					key, calibration.ID, calibrated.Record, strings.Join(calibrated.Why, "; "), refreeze))
				continue
			}
			protocol, found = calibration.Protocol(), true
			calibrations[calibration.ID] = calibration
		}
		if err == nil && !found {
			err = fmt.Errorf("no protocol or calibration is frozen for %s: -restoration-controls freeze -keys %s freezes it", key, key)
		}
		if err != nil {
			return errors.Join(err, reader.Close())
		}
		if !slices.ContainsFunc(protocols, func(held runrecord.RestorationProtocol) bool { return held.ID == protocol.ID }) {
			protocols = append(protocols, protocol)
		}
	}
	if len(stopped) > 0 {
		return errors.Join(fmt.Errorf("-restoration-controls run starts no calibration whose record stands or whose answers moved:\n  %s", strings.Join(stopped, "\n  ")),
			reader.Close())
	}
	// A calibration times no candidate, so it needs no approval to replace a pin: only the comparisons do.
	comparisons := slices.DeleteFunc(slices.Clone(protocols), func(protocol runrecord.RestorationProtocol) bool { return calibrations[protocol.ID] != nil })
	refused, err := refusedControls(ctx, root, pinned, reader, comparisons, candidate)
	if err != nil {
		return errors.Join(fmt.Errorf("-restoration-controls run starts no control of %s the plan has not approved on the trunk: %w", strings.Join(keys, ", "), err), reader.Close())
	}
	if len(refused) != 0 {
		return errors.Join(fmt.Errorf("-restoration-controls run starts no control the plan has not approved on the trunk, and none a record of stands: %s",
			strings.Join(refused, "; ")), reader.Close())
	}
	identities := map[artifact.ID]map[string]artifact.ID{}
	for _, protocol := range protocols {
		if identities[protocol.ID], err = controlIdentities(ctx, reader, protocol); err != nil {
			return errors.Join(fmt.Errorf("restoration control %s: %w", protocol.ID, err), reader.Close())
		}
	}
	if err := reader.Close(); err != nil {
		return err
	}
	for _, protocol := range protocols {
		// A calibration's candidate is the commit its control builds: both arms run the same code.
		runAgainst := candidate
		if calibrations[protocol.ID] != nil {
			runAgainst = protocol.Control
		}
		if err := runControl(ctx, output, root, roots, protocol, calibrations[protocol.ID], identities[protocol.ID], runAgainst); err != nil {
			return err
		}
	}
	return nil
}

// refusedControls says, for each of protocols that may not run against candidate, why: its approval (controlAdmission),
// or a record of it that stands for candidate already, as store holds them (standingRecords).
func refusedControls(ctx context.Context, root, pinned string, store artifact.Reader, protocols []runrecord.RestorationProtocol, candidate string) ([]string, error) {
	admits, err := controlAdmission(ctx, root, pinned)
	if err != nil {
		return nil, err
	}
	code := sync.OnceValues(func() (*codeReach, error) { return newCodeReach(ctx, root) })
	var refused []string
	for _, protocol := range protocols {
		if why := admits(protocol); why != "" {
			refused = append(refused, fmt.Sprintf("%s: %s", protocol.ID, why))
			continue
		}
		standing, _, err := standingRecords(ctx, store, code, protocol, candidate)
		if err != nil {
			return nil, err
		}
		if len(standing) != 0 {
			refused = append(refused, fmt.Sprintf("%s: its record %s stands for %.12s (%s), and a new run needs a recorded change: an input or the machine its trials found changed, "+
				"a protocol frozen anew, or a change that moves the code it builds", protocol.ID, standing[0].verdict.Record, candidate, standing[0].verdict.Outcome))
		}
	}
	return refused, nil
}

// controlArm is one arm's build: the worktree it was built in and its binary.
type controlArm struct {
	worktree, binary string
}

// controlJournal is what a run of a frozen protocol has done, kept in its folder until it publishes its record, so a
// run that ends before then resumes only what is missing (runControl): the record so far, its builds and the trials it
// completed in order; each arm's worktree and binary; and the trial claimed and not yet completed, none where none is.
type controlJournal struct {
	Record  runrecord.RestorationRecord                 `json:"record"`
	Arms    map[runrecord.RestorationArm]journaledBuild `json:"arms"`
	Pending *runrecord.RestorationClaim                 `json:"pending,omitempty"`
}

// journaledBuild is an arm's build as a journal keeps it: the worktree it was built in and its binary.
type journaledBuild struct {
	Worktree string `json:"worktree"`
	Binary   string `json:"binary"`
}

// runControl runs a frozen protocol once against candidate, in a folder of the data root's scratch of its own, named by
// the protocol and the candidate, and resumes the run the folder's journal (controlJournal) says ended early. Each arm's
// commit is checked out in a worktree there, never the checkout, and its package built by one builder under one
// environment; a resumed run reuses each build whose binary survives and builds again only one gone. Then every trial
// the record lacks runs in the frozen order (runTrial), each claimed in the store before its arm starts
// (runrecord.RestorationClaim), so every attempt of the arm's cell at its commit is set aside from the live scorecard
// from the moment it exists, and closed as it ends (scorecard.CloseControlClaim), its attempts set aside by name; a
// resumed run first closes the claim of the trial the run it resumes left unfinished, which then runs again. The journal
// is written as each claim opens and each trial completes. The record is published, with its verdict printed, once
// every trial ran, or as soon as a trial finds the machine or an input changed, its bytes read against identities
// (controlChanges), as no later trial can match the protocol; then the folder, its builds and its journal are removed. A run that ends before, cancelled or failing,
// publishes nothing and keeps its journal: a short record would stand for its keys, and the run resumes instead.
func runControl(ctx context.Context, output io.Writer, root string, roots dataroot.Roots, protocol runrecord.RestorationProtocol,
	calibration *runrecord.RestorationCalibration, identities map[string]artifact.ID, candidate string) (err error) {
	folder := filepath.Join(roots.Scratch(), "restoration", fmt.Sprintf("run-%.12s-%.12s", strings.TrimPrefix(protocol.ID.String(), "evidence:sha256:"), candidate))
	if err := os.MkdirAll(folder, 0o755); err != nil {
		return err
	}
	holder, err := processlock.Acquire(filepath.Join(folder, controlHolder), clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		return fmt.Errorf("restoration control %s: a run for %.12s is running already, holding %s", protocol.ID, candidate, folder)
	}
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, holder.Close()) }()
	journalPath := filepath.Join(folder, "journal.json")
	journal := controlJournal{Record: runrecord.RestorationRecord{Version: artifact.InitialDocumentVersion, Protocol: protocol.ID, Candidate: candidate}}
	resumed, err := jsonfile.DecodeKept(journalPath, &journal)
	switch {
	case err != nil:
		return err
	case resumed && (journal.Record.Protocol != protocol.ID || journal.Record.Candidate != candidate):
		return fmt.Errorf("the journal %s keeps a run of %s for %.12s, not of %s for %.12s", journalPath, journal.Record.Protocol, journal.Record.Candidate, protocol.ID, candidate)
	case resumed:
		fmt.Fprintf(output, "restoration control %s: resuming the run %s kept, %d trials done\n", protocol.ID, journalPath, len(journal.Record.Trials))
	}
	if journal.Pending != nil {
		pending, err := runrecord.NewRestorationClaim(*journal.Pending)
		if err != nil {
			return err
		}
		set, err := closeControlClaim(ctx, roots.Store, pending)
		if err != nil {
			return err
		}
		fmt.Fprintf(output, "restoration control %s: trial %d (%s) ended before it completed: its %d attempts set aside and its claim %s closed; it runs again\n",
			protocol.ID, pending.Sequence, pending.Arm, set, pending.ID)
		journal.Pending = nil
	}
	if err := clearOrphanedClaims(ctx, output, root, roots.Store, protocol, candidate, folder); err != nil {
		return err
	}
	var tools gosource.Binaries
	environment := []string{"TMPDIR=" + folder}
	arms := map[runrecord.RestorationArm]controlArm{}
	if journal.Arms == nil {
		journal.Arms = map[runrecord.RestorationArm]journaledBuild{}
	}
	for _, arm := range []runrecord.RestorationArm{runrecord.ArmControl, runrecord.ArmCandidate} {
		// A build is reused while its binary survives; one gone is built again, and one that cannot be read is the error.
		if kept := journal.Arms[arm]; kept.Binary != "" {
			_, statErr := os.Stat(kept.Binary)
			if statErr == nil {
				arms[arm] = controlArm{worktree: kept.Worktree, binary: kept.Binary}
				continue
			}
			if !errors.Is(statErr, fs.ErrNotExist) {
				return statErr
			}
		}
		commit := map[runrecord.RestorationArm]string{runrecord.ArmControl: protocol.Control, runrecord.ArmCandidate: candidate}[arm]
		clock := processmeasure.NewStopwatch()
		worktree, buildErr := os.MkdirTemp(folder, string(arm)+"-")
		var binary string
		if buildErr == nil {
			// An arm's checkout and build share the machine (quietmachine.Run): they wait for a timed measurement, and no
			// measurement starts beside them. Wan's rerun 363e5eb0 lost two trials to a go and a link beside them (SQA-830).
			buildErr = quietmachine.Run(ctx, fmt.Sprintf("restoration control %s: the %s arm's build", protocol.ID, arm), output, func() error {
				_, err := gitauthority.DetachedCheckout(ctx, root, worktree, commit)
				if err == nil {
					binary, err = tools.Binary(ctx, worktree, mergeEnvironment(os.Environ(), environment), protocol.Package)
				}
				return err
			})
		}
		setup, clockErr := clock.Elapsed()
		buildErr = errors.Join(buildErr, clockErr)
		build := runrecord.RestorationBuild{Arm: arm, Commit: commit, SetupNS: uint64(setup)}
		if buildErr != nil {
			build.Failure = buildErr.Error()
		}
		journal.Record.Builds = append(slices.DeleteFunc(journal.Record.Builds, func(held runrecord.RestorationBuild) bool { return held.Arm == arm }), build)
		arms[arm], journal.Arms[arm] = controlArm{worktree: worktree, binary: binary}, journaledBuild{Worktree: worktree, Binary: binary}
		fmt.Fprintf(output, "restoration control %s: the %s arm at %.12s set up in %s %s\n", protocol.ID, arm, commit, time.Duration(setup).Round(time.Millisecond),
			cmp.Or(build.Failure, "and built"))
	}
	if err := jsonfile.Write(journalPath, journal, 0o600); err != nil {
		return err
	}
	built := !slices.ContainsFunc(journal.Record.Builds, func(build runrecord.RestorationBuild) bool { return build.Failure != "" })
	ended := slices.ContainsFunc(journal.Record.Trials, func(trial runrecord.RestorationTrial) bool { return trial.Changed != "" })
	for index := len(journal.Record.Trials); built && !ended && index < 2*protocol.Trials; index++ {
		arm := runrecord.ArmControl
		if index%2 == 1 {
			arm = runrecord.ArmCandidate
		}
		after, err := storeSequence(roots.Store)
		if err != nil {
			return err
		}
		claim, err := openControlClaim(ctx, roots.Store, runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: protocol.ID, Arm: arm,
			Sequence: index + 1, Model: protocol.Model, Recipe: protocol.Recipe, Commit: map[runrecord.RestorationArm]string{runrecord.ArmControl: protocol.Control, runrecord.ArmCandidate: candidate}[arm],
			After: after})
		if err != nil {
			return err
		}
		journal.Pending = &claim
		if err := jsonfile.Write(journalPath, journal, 0o600); err != nil {
			return err
		}
		trial, _ := runTrial(ctx, output, roots, protocol, identities, arm, arms[arm], index+1)
		if ctx.Err() != nil {
			return fmt.Errorf("restoration control %s: trial %d ended unfinished, its claim %s open until the run resumes (%s): %w", protocol.ID, index+1, claim.ID, journalPath, ctx.Err())
		}
		if _, err := closeControlClaim(ctx, roots.Store, claim); err != nil {
			return err
		}
		journal.Record.Trials, journal.Pending = append(journal.Record.Trials, trial), nil
		if err := jsonfile.Write(journalPath, journal, 0o600); err != nil {
			return err
		}
		fmt.Fprintf(output, "restoration control %s: trial %d (%s): %s\n", protocol.ID, trial.Sequence, arm, trialSaid(trial))
		ended = trial.Changed != ""
	}
	if err := published(ctx, output, roots.Store, protocol, calibration, journal.Record); err != nil {
		return err
	}
	return errors.Join(os.Remove(journalPath), tools.Remove(), os.RemoveAll(folder), gitauthority.PruneWorktrees(context.WithoutCancel(ctx), root))
}

// controlHolder is the lock a run holds in its folder for as long as its process lives, which the operating system
// releases as the process ends however it ends: a run that finds a claim another run left takes it to prove that run
// gone (clearOrphanedClaims), where no age of a journal could.
const controlHolder = "restoration_run.lock"

// clearOrphanedClaims closes each claim open on a cell the run's arms measure, the protocol's cell at its control commit
// or at candidate, that another run left: one of another candidate, or of another protocol on the same cell, as a
// calibration and the comparisons of its cell's keys are. Such a claim would refuse every claim this run makes there.
// Its run is the one whose folder is named by the claim's protocol, and its process is proven gone where no run of that
// protocol holds its folder's lock (controlHolder), the journal that names the claim among them; then the claim is
// closed and the attempts it held set aside (scorecard.CloseControlClaim). The journal that names it is removed with its
// folder where its run is of this protocol, whose trials cannot resume under candidate; one of another protocol is kept
// without the claim, so its run resumes and runs that trial again, as a run that resumes its own unfinished trial does.
// A claim while a run of its protocol holds its lock refuses the run, naming that run's folder. folder is this run's own.
func clearOrphanedClaims(ctx context.Context, output io.Writer, root, storeRoot string, protocol runrecord.RestorationProtocol, candidate, folder string) error {
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return err
	}
	var open []runrecord.RestorationClaim
	for _, commit := range []string{protocol.Control, candidate} {
		claim, found, err := runrecord.OpenRestorationClaimOf(ctx, store, protocol.Model, protocol.Recipe, commit)
		if err != nil {
			return errors.Join(err, store.Close())
		}
		if found && !slices.ContainsFunc(open, func(held runrecord.RestorationClaim) bool { return held.ID == claim.ID }) {
			open = append(open, claim)
		}
	}
	if err := store.Close(); err != nil || len(open) == 0 {
		return err
	}
	var others []string
	for _, claim := range open {
		folders, err := filepath.Glob(filepath.Join(filepath.Dir(folder), fmt.Sprintf("run-%.12s-*", strings.TrimPrefix(claim.Protocol.String(), "evidence:sha256:"))))
		if err != nil {
			return err
		}
		for _, other := range folders {
			if other != folder && !slices.Contains(others, other) {
				others = append(others, other)
			}
		}
	}
	// owners are the journals that name an open claim, with the folder each is kept in.
	type owner struct {
		folder  string
		journal controlJournal
	}
	owners := map[artifact.ID]owner{}
	for _, other := range others {
		holder, err := processlock.Acquire(filepath.Join(other, controlHolder), clioptions.PrivateFileMode)
		if errors.Is(err, processlock.ErrBusy) {
			return fmt.Errorf("restoration control %s: the claim %s holds a cell this run measures, and the run whose folder is %s is running: it closes its claims as its trials end",
				protocol.ID, open[0].ID, other)
		}
		if err != nil {
			return err
		}
		var kept controlJournal
		_, readErr := jsonfile.DecodeKept(filepath.Join(other, "journal.json"), &kept)
		if err := errors.Join(readErr, holder.Close()); err != nil {
			return err
		}
		if kept.Pending != nil {
			pending, err := runrecord.NewRestorationClaim(*kept.Pending)
			if err != nil {
				return err
			}
			owners[pending.ID] = owner{folder: other, journal: kept}
		}
	}
	for _, claim := range open {
		set, err := closeControlClaim(ctx, storeRoot, claim)
		if err != nil {
			return err
		}
		said := "no journal names it"
		if named, found := owners[claim.ID]; found && claim.Protocol == protocol.ID {
			if err := errors.Join(os.RemoveAll(named.folder), gitauthority.PruneWorktrees(context.WithoutCancel(ctx), root)); err != nil {
				return err
			}
			said = "its journal " + named.folder + " removed, whose trials cannot resume under " + candidate[:min(len(candidate), 12)]
		} else if found {
			named.journal.Pending = nil
			if err := jsonfile.Write(filepath.Join(named.folder, "journal.json"), named.journal, 0o600); err != nil {
				return err
			}
			said = fmt.Sprintf("its journal %s kept, %d trials done, to run that trial again as its run of %s resumes", named.folder, len(named.journal.Record.Trials), claim.Protocol)
		}
		fmt.Fprintf(output, "restoration control %s: closed the claim %s on trial %d (%s) of a run whose process is gone, its %d attempts set aside, %s\n",
			protocol.ID, claim.ID, claim.Sequence, claim.Arm, set, said)
	}
	return nil
}

// published publishes what a run measured: a calibration's record where the run measured calibration
// (publishCalibration), a matched control's otherwise (publishControl).
func published(ctx context.Context, output io.Writer, storeRoot string, protocol runrecord.RestorationProtocol, calibration *runrecord.RestorationCalibration,
	record runrecord.RestorationRecord) error {
	if calibration == nil {
		return publishControl(ctx, output, storeRoot, protocol, record)
	}
	return publishCalibration(ctx, output, storeRoot, *calibration, record)
}

// openControlClaim claims a trial in the store at storeRoot, opened for the writing alone (runrecord.OpenRestorationClaim).
func openControlClaim(ctx context.Context, storeRoot string, claim runrecord.RestorationClaim) (runrecord.RestorationClaim, error) {
	store, err := overgodb.Open(storeRoot)
	if err != nil {
		return claim, err
	}
	claim, err = runrecord.OpenRestorationClaim(context.WithoutCancel(ctx), store, claim)
	return claim, errors.Join(err, store.Close())
}

// closeControlClaim closes a trial's claim in the store at storeRoot, opened for the writing alone, setting aside the
// attempts it held (scorecard.CloseControlClaim), and returns how many.
func closeControlClaim(ctx context.Context, storeRoot string, claim runrecord.RestorationClaim) (int, error) {
	store, err := overgodb.Open(storeRoot)
	if err != nil {
		return 0, err
	}
	set, err := scorecard.CloseControlClaim(context.WithoutCancel(ctx), store, claim)
	return set, errors.Join(err, store.Close())
}

// publishRecord publishes what a run measured in the store at storeRoot, opened for the writing alone, and reads the
// serving attempts its trials handed off (trialAttempts).
func publishRecord(ctx context.Context, storeRoot string, record runrecord.RestorationRecord) (runrecord.RestorationRecord, map[artifact.ID]runrecord.ServingObservation, error) {
	store, err := overgodb.Open(storeRoot)
	if err != nil {
		return record, nil, err
	}
	defer store.Close()
	record, err = runrecord.PublishRestorationRecord(context.WithoutCancel(ctx), store, record)
	if err != nil {
		return record, nil, err
	}
	attempts, err := trialAttempts(ctx, store, record)
	return record, attempts, err
}

// publishCalibration publishes what a run of calibration measured and prints its verdict (calibrationSaid).
func publishCalibration(ctx context.Context, output io.Writer, storeRoot string, calibration runrecord.RestorationCalibration, record runrecord.RestorationRecord) error {
	record, attempts, err := publishRecord(ctx, storeRoot, record)
	if err != nil {
		return err
	}
	calibrationSaid(output, calibration, scorecard.JudgeRestorationCalibration(calibration, record, attempts))
	return nil
}

// publishControl publishes what a run of protocol measured and prints its verdict.
func publishControl(ctx context.Context, output io.Writer, storeRoot string, protocol runrecord.RestorationProtocol, record runrecord.RestorationRecord) error {
	record, attempts, err := publishRecord(ctx, storeRoot, record)
	if err != nil {
		return err
	}
	verdict := scorecard.JudgeRestorationControl(protocol, record, attempts)
	fmt.Fprintf(output, "restoration control %s: published %s: %s\n", protocol.ID, record.ID, verdict.Outcome)
	for _, comparison := range verdict.Comparisons {
		fmt.Fprintf(output, "  %s, target %g %s\n", comparison, comparison.Target, comparison.Reading.Unit())
	}
	for _, cost := range verdict.Costs {
		fmt.Fprintf(output, "  %s: control %.6g, candidate %.6g, allowed %.6g above the control, held %t\n", cost.Cost, cost.Control, cost.Candidate, cost.Allowance, cost.Held)
	}
	for _, trial := range verdict.Trials {
		fmt.Fprintf(output, "  trial %d (%s): wall %s, processor %s, peak host %d bytes, compared %t%s\n", trial.Sequence, trial.Arm, time.Duration(trial.WallNS),
			time.Duration(trial.ProcessorNS), trial.PeakHostBytes, trial.Compared, cmp.Or(map[bool]string{true: ", failed: " + trial.Failure}[trial.Failure != ""],
				map[bool]string{true: ", kept apart: " + trial.Apart}[trial.Apart != ""]))
	}
	for _, why := range slices.Concat(verdict.Rejected, verdict.Short) {
		fmt.Fprintf(output, "  %s\n", why)
	}
	return nil
}

// calibrationSaid prints what a calibration's record shows (scorecard.CalibrationVerdict): whether it is adequate, its
// noise, its paired loss and that loss's bound against the cap, the trials an arm a loss of the cap needs against those
// it froze, the margin a comparison applies once, and why it is not adequate, where it is not.
func calibrationSaid(output io.Writer, calibration runrecord.RestorationCalibration, verdict scorecard.CalibrationVerdict) {
	adequate := "adequate"
	if !verdict.Adequate {
		adequate = "not adequate"
	}
	fmt.Fprintf(output, "restoration calibration %s: record %s: %s\n", calibration.ID, verdict.Record, adequate)
	fmt.Fprintf(output, "  noise %.6g ms; second arm's loss %.6g ms (deviation %.6g, upper bound %.6g at confidence %g) against a cap of %g ms; %d trials an arm needed at power %g, %d frozen; margin %.6g ms\n",
		verdict.Noise, verdict.Estimate.Loss, verdict.Estimate.Deviation, verdict.Bound.Upper, calibration.Confidence, calibration.Cap, verdict.Needed, calibration.Power,
		calibration.Terms.Trials, verdict.Margin)
	for _, why := range verdict.Why {
		fmt.Fprintf(output, "  %s\n", why)
	}
}

// runTrial runs one trial of arm in one turn of the machine (landing.Measuring), held from before anything the trial
// reads of the machine until its binary ends: it checks the frozen machine and inputs, each input's bytes against its
// recorded identity (controlChanges), and runs nothing where either changed; it brings the inputs to the start the
// protocol froze, dropped or read whole into the page cache, and records their bytes and resident bytes and how long
// that took; a training proof reads the store's head; then it runs the arm's binary with the protocol's arguments in
// the arm's worktree, as a timed cell runs, under the data root of the store, the handoff of its attempts
// (servingattempt.OutputEnvironment), or of a training proof's verification whose run depends on them
// (provenAttempts), the mark that its load's files are dropped already (servingattempt.LoadDroppedEnvironment) and the
// mark that the measurement holds the quiet machine; and it records the process's wall, user and system time and peak
// resident memory, the work seen beside it, the first attempt it handed off, and why it failed, where it did. It
// returns the trial and every attempt the arm handed off. A trial whose turn never came reads nothing of its inputs
// and records why. The checks and the start had been taken before the turn, and a landing's lanes that took the
// machine between two trials evicted a resident start or brought a dropped one back unseen: TabFM's trials waited up to
// 2 min 10 s after 6.56 GB were read in (SQA-828).
func runTrial(ctx context.Context, output io.Writer, roots dataroot.Roots, protocol runrecord.RestorationProtocol, identities map[string]artifact.ID,
	arm runrecord.RestorationArm, built controlArm, sequence int) (runrecord.RestorationTrial, []artifact.ID) {
	trial := runrecord.RestorationTrial{Sequence: sequence, Arm: arm}
	handoff := filepath.Join(filepath.Dir(built.worktree), fmt.Sprintf("attempts-%d.json", sequence))
	environment := []string{dataroot.Env + "=" + filepath.Dir(roots.Store), servingattempt.OutputEnvironment + "=" + handoff, quietmachine.HeldEnvironment + "=" + quietmachine.HeldExclusive}
	if protocol.Start == runrecord.LoadStartDropped {
		environment = append(environment, servingattempt.LoadDroppedEnvironment+"=1")
	}
	// A training proof hands off its verification, whose run depends on its session's attempts (provenAttempts).
	training := protocol.Task == recipe.TaskTraining
	if training {
		environment = append(environment, trainingworkflow.VerificationOutputEnvironment+"="+handoff)
	}
	var before uint64
	var said bytes.Buffer
	var receipt processcontrol.Receipt
	ran := false
	reading, err := landing.Measuring(ctx, output, func() error {
		if trial.Changed = controlChanges(protocol, identities); trial.Changed != "" {
			return nil
		}
		if trial.Failure = prepareStart(protocol, &trial); trial.Failure != "" {
			return nil
		}
		if training {
			head, err := storeSequence(roots.Store)
			if err != nil {
				trial.Failure = err.Error()
				return nil
			}
			before = head
		}
		ran = true
		var runErr error
		receipt, runErr = processcontrol.Run(ctx, processcontrol.Command{Path: built.binary, Args: protocol.Arguments, Dir: built.worktree,
			Env: mergeEnvironment(os.Environ(), environment), Stderr: &said})
		return runErr
	})
	if !ran {
		if err != nil && trial.Changed == "" && trial.Failure == "" {
			trial.Failure = err.Error()
		}
		return trial, nil
	}
	trial.Competing = reading.Competing
	trial.WallNS, trial.UserNS, trial.SystemNS, trial.PeakHostBytes = uint64(max(receipt.WallNS, 0)), uint64(max(receipt.UserNS, 0)), uint64(max(receipt.SystemNS, 0)), receipt.PeakResidentBytes
	attempts, readErr := servingattempt.ReadHandoff(handoff)
	if training {
		attempts, readErr = trainingAttempts(ctx, roots.Store, protocol.Recipe, handoff, before)
	}
	if readErr == nil && len(attempts) > 0 {
		trial.Attempt = attempts[0]
		if protocol.Task == recipe.TaskInference {
			trial.Requests = attempts[1:]
		}
	} else if err == nil && receipt.ExitCode == 0 {
		err = fmt.Errorf("the arm handed off no serving attempt: %v", readErr)
	}
	if err == nil && receipt.ExitCode != 0 {
		lines := strings.Split(strings.TrimSpace(said.String()), "\n")
		err = fmt.Errorf("exit %d: %s", receipt.ExitCode, lines[len(lines)-1])
	}
	if err != nil {
		trial.Failure = err.Error()
	}
	return trial, attempts
}

// prepareStart brings the protocol's inputs to the start it froze, in the trial's turn of the machine (runTrial):
// dropped, or read whole into the page cache, where the count after says whether every page is resident; one memory
// pressure left short begins from another start, and the judge keeps it apart (scorecard's Apart). It records the
// inputs' bytes, their resident bytes and how long the preparation took on trial, and says why it failed, where it did.
// The previous trial's load and the identity read had warmed a resident start by chance, and TabFM's first trial began
// with 5.74 of its 6.56 GB resident.
func prepareStart(protocol runrecord.RestorationProtocol, trial *runrecord.RestorationTrial) string {
	clock := processmeasure.NewStopwatch()
	for _, input := range protocol.Inputs {
		read := processmeasure.DropFromPageCache
		if protocol.Start == runrecord.LoadStartResident {
			read = processmeasure.ReadIntoPageCache
		}
		size, resident, err := read(input.Path)
		if err != nil {
			return fmt.Sprintf("reading the page cache of %s: %v", input.Path, err)
		}
		trial.Cache.FileBytes, trial.Cache.ResidentBytes = trial.Cache.FileBytes+size, trial.Cache.ResidentBytes+resident
	}
	setup, _ := clock.Elapsed()
	trial.SetupNS = uint64(setup)
	return ""
}

// storeSequence is the head sequence of the store at storeRoot, read-only: what a training trial's handoff must follow.
func storeSequence(storeRoot string) (uint64, error) {
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return 0, err
	}
	_, sequence := store.Head()
	return sequence, store.Close()
}

// trainingAttempts are the attempts of the training proof a trial ran, read-only from the store at storeRoot
// (provenAttempts).
func trainingAttempts(ctx context.Context, storeRoot string, recipeID artifact.ID, handoff string, before uint64) ([]artifact.ID, error) {
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return nil, err
	}
	attempts, _, err := provenAttempts(ctx, store, recipeID, handoff, before)
	return attempts, errors.Join(err, store.Close())
}

// trialSaid says a trial in a line: what changed, or its start, wall and failure.
func trialSaid(trial runrecord.RestorationTrial) string {
	if trial.Changed != "" {
		return "the frozen inputs changed: " + trial.Changed
	}
	said := fmt.Sprintf("%s start (%d of %d bytes resident), wall %s", cmp.Or(string(trial.Cache.Start()), "unknown"), trial.Cache.ResidentBytes, trial.Cache.FileBytes,
		time.Duration(trial.WallNS).Round(time.Millisecond))
	if len(trial.Competing) > 0 {
		said += ", beside " + strings.Join(trial.Competing, ", ")
	}
	if trial.Failure != "" {
		said += ", failed: " + trial.Failure
	}
	return said
}
