package pilot

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

const (
	// ResearchPremiseMediaType identifies research premise documents.
	ResearchPremiseMediaType = "application/vnd.overgo.research-premise+json"
	// ResearchPremiseSchema identifies the research premise contract.
	ResearchPremiseSchema = "overgo/research-premise/v1"
	// ResearchAdmissionMediaType identifies research admission documents.
	ResearchAdmissionMediaType = "application/vnd.overgo.research-admission+json"
	// ResearchAdmissionSchema identifies the research admission contract.
	ResearchAdmissionSchema = "overgo/research-admission/v1"
	// researchPremiseAliasRoot scopes the premise last measured for each arm.
	researchPremiseAliasRoot = "research/premise/"
	// researchAdmissionAliasRoot scopes the verdict of each arm's last screening.
	researchAdmissionAliasRoot = "research/admission/"
)

// The kinds of premise an arm may rest on.
const (
	// PremiseGap is a gap between what the arm's parent could do (the reference) and what it does (the contrast).
	PremiseGap = "gap"
	// PremiseControl is a control that tells a matched reading (the reference) from its shuffled one (the contrast).
	PremiseControl = "control"
)

// ResearchOutcome is what a screening says of an arm.
type ResearchOutcome string

const (
	// ResearchAdmitted is an arm whose premise is bound and holds: it may launch.
	ResearchAdmitted ResearchOutcome = "admitted"
	// ResearchPending is an arm an input of which is missing, stale, confounded or sealed: nothing is said of its
	// premise, and it waits for the input its reason names.
	ResearchPending ResearchOutcome = "pending"
	// ResearchDenied is an arm whose premise was read and failed: it is retired without credit until what its
	// declaration asks for re-entry is measured.
	ResearchDenied ResearchOutcome = "denied"
)

// Why an arm is not admitted: the five defects of its inputs, which leave it pending, and the failed premise, which
// denies it.
const (
	// ReasonMissing is an input the store does not hold: the premise, the parent or a record a reading was scored from.
	ReasonMissing = "missing"
	// ReasonStale is a premise measured again since, or measured on another parent or other inputs than the arm declares.
	ReasonStale = "stale"
	// ReasonConfounded is a contrast whose readings differ in more than the one thing, or read a family candidates fit on.
	ReasonConfounded = "confounded"
	// ReasonSealed is a contrast that reads a family outside the development view, or one whose view is not shown.
	ReasonSealed = "sealed"
	// ReasonUnreplayed is a reading whose record does not yield it: the record is no evaluation, ran something else, or
	// answered a case otherwise than the reading scores it.
	ReasonUnreplayed = "unreplayed"
	// ReasonFailedPremise is a premise read and not beyond chance, which denies the arm.
	ReasonFailedPremise = "failed-premise"
)

// ResearchScore is one development input's score under one arm of a premise's contrast, one where the reading's record
// answered Case, the case that asked it, right and zero where wrong, and the family the input belongs to, whose digest
// places it in a view (dataset.FamilyView). Input is the identity of the case the reference asks it by (ResearchInput);
// the contrast may ask it by another case, as the same question without its passage is.
type ResearchScore struct {
	Input  artifact.ID `json:"input"`
	Case   string      `json:"case"`
	Family string      `json:"family"`
	Score  float64     `json:"score"`
}

// ResearchInput is the identity of the development input an evaluation suite asks by the case named: what an arm
// declares, what a premise's reference is scored on and what a launched manifest's suites ask are compared by it.
func ResearchInput(name string) (artifact.ID, error) {
	if !runrecord.SingleLine(name) {
		return artifact.ID{}, fmt.Errorf("evaluation: a research input's case is named in one line, not %q", name)
	}
	return artifact.JSONID(artifact.KindEvidence, struct {
		Case string `json:"case"`
	}{name})
}

// ResearchReading is one arm of a premise's contrast: what ran (the parent, at a build, in an environment), the stored
// evaluation record its scores are replayed from (replayed), and the score of each input.
type ResearchReading struct {
	Name        string          `json:"name"`
	Parent      artifact.ID     `json:"parent"`
	Build       string          `json:"build"`
	Environment artifact.ID     `json:"environment"`
	Evidence    artifact.ID     `json:"evidence"`
	Scores      []ResearchScore `json:"scores"`
}

// ResearchPremise is the measurement an arm rests on: one measure read on the same development inputs under two
// readings that differ in the one thing Difference names. It holds what was measured, not what it shows: a screening
// replays the contrast from the scores (ScreenResearch), so a premise that is confounded, sealed or fails is stored
// like one that holds and is told apart there.
type ResearchPremise struct {
	Version    uint16          `json:"version"`
	Arm        string          `json:"arm"`
	Kind       string          `json:"kind"`
	Measure    string          `json:"measure"`
	Difference string          `json:"difference"`
	Reference  ResearchReading `json:"reference"`
	Contrast   ResearchReading `json:"contrast"`
	ID         artifact.ID     `json:"-"`
}

// ResearchBound is one protected bound of an arm: a measure its change may not move past Limit, above it where AtMost
// and below it otherwise.
type ResearchBound struct {
	Measure string  `json:"measure"`
	Limit   float64 `json:"limit"`
	AtMost  bool    `json:"at_most,omitzero"`
}

// ResearchArm declares one forward-only experiment before it may take the card: the premise it rests on, none while
// it is not measured, the parent its change starts from, the development inputs it may read, none while no panel is
// admitted for it and no premise measured, the most device time it
// may spend, what it may change, the bounds its change must keep, and what would have to be measured for it to be
// asked again once its premise has failed.
type ResearchArm struct {
	Name        string          `json:"name"`
	Premise     artifact.ID     `json:"premise,omitzero"`
	Parent      artifact.ID     `json:"parent"`
	Development []artifact.ID   `json:"development"`
	Cap         time.Duration   `json:"cap"`
	Scope       []string        `json:"scope"`
	Protected   []ResearchBound `json:"protected"`
	Reentry     string          `json:"reentry"`
}

// ResearchAdmission is a screening's verdict on an arm, with the arm exactly as it was declared: its outcome, the
// reason it is not admitted, the verdict in words, and the premise's contrast as the screening replayed it, the
// inputs the reference scored higher on (Wins) and lower on (Losses), those it tied, the families they fall in and
// the grouped tail of a gain that size (evaluation.GroupedPresetVerdict). A denied or pending arm earns no credit:
// nothing of its experiment ran.
type ResearchAdmission struct {
	Version  uint16          `json:"version"`
	Arm      ResearchArm     `json:"arm"`
	Outcome  ResearchOutcome `json:"outcome"`
	Reason   string          `json:"reason,omitzero"`
	Says     string          `json:"says"`
	Wins     uint64          `json:"wins,omitzero"`
	Losses   uint64          `json:"losses,omitzero"`
	Ties     uint64          `json:"ties,omitzero"`
	Families int             `json:"families,omitzero"`
	Tail     float64         `json:"tail,omitzero"`
	ID       artifact.ID     `json:"-"`
}

// ResearchLaunch is what an admitted arm launches with: its admission and the arm's bindings exactly as admitted.
type ResearchLaunch struct {
	Admission artifact.ID
	Arm       ResearchArm
}

// ResearchRun is what a launch is about to run, read from the manifest it runs and never from its admission: the parent
// the manifest opens, the build it runs at, the inputs its suites ask, what it says it changes, the bounds it says it
// keeps, and the limit that ends it.
type ResearchRun struct {
	Parent      artifact.ID
	Build       string
	Development []artifact.ID
	Scope       []string
	Protected   []ResearchBound
	Budget      time.Duration
}

// departs says how the run is not the one arm was admitted for on a premise measured at build, nothing where it is:
// each input, scope and bound the arm declared and no other, whatever their order.
func (run ResearchRun) departs(arm ResearchArm, build string) string {
	inputs, scopes := slices.Clone(run.Development), slices.Clone(run.Scope)
	slices.SortFunc(inputs, artifact.CompareID)
	slices.Sort(scopes)
	byMeasure := func(left, right ResearchBound) int { return strings.Compare(left.Measure, right.Measure) }
	switch {
	case run.Parent != arm.Parent:
		return fmt.Sprintf("it runs parent %s, and the arm declares %s", run.Parent, arm.Parent)
	case run.Build != build:
		return fmt.Sprintf("it runs at build %s, and the premise was measured at %s", run.Build, build)
	case !slices.Equal(inputs, slices.SortedFunc(slices.Values(arm.Development), artifact.CompareID)):
		return fmt.Sprintf("its suites ask %d inputs, which are not the %d the arm declares", len(inputs), len(arm.Development))
	case !slices.Equal(scopes, slices.Sorted(slices.Values(arm.Scope))):
		return fmt.Sprintf("it changes %q, and the arm declares %q", run.Scope, arm.Scope)
	case !slices.Equal(slices.SortedFunc(slices.Values(run.Protected), byMeasure), slices.SortedFunc(slices.Values(arm.Protected), byMeasure)):
		return fmt.Sprintf("it keeps the bounds %+v, and the arm declares %+v", run.Protected, arm.Protected)
	case run.Budget <= 0 || run.Budget > arm.Cap:
		return fmt.Sprintf("it runs under a limit of %s, and the arm's cost ceiling is %s", run.Budget, arm.Cap)
	}
	return ""
}

// ErrResearchRefused says an arm may not launch: it is not admitted, or what admitted it no longer stands.
var ErrResearchRefused = errors.New("evaluation: the research arm is not admitted: screen it with go run ./cmd/evaluate -admit-research <declaration.json> and launch its admission with -research <admission id>")

var researchPremiseCodec = sync.OnceValue(func() artifact.DocumentCodec[ResearchPremise] {
	return artifact.JSONDocumentCodec(
		"research premise", artifact.KindEvidence, ResearchPremiseMediaType, ResearchPremiseSchema,
		func(value *ResearchPremise) error {
			if value == nil || value.Version != artifact.InitialDocumentVersion || !researchArmNamed(value.Arm) ||
				value.Kind != PremiseGap && value.Kind != PremiseControl || !runrecord.SingleLine(value.Measure) || !runrecord.SingleLine(value.Difference) {
				return errors.New("evaluation: invalid research premise")
			}
			for _, reading := range []ResearchReading{value.Reference, value.Contrast} {
				if !runrecord.SingleLine(reading.Name) || len(reading.Scores) == 0 {
					return errors.New("evaluation: a research premise reads its inputs under two named readings")
				}
				for _, score := range reading.Scores {
					if !score.Input.Valid() || !runrecord.SingleLine(score.Case) || score.Score != 0 && score.Score != 1 {
						return errors.New("evaluation: a research premise scores identified inputs, by the case that asked each, as answered right or wrong")
					}
				}
			}
			return nil
		},
		func(value ResearchPremise) artifact.ID { return value.ID },
		func(value *ResearchPremise, id artifact.ID) { value.ID = id },
	)
})

var researchAdmissionCodec = sync.OnceValue(func() artifact.DocumentCodec[ResearchAdmission] {
	return artifact.JSONDocumentCodec(
		"research admission", artifact.KindEvidence, ResearchAdmissionMediaType, ResearchAdmissionSchema,
		func(value *ResearchAdmission) error {
			if value == nil || value.Version != artifact.InitialDocumentVersion || !runrecord.SingleLine(value.Says) {
				return errors.New("evaluation: invalid research admission")
			}
			if err := value.Arm.check(); err != nil {
				return err
			}
			reasons := map[ResearchOutcome][]string{
				ResearchAdmitted: {""},
				ResearchPending:  {ReasonMissing, ReasonStale, ReasonConfounded, ReasonSealed, ReasonUnreplayed},
				ResearchDenied:   {ReasonFailedPremise},
			}
			if !slices.Contains(reasons[value.Outcome], value.Reason) {
				return fmt.Errorf("evaluation: a research admission is %s for no reason %q", value.Outcome, value.Reason)
			}
			return nil
		},
		func(value ResearchAdmission) artifact.ID { return value.ID },
		func(value *ResearchAdmission, id artifact.ID) { value.ID = id },
	)
})

// researchArmNamed says name can scope an arm's records: one word of a store name.
func researchArmNamed(name string) bool {
	return runrecord.SingleLine(name) && !strings.ContainsAny(name, "/ \t")
}

// check refuses a declaration that leaves a binding out: an arm that names no parent, no development input beside the
// premise it names, no ceiling, no scope, no protected bound or no condition of re-entry is not screened at all.
func (arm ResearchArm) check() error {
	refuse := func(format string, args ...any) error {
		return fmt.Errorf("evaluation: research arm %q %s", arm.Name, fmt.Sprintf(format, args...))
	}
	switch {
	case !researchArmNamed(arm.Name):
		return refuse("is not named in one word")
	case arm.Parent.Kind() != artifact.KindRecipe && arm.Parent.Kind() != artifact.KindModel:
		return refuse("names no parent recipe or model")
	case len(arm.Development) == 0 && arm.Premise.Valid():
		return refuse("declares no development input")
	case arm.Cap <= 0:
		return refuse("declares no cost ceiling")
	case len(arm.Scope) == 0:
		return refuse("declares no scope")
	case len(arm.Protected) == 0:
		return refuse("declares no protected bound")
	case !runrecord.SingleLine(arm.Reentry):
		return refuse("declares no condition of re-entry")
	}
	inputs := map[artifact.ID]bool{}
	for _, input := range arm.Development {
		if !input.Valid() || inputs[input] {
			return refuse("declares the development input %s twice or as no identity", input)
		}
		inputs[input] = true
	}
	scopes := map[string]bool{}
	for _, scope := range arm.Scope {
		if !runrecord.SingleLine(scope) || scopes[scope] {
			return refuse("declares the scope %q twice or as no name", scope)
		}
		scopes[scope] = true
	}
	measures := map[string]bool{}
	for _, bound := range arm.Protected {
		if !runrecord.SingleLine(bound.Measure) || measures[bound.Measure] || math.IsNaN(bound.Limit) || math.IsInf(bound.Limit, 0) {
			return refuse("declares the protected bound %q twice, unnamed or without a limit", bound.Measure)
		}
		measures[bound.Measure] = true
	}
	return nil
}

// PublishResearchPremise stores premise as the one last measured for its arm and returns it identified. A premise
// measured again takes the earlier one's place under the arm's name, so an admission that rests on the earlier one is
// stale from then on.
func PublishResearchPremise(ctx context.Context, store artifact.Repository, premise ResearchPremise) (ResearchPremise, error) {
	identified, err := researchPremiseCodec().NewInitial(premise)
	if err != nil {
		return ResearchPremise{}, err
	}
	alias := researchPremiseAliasRoot + identified.Arm
	previous, _, err := store.ResolveAlias(ctx, alias)
	if err != nil {
		return ResearchPremise{}, err
	}
	if previous == identified.ID {
		return identified, nil
	}
	batch, err := researchPremiseCodec().Batch(alias+"/"+identified.ID.String(), identified, nil,
		[]artifact.AliasBinding{artifact.AliasMove(alias, identified.ID, previous)})
	if err != nil {
		return ResearchPremise{}, err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return ResearchPremise{}, err
	}
	return identified, nil
}

// ScreenResearch reads arm against the store on the host and records the verdict as the arm's last screening
// (readResearch). It runs no model and takes no card: an arm is admitted, left pending or denied by what the store
// already holds. A declaration that leaves a binding out is refused with nothing recorded.
func ScreenResearch(ctx context.Context, store *overgodb.Store, arm ResearchArm) (ResearchAdmission, error) {
	admission, premise, err := readResearch(ctx, store, arm)
	if err != nil {
		return ResearchAdmission{}, err
	}
	alias := researchAdmissionAliasRoot + arm.Name
	previous, _, err := store.ResolveAlias(ctx, alias)
	if err != nil {
		return ResearchAdmission{}, err
	}
	if previous == admission.ID {
		return admission, nil
	}
	var lineage []artifact.Lineage
	if premise.ID.Valid() {
		lineage = []artifact.Lineage{{Child: admission.ID, Parent: premise.ID, Relation: artifact.RelationDependsOn}}
	}
	batch, err := researchAdmissionCodec().Batch(alias+"/"+admission.ID.String(), admission, lineage,
		[]artifact.AliasBinding{artifact.AliasMove(alias, admission.ID, previous)})
	if err != nil {
		return ResearchAdmission{}, err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return ResearchAdmission{}, err
	}
	return admission, nil
}

// LaunchResearch runs an admitted arm's device work, run, with the bindings it was admitted with, and runs nothing
// otherwise. The admission is checked again at the launch, every launch of the arm, its frozen finalists' among them:
// it is the arm's last screening, the store still gives the same verdict on the same declaration, to the byte, the
// verdict admits, and planned, what the launch is about to run, is what it admits (ResearchRun.departs). A premise
// measured again, an input gone, a declaration screened again since or a manifest that runs anything else refuses the
// launch with ErrResearchRefused before run is called, so a refused arm makes no device call.
func LaunchResearch(ctx context.Context, store *overgodb.Store, id artifact.ID, planned ResearchRun, run func(context.Context, ResearchLaunch) error) error {
	admission, found, err := researchAdmissionCodec().Read(ctx, store, id)
	if err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("%w: the store holds no admission %s", ErrResearchRefused, id)
	}
	last, _, err := store.ResolveAlias(ctx, researchAdmissionAliasRoot+admission.Arm.Name)
	if err != nil {
		return err
	}
	if last != id {
		return fmt.Errorf("%w: %s was screened again since admission %s, as %s", ErrResearchRefused, admission.Arm.Name, id, last)
	}
	now, premise, err := readResearch(ctx, store, admission.Arm)
	if err != nil {
		return err
	}
	if now.ID != id {
		return fmt.Errorf("%w: %s no longer stands as admission %s has it: %s", ErrResearchRefused, admission.Arm.Name, id, now.Says)
	}
	if admission.Outcome != ResearchAdmitted {
		return fmt.Errorf("%w: %s", ErrResearchRefused, admission.Says)
	}
	if departs := planned.departs(admission.Arm, premise.Reference.Build); departs != "" {
		return fmt.Errorf("%w: the run is not the one %s was admitted for: %s", ErrResearchRefused, admission.Arm.Name, departs)
	}
	return run(ctx, ResearchLaunch{Admission: id, Arm: admission.Arm})
}

// replayed says how reading is not what its record holds, nothing where the record yields it: the record is an evaluation
// of the reading's parent, whose run succeeded at the reading's build in its environment, and answered each case the
// reading scores right or wrong as it is scored (evaluation.CaseOutcomes). A record that cannot be read yields nothing.
func (reading ResearchReading) replayed(ctx context.Context, store *overgodb.Store) (string, error) {
	record, err := runrecord.RequireEvaluation(ctx, store, reading.Evidence)
	if err != nil {
		return fmt.Sprintf("its record %s is read as no evaluation: %v", reading.Evidence, err), ctx.Err()
	}
	ran, err := runrecord.RequireRun(ctx, store, record.Run)
	if err != nil {
		return fmt.Sprintf("the run of its record %s is not read: %v", reading.Evidence, err), ctx.Err()
	}
	switch {
	case ran.Outcome != runrecord.OutcomeSucceeded:
		return fmt.Sprintf("the run of its record %s %s", reading.Evidence, ran.Outcome), nil
	case record.Recipe != reading.Parent:
		return fmt.Sprintf("its record %s evaluated %s, not %s", reading.Evidence, record.Recipe, reading.Parent), nil
	case ran.CodeCommit != reading.Build:
		return fmt.Sprintf("its record %s ran at build %s, not %s", reading.Evidence, ran.CodeCommit, reading.Build), nil
	case ran.Environment != reading.Environment:
		return fmt.Sprintf("its record %s ran in environment %s, not %s", reading.Evidence, ran.Environment, reading.Environment), nil
	}
	outcomes, err := evaluation.CaseOutcomes(ctx, store, reading.Evidence)
	if err != nil {
		return fmt.Sprintf("the answers of its record %s are not read: %v", reading.Evidence, err), ctx.Err()
	}
	asked := map[string]bool{}
	for _, score := range reading.Scores {
		right, answered := outcomes[score.Case]
		switch {
		case !answered:
			return fmt.Sprintf("its record %s answered no case %s", reading.Evidence, score.Case), nil
		case asked[score.Case]:
			return fmt.Sprintf("it scores two inputs by the one case %s", score.Case), nil
		case right != (score.Score == 1):
			return fmt.Sprintf("its record %s answered %s right: %t, and it is scored %g", reading.Evidence, score.Case, right, score.Score), nil
		}
		asked[score.Case] = true
	}
	return "", nil
}

// readResearch is the verdict on arm as the store stands, identified and unwritten, with the premise it read, none
// where it read none. In order: an input that is missing (the parent, the premise or the record a reading was scored
// from) or stale (the premise measured again since) leaves the arm pending; so does a contrast that is confounded
// (its readings ran different parents, builds or environments, or scored different inputs), one measured on another
// parent or other inputs than the arm declares, one that reads a family outside the development view, the sealed
// comparison and audit families among them, and one a reading's record does not yield (ResearchReading.replayed). Only
// a premise that passes all of these is read: the arm is admitted where the reference scores higher than the contrast
// beyond chance, its families flipped together, and denied where it does not.
func readResearch(ctx context.Context, store *overgodb.Store, arm ResearchArm) (ResearchAdmission, ResearchPremise, error) {
	if err := arm.check(); err != nil {
		return ResearchAdmission{}, ResearchPremise{}, err
	}
	var read ResearchPremise
	verdict := func(admission ResearchAdmission) (ResearchAdmission, ResearchPremise, error) {
		admission.Version, admission.Arm = artifact.InitialDocumentVersion, arm
		identified, err := researchAdmissionCodec().NewInitial(admission)
		return identified, read, err
	}
	pending := func(reason, format string, args ...any) (ResearchAdmission, ResearchPremise, error) {
		return verdict(ResearchAdmission{Outcome: ResearchPending, Reason: reason,
			Says: fmt.Sprintf("pending, an input %s: ", reason) + fmt.Sprintf(format, args...)})
	}
	held := func(id artifact.ID) (bool, error) {
		_, found, err := store.Artifact(ctx, id)
		return found, err
	}
	if found, err := held(arm.Parent); err != nil {
		return ResearchAdmission{}, ResearchPremise{}, err
	} else if !found {
		return pending(ReasonMissing, "the store holds no parent %s", arm.Parent)
	}
	if len(arm.Development) == 0 {
		return pending(ReasonMissing, "no development input is admitted for %s, so no premise is measured for it", arm.Name)
	}
	if !arm.Premise.Valid() {
		return pending(ReasonMissing, "no premise is measured for %s", arm.Name)
	}
	premise, found, err := researchPremiseCodec().Read(ctx, store, arm.Premise)
	if err != nil {
		return ResearchAdmission{}, ResearchPremise{}, err
	}
	if !found {
		return pending(ReasonMissing, "the store holds no premise %s", arm.Premise)
	}
	read = premise
	last, measured, err := store.ResolveAlias(ctx, researchPremiseAliasRoot+arm.Name)
	if err != nil {
		return ResearchAdmission{}, ResearchPremise{}, err
	}
	if !measured {
		return pending(ReasonMissing, "premise %s was measured for %s, and none for %s", premise.ID, premise.Arm, arm.Name)
	}
	if last != premise.ID {
		return pending(ReasonStale, "premise %s is not the one last measured for %s, which is %s", premise.ID, arm.Name, last)
	}
	reference, contrast := premise.Reference, premise.Contrast
	for _, reading := range []ResearchReading{reference, contrast} {
		if found, err := held(reading.Evidence); err != nil {
			return ResearchAdmission{}, ResearchPremise{}, err
		} else if !found {
			return pending(ReasonMissing, "the store holds no record %s that reading %q was scored from", reading.Evidence, reading.Name)
		}
	}
	switch {
	case reference.Name == contrast.Name:
		return pending(ReasonConfounded, "both readings are %q, so nothing is contrasted", reference.Name)
	case reference.Parent != contrast.Parent:
		return pending(ReasonConfounded, "%q ran parent %s and %q ran %s", reference.Name, reference.Parent, contrast.Name, contrast.Parent)
	case reference.Build != contrast.Build || !runrecord.SingleLine(reference.Build):
		return pending(ReasonConfounded, "%q ran at build %q and %q at %q", reference.Name, reference.Build, contrast.Name, contrast.Build)
	case reference.Environment != contrast.Environment || !reference.Environment.Valid():
		return pending(ReasonConfounded, "%q ran in environment %s and %q in %s", reference.Name, reference.Environment, contrast.Name, contrast.Environment)
	}
	scored := map[artifact.ID]ResearchScore{}
	for _, score := range reference.Scores {
		if _, twice := scored[score.Input]; twice {
			return pending(ReasonConfounded, "%q scored input %s twice", reference.Name, score.Input)
		}
		asked, err := ResearchInput(score.Case)
		if err != nil {
			return ResearchAdmission{}, ResearchPremise{}, err
		}
		if asked != score.Input {
			return pending(ReasonUnreplayed, "%q scores input %s by the case %s, which asks input %s", reference.Name, score.Input, score.Case, asked)
		}
		scored[score.Input] = score
	}
	var wins, losses, ties uint64
	nets, paired := map[string]int64{}, map[artifact.ID]bool{}
	for _, score := range contrast.Scores {
		matched, both := scored[score.Input]
		switch {
		case paired[score.Input]:
			return pending(ReasonConfounded, "%q scored input %s twice", contrast.Name, score.Input)
		case !both:
			return pending(ReasonConfounded, "%q scored input %s and %q did not", contrast.Name, score.Input, reference.Name)
		case matched.Family != score.Family:
			return pending(ReasonConfounded, "input %s is of family %q under %q and of %q under %q", score.Input, matched.Family, reference.Name, score.Family, contrast.Name)
		}
		paired[score.Input] = true
		switch {
		case matched.Score > score.Score:
			wins++
			nets[score.Family]++
		case matched.Score < score.Score:
			losses++
			nets[score.Family]--
		default:
			ties++
			nets[score.Family] += 0
		}
	}
	if len(paired) != len(scored) {
		return pending(ReasonConfounded, "%q scored %d inputs and %q %d of them", reference.Name, len(scored), contrast.Name, len(paired))
	}
	if reference.Parent != arm.Parent {
		return pending(ReasonStale, "premise %s was measured on parent %s, and %s declares %s", premise.ID, reference.Parent, arm.Name, arm.Parent)
	}
	for _, input := range arm.Development {
		if !paired[input] {
			return pending(ReasonStale, "premise %s was not measured on development input %s, which %s declares", premise.ID, input, arm.Name)
		}
	}
	if len(paired) != len(arm.Development) {
		return pending(ReasonStale, "premise %s was measured on %d inputs, and %s declares %d", premise.ID, len(paired), arm.Name, len(arm.Development))
	}
	for _, family := range slices.Sorted(maps.Keys(nets)) {
		view, err := dataset.FamilyView(family)
		switch {
		case err != nil:
			return pending(ReasonSealed, "family %q is no digest, so no view is shown to hold it", family)
		case view == dataset.SliceViewFit:
			return pending(ReasonConfounded, "family %s is of the fit view, which a candidate is fitted on", family)
		case view != dataset.SliceViewDevelopment:
			return pending(ReasonSealed, "family %s is of the %s view, which no premise reads", family, view)
		}
	}
	for _, reading := range []ResearchReading{reference, contrast} {
		differs, err := reading.replayed(ctx, store)
		if err != nil {
			return ResearchAdmission{}, ResearchPremise{}, err
		}
		if differs != "" {
			return pending(ReasonUnreplayed, "%q is not what it was scored from: %s", reading.Name, differs)
		}
	}
	contrasted := evaluation.GroupedPresetVerdict(contrast.Name, wins, losses, ties, nets)
	admission := ResearchAdmission{Wins: wins, Losses: losses, Ties: ties, Families: contrasted.Media, Tail: contrasted.Tail}
	counts := fmt.Sprintf("%q scored higher than %q on %d inputs, lower on %d and the same on %d over %d development families, tail %.4g",
		reference.Name, contrast.Name, wins, losses, ties, contrasted.Media, contrasted.Tail)
	if !contrasted.Gained() {
		admission.Outcome, admission.Reason = ResearchDenied, ReasonFailedPremise
		admission.Says = fmt.Sprintf("denied, retired without credit: the %s on %s is not beyond chance, %s; asked again when: %s", premise.Kind, premise.Measure, counts, arm.Reentry)
		return verdict(admission)
	}
	admission.Outcome = ResearchAdmitted
	admission.Says = fmt.Sprintf("admitted on a %s on %s beyond chance: %s", premise.Kind, premise.Measure, counts)
	return verdict(admission)
}
