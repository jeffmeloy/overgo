package pilot

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pilot/pilottest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// researchBuild is the build the fixture's premises are measured and its arms launched at.
const researchBuild = planTestCommit

// researchFixture is a store that holds a parent and an environment, with six development inputs, each asked by a case
// and of a development family of its own. evidence stands for a record not yet kept (measured).
type researchFixture struct {
	store            *overgodb.Store
	environment      runrecord.Environment
	parent, evidence artifact.ID
	cases            []string
	inputs           []artifact.ID
	families         []string
}

// researchFamilies are the first count families, by the number their digest starts with, that dataset.FamilyView
// places in view.
func researchFamilies(t *testing.T, view string, count int) []string {
	t.Helper()
	var families []string
	for number := 0; len(families) < count; number++ {
		family := fmt.Sprintf("%016x", number)
		if testcheck.Must(dataset.FamilyView(family))(t) == view {
			families = append(families, family)
		}
	}
	return families
}

func newResearchFixture(t *testing.T) *researchFixture {
	t.Helper()
	f := &researchFixture{
		store:       overgodbtest.Open(t, t.TempDir()),
		environment: planEnvironment(t, "research"),
		parent:      testutil.ArtifactID(t, artifact.KindRecipe, "parent"),
		evidence:    testutil.ArtifactID(t, artifact.KindEvidence, "a record to keep"),
		families:    researchFamilies(t, dataset.SliceViewDevelopment, 6),
	}
	for _, id := range []artifact.ID{f.parent, f.evidence} {
		testutil.PublishArtifact(t, f.store, id)
	}
	for index := range f.families {
		name := fmt.Sprintf("input %d/passage", index)
		f.cases, f.inputs = append(f.cases, name), append(f.inputs, testcheck.Must(ResearchInput(name))(t))
	}
	return f
}

// measured is premise with the record of each reading kept where it names none yet: an evaluation of the fixture's
// parent, at its build in its environment, that answered each case of the reading as the reading scores it.
func (f *researchFixture) measured(t *testing.T, premise ResearchPremise) ResearchPremise {
	t.Helper()
	for _, reading := range []*ResearchReading{&premise.Reference, &premise.Contrast} {
		if reading.Evidence != f.evidence {
			continue
		}
		right := map[string]bool{}
		for _, score := range reading.Scores {
			right[score.Case] = score.Score == 1
		}
		reading.Evidence = pilottest.RecordAnswers(t, f.store, f.parent, f.environment, researchBuild, "fixture/"+reading.Name, right)
	}
	return premise
}

// publish stores premise, measured.
func (f *researchFixture) publish(t *testing.T, premise ResearchPremise) ResearchPremise {
	t.Helper()
	return testcheck.Must(PublishResearchPremise(t.Context(), f.store, f.measured(t, premise)))(t)
}

// planned is the run that launches arm as it is declared.
func planned(arm ResearchArm) ResearchRun {
	return ResearchRun{Parent: arm.Parent, Build: researchBuild, Development: arm.Development, Scope: arm.Scope, Protected: arm.Protected, Budget: arm.Cap}
}

// premise is the fixture's premise that holds, unpublished: the reference scores one and the contrast none on each of
// the six inputs, a gain in six families, which chance gives one time in sixty-four.
func (f *researchFixture) premise() ResearchPremise {
	reading := func(name string, score float64) ResearchReading {
		read := ResearchReading{Name: name, Parent: f.parent, Build: researchBuild, Environment: f.environment.ID, Evidence: f.evidence}
		for index, input := range f.inputs {
			read.Scores = append(read.Scores, ResearchScore{Input: input, Case: f.cases[index], Family: f.families[index], Score: score})
		}
		return read
	}
	return ResearchPremise{
		Version: artifact.InitialDocumentVersion, Arm: "arm", Kind: PremiseGap, Measure: "answers right from the supplied passage",
		Difference: "the passage is supplied", Reference: reading("with the passage", 1), Contrast: reading("without it", 0),
	}
}

// arm is the fixture's declaration resting on premise.
func (f *researchFixture) arm(premise artifact.ID) ResearchArm {
	return ResearchArm{
		Name: "arm", Premise: premise, Parent: f.parent, Development: append([]artifact.ID(nil), f.inputs...), Cap: time.Hour,
		Scope:     []string{"decode residual, layer 12"},
		Protected: []ResearchBound{{Measure: "protected-task accuracy", Limit: 0.9}, {Measure: "peak device memory", Limit: 8 << 30, AtMost: true}},
		Reentry:   "a development contrast on a new admitted panel that separates the readings",
	}
}

// launched launches admission with the run its arm declares and returns what the launch ended with and how often its
// device work was called.
func (f *researchFixture) launched(t *testing.T, admission artifact.ID) (ResearchLaunch, int, error) {
	t.Helper()
	held, _, err := researchAdmissionCodec().Read(t.Context(), f.store, admission)
	testcheck.NoError(t, err)
	return f.launchedAs(t, admission, planned(held.Arm))
}

// launchedAs is launched with the run given.
func (f *researchFixture) launchedAs(t *testing.T, admission artifact.ID, run ResearchRun) (ResearchLaunch, int, error) {
	t.Helper()
	var bound ResearchLaunch
	calls := 0
	err := LaunchResearch(t.Context(), f.store, admission, run, func(_ context.Context, launch ResearchLaunch) error {
		bound = launch
		calls++
		return nil
	})
	return bound, calls, err
}

// TestResearchAdmissionRequiresBoundDevelopmentEvidence holds an experiment's arm to what the store already measured
// before it may take the card. An arm is admitted only on a premise bound to it: a gap or a discriminating control
// measured on its own parent and its own development inputs, both readings alike but for the one difference, and
// beyond chance. An input that is missing, stale, confounded or sealed leaves it pending, which says nothing of its
// premise; a premise read and failed denies it, without credit and with the condition of its re-entry. Every arm not
// admitted launches nothing: its device work is not called once. An admitted arm launches with the bindings it
// declared, exactly, and is checked again at each launch.
func TestResearchAdmissionRequiresBoundDevelopmentEvidence(t *testing.T) {
	t.Parallel()
	other := func(t *testing.T, f *researchFixture, kind artifact.Kind, label string, publish bool) artifact.ID {
		t.Helper()
		id := testutil.ArtifactID(t, kind, label)
		if publish {
			testutil.PublishArtifact(t, f.store, id)
		}
		return id
	}
	// outside puts the premise's first input, under both readings, in a family of view.
	outside := func(view string) func(*testing.T, *researchFixture, *ResearchPremise) {
		return func(t *testing.T, _ *researchFixture, premise *ResearchPremise) {
			family := researchFamilies(t, view, 1)[0]
			premise.Reference.Scores[0].Family, premise.Contrast.Scores[0].Family = family, family
		}
	}
	screenings := []struct {
		name string
		// premise changes the premise that holds before it is published, and arm the declaration that rests on it.
		premise func(t *testing.T, f *researchFixture, premise *ResearchPremise)
		arm     func(t *testing.T, f *researchFixture, arm *ResearchArm)
		// unmeasured publishes no premise.
		unmeasured bool
		outcome    ResearchOutcome
		reason     string
		// says is words the verdict holds, where its reason alone does not tell which input it found.
		says string
	}{
		{name: "a gap beyond chance", outcome: ResearchAdmitted},
		{name: "a control beyond chance", outcome: ResearchAdmitted, premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
			premise.Kind, premise.Reference.Name, premise.Contrast.Name = PremiseControl, "matched", "shuffled"
		}},
		{name: "no premise measured", unmeasured: true, outcome: ResearchPending, reason: ReasonMissing, says: "no premise is measured",
			arm: func(_ *testing.T, _ *researchFixture, arm *ResearchArm) { arm.Premise = artifact.ID{} }},
		{name: "no development input and no premise", unmeasured: true, outcome: ResearchPending, reason: ReasonMissing, says: "no development input is admitted",
			arm: func(_ *testing.T, _ *researchFixture, arm *ResearchArm) {
				arm.Premise, arm.Development = artifact.ID{}, nil
			}},
		{name: "a premise the store does not hold", unmeasured: true, outcome: ResearchPending, reason: ReasonMissing, says: "holds no premise"},
		{name: "a premise measured for another arm", outcome: ResearchPending, reason: ReasonMissing, says: "and none for arm",
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) { premise.Arm = "another" }},
		{name: "a parent the store does not hold", outcome: ResearchPending, reason: ReasonMissing, says: "holds no parent",
			arm: func(t *testing.T, f *researchFixture, arm *ResearchArm) {
				arm.Parent = other(t, f, artifact.KindRecipe, "a parent never stored", false)
			}},
		{name: "a reading scored from no stored record", outcome: ResearchPending, reason: ReasonMissing, says: "holds no record",
			premise: func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Evidence = other(t, f, artifact.KindEvidence, "a report never stored", false)
			}},
		{name: "a premise measured on another parent", outcome: ResearchPending, reason: ReasonStale,
			premise: func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
				parent := other(t, f, artifact.KindRecipe, "the parent before", true)
				premise.Reference.Parent, premise.Contrast.Parent = parent, parent
			}},
		{name: "a premise not measured on a declared input", outcome: ResearchPending, reason: ReasonStale,
			arm: func(t *testing.T, f *researchFixture, arm *ResearchArm) {
				arm.Development[0] = other(t, f, artifact.KindEvidence, "an input added since", false)
			}},
		{name: "a premise measured on more than the declared inputs", outcome: ResearchPending, reason: ReasonStale,
			arm: func(_ *testing.T, _ *researchFixture, arm *ResearchArm) { arm.Development = arm.Development[1:] }},
		{name: "readings on different parents", outcome: ResearchPending, reason: ReasonConfounded,
			premise: func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Parent = other(t, f, artifact.KindRecipe, "another parent", true)
			}},
		{name: "readings at different builds", outcome: ResearchPending, reason: ReasonConfounded,
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Build = strings.Repeat("f", len(premise.Contrast.Build))
			}},
		{name: "readings in different environments", outcome: ResearchPending, reason: ReasonConfounded,
			premise: func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Environment = other(t, f, artifact.KindEvidence, "another environment", true)
			}},
		{name: "readings of one name", outcome: ResearchPending, reason: ReasonConfounded, says: "nothing is contrasted",
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Name = premise.Reference.Name
			}},
		{name: "an input one reading alone scored", outcome: ResearchPending, reason: ReasonConfounded, says: "did not",
			premise: func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Scores[0].Input = other(t, f, artifact.KindEvidence, "an input of the contrast alone", false)
			}},
		{name: "an input the contrast left out", outcome: ResearchPending, reason: ReasonConfounded,
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Scores = premise.Contrast.Scores[1:]
			}},
		{name: "an input the contrast scored twice", outcome: ResearchPending, reason: ReasonConfounded, says: "\"without it\" scored input",
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Scores = append(premise.Contrast.Scores, premise.Contrast.Scores[0])
			}},
		{name: "an input the reference scored twice", outcome: ResearchPending, reason: ReasonConfounded, says: "\"with the passage\" scored input",
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Reference.Scores = append(premise.Reference.Scores, premise.Reference.Scores[0])
			}},
		{name: "an input of two families", outcome: ResearchPending, reason: ReasonConfounded,
			premise: func(_ *testing.T, f *researchFixture, premise *ResearchPremise) {
				premise.Contrast.Scores[0].Family = f.families[1]
			}},
		{name: "a family a candidate is fitted on", outcome: ResearchPending, reason: ReasonConfounded, premise: outside(dataset.SliceViewFit)},
		{name: "a comparison family", outcome: ResearchPending, reason: ReasonSealed, premise: outside(dataset.SliceViewComparison)},
		{name: "an audit family", outcome: ResearchPending, reason: ReasonSealed, premise: outside(dataset.SliceViewAudit)},
		{name: "a family that is no digest", outcome: ResearchPending, reason: ReasonSealed, says: "is no digest",
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				premise.Reference.Scores[0].Family, premise.Contrast.Scores[0].Family = "held-out", "held-out"
			}},
		{name: "a contrast no better than chance", outcome: ResearchDenied, reason: ReasonFailedPremise,
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				for index := range premise.Contrast.Scores[:len(premise.Contrast.Scores)/2] {
					premise.Contrast.Scores[index].Score, premise.Reference.Scores[index].Score = 1, 0
				}
			}},
		{name: "a contrast that ties", outcome: ResearchDenied, reason: ReasonFailedPremise,
			premise: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
				for index := range premise.Contrast.Scores {
					premise.Contrast.Scores[index].Score = premise.Reference.Scores[index].Score
				}
			}},
	}
	for _, screening := range screenings {
		t.Run(screening.name, func(t *testing.T) {
			t.Parallel()
			f := newResearchFixture(t)
			premise := f.premise()
			if screening.premise != nil {
				screening.premise(t, f, &premise)
			}
			premise = testcheck.Must(researchPremiseCodec().NewInitial(premise))(t)
			if !screening.unmeasured {
				premise = f.publish(t, premise)
			}
			arm := f.arm(premise.ID)
			if screening.arm != nil {
				screening.arm(t, f, &arm)
			}
			admission := testcheck.Must(ScreenResearch(t.Context(), f.store, arm))(t)
			if admission.Outcome != screening.outcome || admission.Reason != screening.reason || !strings.Contains(admission.Says, screening.says) {
				t.Fatalf("screened %s for reason %q (%s), want %s for %q, saying %q", admission.Outcome, admission.Reason, admission.Says, screening.outcome, screening.reason, screening.says)
			}
			if !reflect.DeepEqual(admission.Arm, arm) {
				t.Errorf("the admission holds the arm as %+v, declared as %+v", admission.Arm, arm)
			}
			stored, found, err := researchAdmissionCodec().Resolve(t.Context(), f.store, researchAdmissionAliasRoot+arm.Name)
			if err != nil || !found || !reflect.DeepEqual(stored, admission) {
				t.Errorf("the arm's last screening is stored as %+v (found %v, %v), want %+v", stored, found, err, admission)
			}
			bound, calls, err := f.launched(t, admission.ID)
			if screening.outcome != ResearchAdmitted {
				if !errors.Is(err, ErrResearchRefused) || calls != 0 {
					t.Errorf("an arm screened %s launched with %d device calls and %v, want none and a refusal", admission.Outcome, calls, err)
				}
				return
			}
			if err != nil || calls != 1 || bound.Admission != admission.ID || !reflect.DeepEqual(bound.Arm, arm) {
				t.Errorf("an admitted arm launched %d times with %+v under %s (%v), want once with %+v under %s", calls, bound.Arm, bound.Admission, err, arm, admission.ID)
			}
		})
	}

	t.Run("a denial says what it would take and earns nothing", func(t *testing.T) {
		t.Parallel()
		f := newResearchFixture(t)
		failed := f.premise()
		failed.Contrast = failed.Reference
		failed.Contrast.Name = "without it"
		failed = f.publish(t, failed)
		arm := f.arm(failed.ID)
		denied := testcheck.Must(ScreenResearch(t.Context(), f.store, arm))(t)
		if denied.Outcome != ResearchDenied || !strings.Contains(denied.Says, "without credit") || !strings.Contains(denied.Says, arm.Reentry) {
			t.Fatalf("a failed premise screened %s, saying %q, want a denial without credit that names the re-entry %q", denied.Outcome, denied.Says, arm.Reentry)
		}
		if denied.Wins != 0 || denied.Losses != 0 || denied.Ties != uint64(len(f.inputs)) || denied.Families != len(f.families) {
			t.Errorf("the denial read %d wins, %d losses and %d ties over %d families, want %d ties over %d", denied.Wins, denied.Losses, denied.Ties, denied.Families, len(f.inputs), len(f.families))
		}
		// Screened again on the same premise it is the same denial: nothing but a new measurement asks it again.
		if again := testcheck.Must(ScreenResearch(t.Context(), f.store, arm))(t); again.ID != denied.ID {
			t.Errorf("the denied arm screened again as %s, want the same denial %s", again.ID, denied.ID)
		}
		held := f.publish(t, f.premise())
		if admitted := testcheck.Must(ScreenResearch(t.Context(), f.store, f.arm(held.ID)))(t); admitted.Outcome != ResearchAdmitted {
			t.Errorf("the arm screened %s on a premise measured again that holds (%s)", admitted.Outcome, admitted.Says)
		}
	})

	t.Run("a pending arm is admitted when its input arrives", func(t *testing.T) {
		t.Parallel()
		f := newResearchFixture(t)
		pending := testcheck.Must(ScreenResearch(t.Context(), f.store, f.arm(artifact.ID{})))(t)
		if pending.Outcome != ResearchPending || pending.Reason != ReasonMissing || strings.Contains(pending.Says, "without credit") {
			t.Fatalf("an unmeasured arm screened %s for %q, saying %q, want pending on a missing input and no word of a failed premise", pending.Outcome, pending.Reason, pending.Says)
		}
		held := f.publish(t, f.premise())
		admitted := testcheck.Must(ScreenResearch(t.Context(), f.store, f.arm(held.ID)))(t)
		if admitted.Outcome != ResearchAdmitted || admitted.Wins != uint64(len(f.inputs)) || admitted.Families != len(f.families) {
			t.Fatalf("the measured arm screened %s with %d wins over %d families (%s)", admitted.Outcome, admitted.Wins, admitted.Families, admitted.Says)
		}
		// The earlier, pending verdict launches nothing now that the arm was screened again.
		if _, calls, err := f.launched(t, pending.ID); !errors.Is(err, ErrResearchRefused) || calls != 0 {
			t.Errorf("the pending verdict launched with %d device calls and %v", calls, err)
		}
	})

	t.Run("an admission is checked again at each launch", func(t *testing.T) {
		t.Parallel()
		f := newResearchFixture(t)
		held := f.publish(t, f.premise())
		arm := f.arm(held.ID)
		admitted := testcheck.Must(ScreenResearch(t.Context(), f.store, arm))(t)
		if _, calls, err := f.launched(t, admitted.ID); err != nil || calls != 1 {
			t.Fatalf("the admitted arm launched %d times (%v)", calls, err)
		}
		// A second launch, as of its frozen finalists, with nothing changed.
		if bound, calls, err := f.launched(t, admitted.ID); err != nil || calls != 1 || !reflect.DeepEqual(bound.Arm, arm) {
			t.Fatalf("the admitted arm's second launch ran %d times with %+v (%v)", calls, bound.Arm, err)
		}
		// The same declaration with a higher ceiling is another admission, and the earlier one launches nothing.
		raised := arm
		raised.Cap += time.Hour
		reraised := testcheck.Must(ScreenResearch(t.Context(), f.store, raised))(t)
		if reraised.ID == admitted.ID || reraised.Outcome != ResearchAdmitted {
			t.Fatalf("a changed ceiling screened as %s (%s), want another admission than %s", reraised.ID, reraised.Outcome, admitted.ID)
		}
		if _, calls, err := f.launched(t, admitted.ID); !errors.Is(err, ErrResearchRefused) || calls != 0 {
			t.Errorf("the admission screened again since launched with %d device calls and %v", calls, err)
		}
		if bound, calls, err := f.launched(t, reraised.ID); err != nil || calls != 1 || bound.Arm.Cap != raised.Cap {
			t.Errorf("the raised admission launched %d times under a ceiling of %s (%v), want once under %s", calls, bound.Arm.Cap, err, raised.Cap)
		}
		// Its premise measured again, and failing: the finalists' launch is refused though no one screened it since.
		failed := f.premise()
		failed.Difference = "the passage is supplied, measured again"
		failed.Contrast.Scores = append([]ResearchScore(nil), failed.Reference.Scores...)
		f.publish(t, failed)
		if _, calls, err := f.launched(t, reraised.ID); !errors.Is(err, ErrResearchRefused) || calls != 0 {
			t.Errorf("an arm whose premise was measured again launched with %d device calls and %v", calls, err)
		}
		if _, calls, err := f.launched(t, testutil.ArtifactID(t, artifact.KindEvidence, "no admission")); !errors.Is(err, ErrResearchRefused) || calls != 0 {
			t.Errorf("an admission the store does not hold launched with %d device calls and %v", calls, err)
		}
	})

	t.Run("a declaration that leaves a binding out is not screened", func(t *testing.T) {
		t.Parallel()
		f := newResearchFixture(t)
		held := f.publish(t, f.premise())
		for name, unbind := range map[string]func(arm *ResearchArm){
			"no name":              func(arm *ResearchArm) { arm.Name = "" },
			"a name of two words":  func(arm *ResearchArm) { arm.Name = "arm two" },
			"a name of two parts":  func(arm *ResearchArm) { arm.Name = "arm/two" },
			"no parent":            func(arm *ResearchArm) { arm.Parent = artifact.ID{} },
			"a parent of no model": func(arm *ResearchArm) { arm.Parent = f.evidence },
			"no development input": func(arm *ResearchArm) { arm.Development = nil },
			"an input twice":       func(arm *ResearchArm) { arm.Development = append(arm.Development, arm.Development[0]) },
			"no ceiling":           func(arm *ResearchArm) { arm.Cap = 0 },
			"no scope":             func(arm *ResearchArm) { arm.Scope = nil },
			"no protected bound":   func(arm *ResearchArm) { arm.Protected = nil },
			"a bound twice":        func(arm *ResearchArm) { arm.Protected = append(arm.Protected, arm.Protected[0]) },
			"a bound of no limit":  func(arm *ResearchArm) { arm.Protected[0].Limit = math.NaN() },
			"a scope twice":        func(arm *ResearchArm) { arm.Scope = append(arm.Scope, arm.Scope[0]) },
			"a scope of two lines": func(arm *ResearchArm) { arm.Scope[0] = "decode residual\nlayer 12" },
			"no re-entry":          func(arm *ResearchArm) { arm.Reentry = "" },
		} {
			arm := f.arm(held.ID)
			unbind(&arm)
			if admission, err := ScreenResearch(t.Context(), f.store, arm); err == nil {
				t.Errorf("a declaration with %s was screened %s", name, admission.Outcome)
			}
		}
		if id, bound, err := f.store.ResolveAlias(t.Context(), researchAdmissionAliasRoot+"arm"); err != nil || bound {
			t.Errorf("a refused declaration left the screening %s (bound %v, %v)", id, bound, err)
		}
	})

	t.Run("what is no measurement is not stored as a premise", func(t *testing.T) {
		t.Parallel()
		f := newResearchFixture(t)
		for name, unmeasure := range map[string]func(premise *ResearchPremise){
			"no arm":                func(premise *ResearchPremise) { premise.Arm = "" },
			"a kind of its own":     func(premise *ResearchPremise) { premise.Kind = "hunch" },
			"no measure":            func(premise *ResearchPremise) { premise.Measure = "" },
			"no stated difference":  func(premise *ResearchPremise) { premise.Difference = "" },
			"an unnamed reading":    func(premise *ResearchPremise) { premise.Contrast.Name = "" },
			"a reading of nothing":  func(premise *ResearchPremise) { premise.Contrast.Scores = nil },
			"an unidentified input": func(premise *ResearchPremise) { premise.Reference.Scores[0].Input = artifact.ID{} },
			"a score of no number":  func(premise *ResearchPremise) { premise.Reference.Scores[0].Score = math.Inf(1) },
			"a score between both":  func(premise *ResearchPremise) { premise.Reference.Scores[0].Score = 0.5 },
			"an unnamed case":       func(premise *ResearchPremise) { premise.Contrast.Scores[0].Case = "" },
		} {
			premise := f.premise()
			unmeasure(&premise)
			if stored, err := PublishResearchPremise(t.Context(), f.store, premise); err == nil {
				t.Errorf("a premise with %s was stored as %s", name, stored.ID)
			}
		}
		if id, bound, err := f.store.ResolveAlias(t.Context(), researchPremiseAliasRoot+"arm"); err != nil || bound {
			t.Errorf("a refused premise was left as the arm's, %s (bound %v, %v)", id, bound, err)
		}
	})
}

// TestResearchScoresReplayFromCitedEvidence holds a premise to the evaluation records its readings cite: each score is
// what the record answered, by a run of the parent, build and environment the reading names. A premise had been taken
// from its record as its writer read it, the record only held to be stored, so a score no record yields admitted an arm.
// A record of the same answers under another question, as the passage taken away, is replayed by its own cases. Each
// defect leaves the arm pending, says nothing of its premise, and launches nothing.
func TestResearchScoresReplayFromCitedEvidence(t *testing.T) {
	t.Parallel()
	record := func(t *testing.T, f *researchFixture, reading ResearchReading, build string, environment runrecord.Environment, recipe artifact.ID, right bool) artifact.ID {
		t.Helper()
		answers := map[string]bool{}
		for _, score := range reading.Scores {
			answers[score.Case] = right
		}
		return pilottest.RecordAnswers(t, f.store, recipe, environment, build, "fixture/"+reading.Name, answers)
	}
	for _, replay := range []struct {
		name   string
		change func(t *testing.T, f *researchFixture, premise *ResearchPremise)
		// says is what the verdict says of the reading, and nothing where the arm is admitted.
		says string
	}{
		{name: "both readings as their records answered"},
		{name: "a contrast that asks each input by another case", change: func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
			for index := range premise.Contrast.Scores {
				premise.Contrast.Scores[index].Case = strings.Replace(premise.Contrast.Scores[index].Case, "passage", "unaided", 1)
			}
		}},
		{"a contrast its record answered right", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Contrast.Evidence = record(t, f, premise.Contrast, researchBuild, f.environment, f.parent, true)
		}, "right: true, and it is scored 0"},
		{"a reference its record answered wrong", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Reference.Evidence = record(t, f, premise.Reference, researchBuild, f.environment, f.parent, false)
		}, "right: false, and it is scored 1"},
		{"a case its record never asked", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Contrast.Evidence = record(t, f, premise.Contrast, researchBuild, f.environment, f.parent, false)
			premise.Contrast.Scores[0].Case = "a case of no suite"
		}, "answered no case a case of no suite"},
		{"two inputs scored by one case", func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
			premise.Contrast.Scores[1].Case = premise.Contrast.Scores[0].Case
		}, "two inputs by the one case"},
		{"an input scored by the case of another", func(_ *testing.T, _ *researchFixture, premise *ResearchPremise) {
			scores := premise.Reference.Scores
			scores[0].Case, scores[1].Case = scores[1].Case, scores[0].Case
		}, "which asks input"},
		{"a record run at another build", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Reference.Evidence = record(t, f, premise.Reference, strings.Repeat("f", len(researchBuild)), f.environment, f.parent, true)
		}, "ran at build ffff"},
		{"a record run in another environment", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Reference.Evidence = record(t, f, premise.Reference, researchBuild, planEnvironment(t, "elsewhere"), f.parent, true)
		}, "ran in environment"},
		{"a record of another parent", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Reference.Evidence = record(t, f, premise.Reference, researchBuild, f.environment, testutil.ArtifactID(t, artifact.KindRecipe, "another"), true)
		}, "evaluated recipe:"},
		{"a record that is no evaluation", func(t *testing.T, f *researchFixture, premise *ResearchPremise) {
			premise.Contrast.Evidence = testutil.ArtifactID(t, artifact.KindEvidence, "a note")
			testutil.PublishArtifact(t, f.store, premise.Contrast.Evidence)
		}, "read as no evaluation"},
	} {
		t.Run(replay.name, func(t *testing.T) {
			t.Parallel()
			f := newResearchFixture(t)
			premise := f.premise()
			if replay.change != nil {
				replay.change(t, f, &premise)
			}
			screened := testcheck.Must(ScreenResearch(t.Context(), f.store, f.arm(f.publish(t, premise).ID)))(t)
			_, calls, err := f.launched(t, screened.ID)
			if replay.says == "" {
				if screened.Outcome != ResearchAdmitted || calls != 1 || err != nil {
					t.Fatalf("screened %s (%s) and launched %d times (%v), want it admitted and launched once", screened.Outcome, screened.Says, calls, err)
				}
				return
			}
			if screened.Outcome != ResearchPending || screened.Reason != ReasonUnreplayed || !strings.Contains(screened.Says, replay.says) || screened.Families != 0 {
				t.Errorf("screened %s for %q over %d families (%s), want pending as %s, saying %q", screened.Outcome, screened.Reason, screened.Families, screened.Says, ReasonUnreplayed, replay.says)
			}
			if !errors.Is(err, ErrResearchRefused) || calls != 0 {
				t.Errorf("it launched with %d device calls and %v, want none and a refusal", calls, err)
			}
		})
	}
}
