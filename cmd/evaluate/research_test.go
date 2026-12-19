package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pilot"
	"overgo/internal/pilot/pilottest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// researchBuild is the build the fixture's premises are measured and its manifests run at.
const researchBuild = "0123456789abcdef0123456789abcdef01234567"

// researchRuns is a store whose arm held is admitted and whose arm failed is denied, each on six development inputs,
// with the manifest that runs held and how often a launch's device work was called.
type researchRuns struct {
	root   string
	parent artifact.ID
	value  manifest
	runs   int
}

// newResearchRuns measures both arms' premises, each reading an evaluation the store keeps, and screens them from a
// declaration file as the command does. The reference answers each input right for both arms; the contrast answers none
// for the arm that holds and all for the arm that fails.
func newResearchRuns(t *testing.T) *researchRuns {
	t.Helper()
	fixture := &researchRuns{root: t.TempDir(), parent: testutil.ArtifactID(t, artifact.KindRecipe, "parent")}
	store := testcheck.Must(overgodb.Create(fixture.root))(t)
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	bounds := []pilot.ResearchBound{{Measure: "protected-task accuracy", Limit: 0.9}, {Measure: "peak device memory", Limit: 8 << 30, AtMost: true}}
	scope := []string{"decode residual, layer 12", "decode residual, layer 13"}
	var families, cases []string
	for number := 0; len(families) < 6; number++ {
		if family := fmt.Sprintf("%016x", number); testcheck.Must(dataset.FamilyView(family))(t) == dataset.SliceViewDevelopment {
			families, cases = append(families, family), append(cases, "input "+family)
		}
	}
	declare := func(name string, contrast bool) researchDeclaration {
		reading := func(label string, right bool) pilot.ResearchReading {
			read := pilot.ResearchReading{Name: label, Parent: fixture.parent, Build: researchBuild, Environment: environment.ID}
			answers := map[string]bool{}
			for index, asked := range cases {
				score := pilot.ResearchScore{Input: testcheck.Must(pilot.ResearchInput(asked))(t), Case: asked, Family: families[index]}
				if right {
					score.Score = 1
				}
				read.Scores, answers[asked] = append(read.Scores, score), right
			}
			read.Evidence = pilottest.RecordAnswers(t, store, fixture.parent, environment, researchBuild, name+"/"+label, answers)
			return read
		}
		declared := researchDeclaration{
			Arm: pilot.ResearchArm{Name: name, Parent: fixture.parent, Cap: time.Hour, Scope: scope, Protected: bounds, Reentry: "a development contrast that separates the readings"},
			Premise: &pilot.ResearchPremise{
				Version: artifact.InitialDocumentVersion, Arm: name, Kind: pilot.PremiseGap, Measure: "answers right from the supplied passage",
				Difference: "the passage is supplied", Reference: reading("with the passage", true), Contrast: reading("without it", contrast),
			},
		}
		for _, score := range declared.Premise.Reference.Scores {
			declared.Arm.Development = append(declared.Arm.Development, score.Input)
		}
		return declared
	}
	declared := []researchDeclaration{declare("held", false), declare("failed", true)}
	testcheck.NoError(t, store.Close())
	testcheck.WriteTextFile(t, fixture.root, "arms.json", testutil.JSON(t, declared))
	testcheck.NoError(t, admitResearch(t.Context(), fixture.root, filepath.Join(fixture.root, "arms.json")))
	// The inputs are asked by two suites, in an order of their own, as a manifest may split them.
	slices.Reverse(cases)
	fixture.value = manifest{Repository: fixture.root, Catalog: "catalog.json", CodeCommit: researchBuild,
		Models:   []modelRequest{{Path: "parent", Suites: []string{fixture.suite(t, "first.json", cases[:2]...), fixture.suite(t, "second.json", cases[2:]...)}}},
		Research: &researchBinding{Scope: []string{scope[1], scope[0]}, Protected: []pilot.ResearchBound{bounds[1], bounds[0]}}}
	return fixture
}

// suite writes a suite that asks the cases named and returns its path.
func (fixture *researchRuns) suite(t *testing.T, file string, cases ...string) string {
	t.Helper()
	asked := []map[string]string{}
	for _, name := range cases {
		asked = append(asked, map[string]string{"name": name, "prompt": name})
	}
	testcheck.WriteTextFile(t, fixture.root, file, testutil.JSON(t, map[string]any{"kind": "generated-answer", "cases": asked}))
	return filepath.Join(fixture.root, file)
}

// admission is the last screening of the arm named.
func (fixture *researchRuns) admission(t *testing.T, name string) string {
	t.Helper()
	id, bound, err := overgodbtest.OpenReadOnly(t, fixture.root).ResolveAlias(t.Context(), "research/admission/"+name)
	if err != nil || !bound {
		t.Fatalf("arm %s has no stored screening (%v)", name, err)
	}
	return id.String()
}

// launch launches value under admission, whose one model runs recipe, counting the device work called.
func (fixture *researchRuns) launch(t *testing.T, admission string, value manifest, recipe artifact.ID, budget time.Duration) error {
	t.Helper()
	return launchResearch(t.Context(), admission, value, budget,
		func(context.Context, *overgodb.Store, modelRequest) (artifact.ID, error) { return recipe, nil },
		func(context.Context) error { fixture.runs++; return nil })
}

// TestAResearchRunLaunchesOnlyUnderItsAdmission holds the command's two research entries to each other: an arm the
// declaration file measures is screened on the host and stored with its premise, the run launched under its admission
// runs under a limit within the arm's cost ceiling, and a run named for an arm that was denied, or for no admission, runs
// nothing.
func TestAResearchRunLaunchesOnlyUnderItsAdmission(t *testing.T) {
	t.Parallel()
	fixture := newResearchRuns(t)
	held := fixture.admission(t, "held")
	for _, budget := range []time.Duration{time.Hour, time.Minute} {
		if err := fixture.launch(t, held, fixture.value, fixture.parent, budget); err != nil {
			t.Fatalf("the admitted arm's run limited to %s: %v", budget, err)
		}
	}
	if fixture.runs != 2 {
		t.Fatalf("the admitted arm's two runs called its device work %d times", fixture.runs)
	}
	for _, refusal := range []struct {
		name, admission string
		budget          time.Duration
	}{
		{"a denied arm", fixture.admission(t, "failed"), time.Hour},
		{"no stored admission", testutil.ArtifactID(t, artifact.KindEvidence, "no admission").String(), time.Hour},
		{"a parent's identity", fixture.parent.String(), time.Hour},
		{"what is no identity", "held", time.Hour},
		{"an admission of none", "", time.Hour},
		{"an admitted arm with no limit set", held, 0},
		{"an admitted arm past its ceiling", held, time.Hour + time.Nanosecond},
	} {
		if err := fixture.launch(t, refusal.admission, fixture.value, fixture.parent, refusal.budget); err == nil || fixture.runs != 2 {
			t.Errorf("a run launched for %s ran (%d runs in all, %v), want a refusal and no run", refusal.name, fixture.runs, err)
		} else if refusal.name == "a denied arm" && !errors.Is(err, pilot.ErrResearchRefused) {
			t.Errorf("a run launched for a denied arm ended as %v, want the refusal of an arm not admitted", err)
		}
	}
}

// TestResearchManifestMustMatchAdmission holds an admitted arm's launch to the manifest it runs: the recipe its one model
// opens, the commit, the inputs its suites ask, what it says it changes and the bounds it says it keeps are the ones
// admitted, or no device work is called. A launch had checked the admission and the limit alone, so an admission let any
// manifest run. The finalists' launch, after one that ran, is held to the same.
func TestResearchManifestMustMatchAdmission(t *testing.T) {
	t.Parallel()
	fixture := newResearchRuns(t)
	held, value := fixture.admission(t, "held"), fixture.value
	if err := fixture.launch(t, held, value, fixture.parent, time.Hour); err != nil || fixture.runs != 1 {
		t.Fatalf("the manifest the arm was admitted for ran %d times (%v), want once", fixture.runs, err)
	}
	first := value.Models[0].Suites[0]
	asking := func(suites ...string) func(*manifest) {
		return func(value *manifest) { value.Models = []modelRequest{{Path: "parent", Suites: suites}} }
	}
	binding := func(change func(*researchBinding)) func(*manifest) {
		return func(value *manifest) {
			bound := researchBinding{Scope: slices.Clone(value.Research.Scope), Protected: slices.Clone(value.Research.Protected)}
			change(&bound)
			value.Research = &bound
		}
	}
	for _, mismatch := range []struct {
		name   string
		change func(*manifest)
		parent artifact.ID
		says   string
	}{
		{name: "another parent", parent: testutil.ArtifactID(t, artifact.KindRecipe, "another"), says: "it runs parent"},
		{name: "another build", change: func(value *manifest) { value.CodeCommit = strings.Repeat("f", len(researchBuild)) }, says: "it runs at build"},
		{name: "an input left out", change: asking(first), says: "ask 2 inputs"},
		{name: "an input more", change: asking(append(slices.Clone(value.Models[0].Suites), fixture.suite(t, "more.json", "a sealed input"))...), says: "ask 7 inputs"},
		{name: "another input in one's place", change: asking(value.Models[0].Suites[1], fixture.suite(t, "other.json", "a sealed input", "another")), says: "ask 6 inputs"},
		{name: "an input asked twice in one's place", change: asking(value.Models[0].Suites[1], fixture.suite(t, "twice.json", "input 0000000000000000", "input 0000000000000000")), says: "ask 6 inputs"},
		{name: "a suite that names no case", change: asking(append(slices.Clone(value.Models[0].Suites), fixture.suite(t, "unnamed.json", ""))...), says: "named in one line"},
		{name: "another scope", change: binding(func(bound *researchBinding) { bound.Scope[0] = "every layer" }), says: "it changes"},
		{name: "a bound loosened", change: binding(func(bound *researchBinding) { bound.Protected[1].Limit = 0.5 }), says: "it keeps the bounds"},
		{name: "a bound left out", change: binding(func(bound *researchBinding) { bound.Protected = bound.Protected[:1] }), says: "it keeps the bounds"},
		{name: "nothing said of its scope and bounds", change: func(value *manifest) { value.Research = nil }, says: "says under research"},
		{name: "a second model", change: func(value *manifest) {
			value.Models = append(slices.Clone(value.Models), modelRequest{Path: "another", Suites: []string{first}})
		}, says: "its one model"},
		{name: "a derived family beside its suites", change: func(value *manifest) {
			value.Models = []modelRequest{{Path: "parent", Suites: value.Models[0].Suites, Family: "mmlu"}}
		}, says: "its one model"},
	} {
		changed, parent := value, fixture.parent
		if mismatch.change != nil {
			mismatch.change(&changed)
		}
		if mismatch.parent.Valid() {
			parent = mismatch.parent
		}
		if err := fixture.launch(t, held, changed, parent, time.Hour); err == nil || !strings.Contains(err.Error(), mismatch.says) || fixture.runs != 1 {
			t.Errorf("a manifest with %s ended %v after %d device runs in all, want a refusal saying %q and no run", mismatch.name, err, fixture.runs, mismatch.says)
		}
	}
	// The finalists' launch, with the manifest as admitted, still runs after the refusals.
	if err := fixture.launch(t, held, value, fixture.parent, time.Minute); err != nil || fixture.runs != 2 {
		t.Errorf("the finalists' launch ran %d times in all (%v), want twice", fixture.runs, err)
	}
}
