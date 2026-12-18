package evaluation

import (
	"encoding/json"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestEvaluatedMeasureNamesAMeasureBuiltAgain evaluates one measure twice,
// its cases asking about other clips the second time, as they do when a model
// draws the clips a judge is asked about again. The two sets have two
// identities, and the stored plans name them as one measure and count each
// set's cases. A set the same builder made over other cases, as it does at
// another size or length, is another measure under the same source. A plan the
// store does not hold names nothing.
func TestEvaluatedMeasureNamesAMeasureBuiltAgain(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	authorities := ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"),
		RuntimeRecipe:   planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit:      planTestCommit,
		Environment:     planEnvironment(t, "environment"),
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}
	published := false
	build := func(drawn string, clips ...string) (artifact.ID, string) {
		t.Helper()
		suite := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "fixture/v1", Source: "fixture/edit", Transforms: []string{TransformTrimSpace}}
		for _, clip := range clips {
			suite.Cases = append(suite.Cases, GeneratedAnswerCase{Name: "fixture/edit/" + clip, Prompt: "which is true of " + clip + " as drawn " + drawn, MaxTokens: 1, Answers: []string{"a"}})
		}
		compiled := testcheck.Must(CompileGeneratedAnswer(suite))(t)
		plan := testcheck.Must(BindGeneratedAnswer(compiled, authorities))(t)
		// The model, recipe and environment the plans name are the same three,
		// published with the first.
		if !published {
			publishPlanFixtureAuthorities(t, store, plan)
			published = true
		}
		if _, err := evaluateGeneratedAnswer(t.Context(), store, exactGenerator{pieces: []string{"a"}}, compiled, plan); err != nil {
			t.Fatal(err)
		}
		set, ok, err := EvaluatedMeasure(t.Context(), store, plan.Identity())
		testcheck.NoError(t, err)
		if !ok || set.Cases != uint64(len(clips)) || set.Chance != 0 {
			t.Fatalf("the plan over %v reads %+v (%t), want its %d cases counted and, its cases being answered in words, no chance", clips, set, ok, len(clips))
		}
		return compiled.dataset, set.Measure
	}
	first, measure := build("first", "one", "two")
	again, rebuilt := build("again", "one", "two")
	other, variant := build("first", "one")
	if first == again || first == other || measure != rebuilt || measure == variant {
		t.Fatalf("sets %s, %s and %s name measures %q, %q and %q: want three sets, the first two one measure and the third another", first, again, other, measure, rebuilt, variant)
	}
	if set, ok, err := EvaluatedMeasure(t.Context(), store, planID(t, artifact.KindProfile, "no such plan")); ok || err != nil {
		t.Fatalf("a plan the store does not hold reads %+v (%t, %v), want no set", set, ok, err)
	}
}

// TestEvaluatedSetStatesAKindOnlyForCasesOfOneUnit reads a speech round trip's
// profile, whose cases are texts read aloud however many a set holds, as
// stating its kind, so a reader ranks it among a recipe's sets by its cases. A
// reconstruction set's cases are frames at one cut or clips at another, and
// its profile states no kind.
func TestEvaluatedSetStatesAKindOnlyForCasesOfOneUnit(t *testing.T) {
	t.Parallel()
	read := func(profile any) EvaluatedSet {
		t.Helper()
		data := testcheck.Must(json.Marshal(profile))(t)
		set, ok, err := evaluatedSet(data)
		testcheck.NoError(t, err)
		if !ok {
			t.Fatalf("the profile %s reads no set", data)
		}
		return set
	}
	speech := read(SpeechRoundTripSuite{Kind: speechRoundTripKind, Source: "librispeech-test-clean/round-trip", Cases: []SpeechRoundTripCase{{Name: "one", Text: "One."}, {Name: "two", Text: "Two."}}})
	if speech.Kind != speechRoundTripKind || speech.Cases != 2 {
		t.Fatalf("a speech round trip of two texts reads %+v, want its kind and its two cases", speech)
	}
	frames := read(ReconstructionSuite{Kind: reconstructionKind, Source: "frames", Cases: []ReconstructionCase{{Name: "clip"}}})
	if frames.Kind != "" || frames.Cases != 1 {
		t.Fatalf("a reconstruction set reads %+v, want its one case and no kind", frames)
	}
}
