package evaluation

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	runrecord "overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

const planTestCommit = "0123456789abcdef0123456789abcdef01234567"

func TestExactEvaluationPlanAuthorityContract(t *testing.T) {
	t.Parallel()
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	base := ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"),
		RuntimeRecipe:   planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit:      planTestCommit,
		Environment:     planEnvironment(t, "environment"),
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}
	plan := testcheck.Must(BindExact(exact, base))(t)
	if plan.Identity().Kind() != artifact.KindProfile ||
		plan.body.Dataset != exact.dataset || plan.body.Split != exact.split ||
		plan.body.CaseProfile != exact.identity || plan.body.Scorer.Kind() != artifact.KindProfile ||
		plan.body.Execution.Kind() != artifact.KindProfile {
		t.Fatalf("plan authorities = %+v", plan.body)
	}

	variants := []ExactAuthorities{base, base, base, base, base}
	variants[0].ModelDefinition = planID(t, artifact.KindModelDefinition, "other-model")
	variants[1].RuntimeRecipe = planID(t, artifact.KindRecipe, "other-recipe")
	variants[2].CodeCommit = "abcdef0123456789abcdef0123456789abcdef01"
	variants[3].Environment = planEnvironment(t, "other-environment")
	variants[4].Execution.Lifecycle = LifecycleIsolated
	for index, variant := range variants {
		other := testcheck.Must(BindExact(exact, variant))(t)
		if other.Identity() == plan.Identity() {
			t.Fatalf("authority %d did not change identity", index)
		}
	}

	changed := exactFixture()
	changed.Cases[0].Prompt = "other prompt"
	otherExact := testcheck.Must(CompileExact(changed))(t)
	other := testcheck.Must(BindExact(otherExact, base))(t)
	if other.Identity() == plan.Identity() || other.body.Dataset == plan.body.Dataset ||
		other.body.Split == plan.body.Split || other.body.CaseProfile == plan.body.CaseProfile {
		t.Fatal("case, dataset, or split authority did not change identity")
	}

	content := testcheck.Must(plan.Content())(t)
	parsed, err := ParsePlan(content.Data)
	if err != nil || parsed.Identity() != plan.Identity() {
		t.Fatalf("parsed plan = (%s, %v)", parsed.Identity(), err)
	}
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	testcheck.NoError(t, publishAuthorities(t.Context(), store, exact, plan))
	stored, err := LoadEvidencePlan(t.Context(), store, plan.Identity())
	if err != nil || stored.Identity() != plan.Identity() {
		t.Fatalf("stored plan = (%s, %v)", stored.Identity(), err)
	}
	parents := testcheck.Must(store.Parents(t.Context(), plan.Identity()))(t)
	for _, expected := range plan.Lineage() {
		if !slices.Contains(parents, expected) {
			t.Fatalf("plan lineage omits %+v", expected)
		}
	}
}

func TestPlanRejectsInvalidEvaluationAuthority(t *testing.T) {
	t.Parallel()
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	valid := ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"),
		RuntimeRecipe:   planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit:      planTestCommit,
		Environment:     planEnvironment(t, "environment"),
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}
	invalid := []ExactAuthorities{valid, valid, valid, valid, valid}
	invalid[0].ModelDefinition = artifact.ID{}
	invalid[1].RuntimeRecipe = planID(t, artifact.KindProfile, "recipe")
	invalid[2].CodeCommit = "revision"
	invalid[3].Environment = runrecord.Environment{Host: "missing-id"}
	invalid[4].Execution.Lifecycle = "automatic"
	for index, authorities := range invalid {
		if _, err := BindExact(exact, authorities); err == nil {
			t.Fatalf("invalid authority %d accepted", index)
		}
	}
}

func planID(t testing.TB, kind artifact.Kind, value string) artifact.ID {
	t.Helper()
	return testutil.ArtifactID(t, kind, value)
}

func planEnvironment(t testing.TB, name string) runrecord.Environment {
	t.Helper()
	return testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Host: name, OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture",
	}))(t)
}

func publishPlanFixtureAuthorities(t testing.TB, repository artifact.Repository, plan Plan) {
	t.Helper()
	descriptors := []artifact.Descriptor{{ID: plan.body.ModelDefinition}, {ID: plan.body.RuntimeRecipe}}
	if _, err := repository.Commit(context.Background(), artifact.Batch{
		Key: "evaluation/fixture-authorities/" + plan.identity.String(), Artifacts: descriptors,
	}); err != nil && !errors.Is(err, artifact.ErrNoChange) {
		t.Fatal(err)
	}
}

func TestBindExactPublishesEnvironmentRecordAtomically(t *testing.T) {
	t.Parallel()
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	modelID := planID(t, artifact.KindModelDefinition, "model-env-record")
	recipeID := planID(t, artifact.KindRecipe, "recipe-env-record")

	bound := testcheck.Must(BindExact(exact, ExactAuthorities{
		ModelDefinition: modelID,
		RuntimeRecipe:   recipeID,
		CodeCommit:      planTestCommit,
		Environment:     env,
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	if bound.body.Environment != env.ID {
		t.Fatalf("bound environment = %s, want %s", bound.body.Environment, env.ID)
	}

	// Publish into a fresh store that has only model + recipe (no pre-published environment).
	store := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/parents",
		Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: recipeID}},
	}))(t)
	testcheck.NoError(t, publishAuthorities(t.Context(), store, exact, bound))

	stored := testcheck.Must(runrecord.RequireEnvironment(t.Context(), store, env.ID))(t)
	if stored.ID != env.ID || stored.Host != env.Host || stored.OS != env.OS {
		t.Fatalf("stored environment = %+v, want %+v", stored, env)
	}

	// Unidentified Environment record must be refused.
	badEnv := runrecord.Environment{Host: "invalid-without-id"}
	if _, err := BindExact(exact, ExactAuthorities{
		ModelDefinition: modelID,
		RuntimeRecipe:   recipeID,
		CodeCommit:      planTestCommit,
		Environment:     badEnv,
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}); err == nil {
		t.Fatal("invalid Environment accepted")
	}
}
