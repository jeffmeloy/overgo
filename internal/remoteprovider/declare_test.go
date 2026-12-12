package remoteprovider

import (
	"context"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

const testCodeCommit = "0123456789abcdef0123456789abcdef01234567"

func TestListPagesRetiredHistoryAndBoundsActiveModels(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	provider := Provider{Name: "history", KeyEnvironment: "HISTORY_KEY", Model: "model"}
	for _, endpoint := range []string{"https://old.example", "https://older.example"} {
		provider.Endpoint = endpoint
		declaration := testcheck.Must(Declare(t.Context(), store, provider, testCodeCommit))(t)
		testcheck.NoError(t, Retire(t.Context(), store, 1, declaration.Location, testCodeCommit, "provider endpoint replaced"))
	}
	provider.Endpoint = "https://current.example"
	current := testcheck.Must(Declare(t.Context(), store, provider, testCodeCommit))(t)
	listed, err := List(t.Context(), store, 1)
	if err != nil || len(listed) != 1 || listed[0].Model != current.Model {
		t.Fatalf("active listing after retired history = %+v, %v", listed, err)
	}
	if _, _, remote, err := Reference(t.Context(), store, 1, "local.gguf"); err != nil || remote {
		t.Fatalf("local model lookup after retired history: remote=%v, error=%v", remote, err)
	}
	provider.Model = "another"
	if _, err := Declare(t.Context(), store, provider, testCodeCommit); err != nil {
		t.Fatal(err)
	}
	if _, err := List(t.Context(), store, 1); err == nil || !strings.Contains(err.Error(), "active model catalog exceeds") {
		t.Fatalf("active listing overflow = %v", err)
	}
}

// TestDeclareListsTheRemoteModelWithItsRefusal pins the declaration end to
// end: the provider document, the model manifest at its remote location
// and the activated remote inference recipe enter the store; the servable
// catalog lists the model at that location, refused by the key's variable
// name while the environment lacks it and servable once it holds it; the
// serving reference resolves by location and by model identity; the
// declaration's environment is not reproducible; and declaring again is a
// no-op returning the same identities.
func TestDeclareListsTheRemoteModelWithItsRefusal(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	t.Setenv("OVERGO_REMOTE_PROVIDER_TEST_KEY", "")
	provider := Provider{
		Name: "fake", Endpoint: "https://fake.example/api/v1/", KeyEnvironment: "OVERGO_REMOTE_PROVIDER_TEST_KEY", Model: "vendor/model",
	}
	declaration := testcheck.Must(Declare(t.Context(), store, provider, testCodeCommit))(t)
	if declaration.Location != "remote://fake/vendor/model" || declaration.Model.Kind() != artifact.KindModel ||
		declaration.Recipe.Task != recipe.TaskInference || declaration.Provider.Endpoint != "https://fake.example/api/v1" {
		t.Fatalf("declaration = %+v", declaration)
	}
	activation, active, err := modelrecipe.ActiveRecord(t.Context(), store, declaration.Model, recipe.TaskInference)
	if err != nil || !active || activation.Definition.ID != declaration.Recipe.ID || activation.Tier != recipe.EvidenceExperimental {
		t.Fatalf("activation = %+v active=%v err=%v", activation, active, err)
	}
	if refusal := Refusal(declaration.Provider); !strings.Contains(refusal, "OVERGO_REMOTE_PROVIDER_TEST_KEY is not set") {
		t.Fatalf("keyless refusal = %q", refusal)
	}
	t.Setenv("OVERGO_REMOTE_PROVIDER_TEST_KEY", "secret")
	if refusal := Refusal(declaration.Provider); refusal != "" {
		t.Fatalf("keyed refusal = %q", refusal)
	}
	listed, err := List(t.Context(), store, 16)
	if err != nil || len(listed) != 1 || listed[0].Model != declaration.Model || listed[0].Location != declaration.Location {
		t.Fatalf("listed = %+v, %v", listed, err)
	}
	for _, reference := range []string{declaration.Location, declaration.Model.String()} {
		resolved, modelID, remote, err := Reference(t.Context(), store, 16, reference)
		if err != nil || !remote || modelID != declaration.Model || resolved.ID != declaration.Provider.ID {
			t.Fatalf("reference %q = %+v %s remote=%v err=%v", reference, resolved, modelID, remote, err)
		}
	}
	if _, _, remote, err := Reference(t.Context(), store, 16, "C:/models/local.gguf"); err != nil || remote {
		t.Fatalf("a local path resolved remotely: %v, %v", remote, err)
	}
	environment, err := Environment(declaration.Provider)
	if err != nil || environment.Reproducible() || environment.Host != "fake.example" || environment.Device != "vendor/model" {
		t.Fatalf("environment = %+v, %v", environment, err)
	}
	again, err := Declare(t.Context(), store, provider, testCodeCommit)
	if err != nil || again.Model != declaration.Model || again.Recipe.ID != declaration.Recipe.ID {
		t.Fatalf("second declaration = %+v, %v", again, err)
	}
}

// TestProviderValidation pins the declaration's refusals: a name with a
// slash, an endpoint that is not an http(s) URL, and a missing key
// variable or model id.
func TestProviderValidation(t *testing.T) {
	valid := Provider{Name: "fake", Endpoint: "https://fake.example/v1", KeyEnvironment: "K", Model: "m"}
	if _, err := New(valid); err != nil {
		t.Fatal(err)
	}
	for name, invalid := range map[string]Provider{
		"slashed name":  {Name: "a/b", Endpoint: valid.Endpoint, KeyEnvironment: "K", Model: "m"},
		"bare endpoint": {Name: "fake", Endpoint: "fake.example", KeyEnvironment: "K", Model: "m"},
		"no key":        {Name: "fake", Endpoint: valid.Endpoint, Model: "m"},
		"no model":      {Name: "fake", Endpoint: valid.Endpoint, KeyEnvironment: "K"},
	} {
		if _, err := New(invalid); err == nil {
			t.Errorf("%s validated", name)
		}
	}
}

// TestRemoteListAcrossCommit lists remote models over more than one page of
// model manifests, two retired declarations ahead of the active one, while
// a write commits between the walk's reads: an unrelated artifact, or a
// second active declaration. The walk answers the listing at the head it
// began at, the same models in the same order, and a listing read after
// the write names the second model.
func TestRemoteListAcrossCommit(t *testing.T) {
	for _, write := range []string{"unrelated", "matching"} {
		t.Run(write, func(t *testing.T) {
			store := overgodbtest.Open(t, t.TempDir())
			provider := Provider{Name: "walked", KeyEnvironment: "WALKED_KEY", Model: "model"}
			for _, endpoint := range []string{"https://old.example", "https://older.example"} {
				provider.Endpoint = endpoint
				declaration := testcheck.Must(Declare(t.Context(), store, provider, testCodeCommit))(t)
				testcheck.NoError(t, Retire(t.Context(), store, 1, declaration.Location, testCodeCommit, "provider endpoint replaced"))
			}
			provider.Endpoint = "https://current.example"
			current := testcheck.Must(Declare(t.Context(), store, provider, testCodeCommit))(t)
			const bound = 2
			want := testcheck.Must(List(t.Context(), store, bound))(t)
			if len(want) != 1 || want[0].Model != current.Model {
				t.Fatalf("listing before the walk = %+v, want the model %s", want, current.Model)
			}
			var second Declaration
			walk, wrote := overgodbtest.CommitDuringWalk(t, func(ctx context.Context) {
				if write == "unrelated" {
					testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/remote/unrelated", Artifacts: []artifact.Descriptor{
						{ID: testutil.ArtifactID(t, artifact.KindDataset, "walked-unrelated")},
					}}))(t)
					return
				}
				provider.Model = "another"
				second = testcheck.Must(Declare(ctx, store, provider, testCodeCommit))(t)
			})
			walked, err := List(walk, store, bound)
			if !wrote() {
				t.Fatal("the walk made fewer than two store reads")
			}
			if err != nil {
				t.Fatalf("listing across a commit: %v", err)
			}
			if !slices.Equal(walked, want) {
				t.Fatalf("listing across a commit = %+v, want the listing at its head %+v", walked, want)
			}
			models := []artifact.ID{current.Model}
			if write == "matching" {
				models = append(models, second.Model)
				slices.SortFunc(models, artifact.CompareID)
			}
			fresh := testcheck.Must(List(t.Context(), store, bound))(t)
			if listed := slices.Collect(func(yield func(artifact.ID) bool) {
				for _, model := range fresh {
					if !yield(model.Model) {
						return
					}
				}
			}); !slices.Equal(listed, models) {
				t.Fatalf("listing after the walk names %v, want %v", listed, models)
			}
		})
	}
}
