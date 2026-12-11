package discovery

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// activatedForecaster registers a model whose only activation is a verified forecast capability,
// its weights a file on disk, and returns its manifest, its definition and the file's path.
func activatedForecaster(t *testing.T, store *overgodb.Store) (artifact.Manifest, recipe.Definition, string) {
	t.Helper()
	ctx := t.Context()
	payload := []byte("capability-catalog-weights")
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	location := filepath.Join(store.DataRoots().Models, "forecaster.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(location), 0o700))
	testcheck.NoError(t, os.WriteFile(location, payload, 0o600))
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:       "fixture/discovery/capability/facts",
		Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{
			Artifact: component, Kind: artifact.LocationFile, Value: location,
		}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, manifest.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/discovery/capability/candidate", definition); err != nil {
		t.Fatal(err)
	}
	if _, _, err := modelrecipe.Transition(
		ctx, store, "fixture/discovery/capability/validated", definition, recipe.StatusValidated, nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	verification := testcheck.Must(modelrecipetest.PublishVerification(
		ctx, store, "fixture/discovery/capability/evidence", definition.ID,
	))(t)
	if _, _, err := modelrecipe.ActivateVerified(
		ctx, store, "fixture/discovery/capability/active", definition, verification,
		recipe.EvidenceVerified, "capability catalog fixture activation", nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	return manifest, definition, location
}

// TestARememberedPassKeepsWhatItHashed lists the catalog twice over the store's own
// memo: the first pass hashes the registered weights and publishes their identities, so the memo a
// later pass loads (in this process or another) answers the same file from its stat alone; a pass
// that hashed nothing publishes nothing, so the alias does not move.
func TestARememberedPassKeepsWhatItHashed(t *testing.T) {
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	manifest, _, location := activatedForecaster(t, store)
	if _, bound, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias); err != nil || bound {
		t.Fatalf("a store nothing has listed holds identity evidence (%t, %v)", bound, err)
	}
	entries, _, err := rememberedCatalog(ctx, store)
	if err != nil || len(entries) != 1 || entries[0].Model != manifest.ID || !entries[0].Present {
		t.Fatalf("first listing = (%+v, %v), want the forecast model present", entries, err)
	}
	first, bound, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias)
	if err != nil || !bound {
		t.Fatalf("the first listing published no identity evidence (%t, %v)", bound, err)
	}
	info := testcheck.Must(os.Stat(location))(t)
	if _, hit := LoadMemo(ctx, store).lookup(location+"\x00"+artifact.KindTensorSet.String(), info); !hit {
		t.Error("the memo a later pass loads does not answer the weights from their stat")
	}
	if _, _, err := rememberedCatalog(ctx, store); err != nil {
		t.Fatal(err)
	}
	if second, _, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias); err != nil || second != first {
		t.Fatalf("a listing that hashed nothing moved the identity evidence from %v to %v (%v)", first, second, err)
	}
}

// TestARememberedPassAnswersAStoreItCannotWrite holds a listing over a store opened
// for reading to answering: a model registered since the memo was last kept is hashed, the catalog
// names it present, and the pass does not fail because its store cannot write. The scorecard
// reads the store this way, and it read "store is read-only" after every registration. What the
// pass hashed is kept through a writer of the store's own, which the reading store then reads:
// validate reads its store so, and a pass over it had kept nothing, so each of its processes read
// again every file the last had read (SQA-756).
func TestARememberedPassAnswersAStoreItCannotWrite(t *testing.T) {
	ctx := t.Context()
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Models, 0o700))
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	manifest, _, _ := activatedForecaster(t, store)
	testcheck.NoError(t, store.Close())
	reader := overgodbtest.OpenReadOnly(t, roots.Store)
	entries, _, err := rememberedCatalog(ctx, reader)
	if err != nil || len(entries) != 1 || entries[0].Model != manifest.ID || !entries[0].Present {
		t.Fatalf("a read-only listing = (%+v, %v), want the forecast model present", entries, err)
	}
	if _, bound, err := artifact.ResolveAlias(ctx, reader, IdentityEvidenceAlias); err != nil || !bound {
		t.Fatalf("a read-only listing kept no identity evidence (%t, %v)", bound, err)
	}
}

// TestCapabilityCatalogListsNonInferenceActivations closes the "why only
// five servable" finding: a model whose only activation is a capability
// task (forecast here) is invisible to the inference-only Servable query
// but must appear in the capability catalog beside chat models, carrying
// its task and tier.
func TestCapabilityCatalogListsNonInferenceActivations(t *testing.T) {
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	manifest, definition, location := activatedForecaster(t, store)
	servable := testcheck.Must(Servable(ctx, store, 10))(t)
	if len(servable) != 0 {
		t.Fatalf("servable = %+v, want the forecast-only model invisible to the inference slice", servable)
	}
	entries, truncated, err := CapabilityCatalog(ctx, store, 100, nil)
	testcheck.NoError(t, err)
	if truncated {
		t.Fatal("catalog reported truncation inside its bound")
	}
	if len(entries) != 1 || entries[0].Model != manifest.ID {
		t.Fatalf("entries = %+v, want exactly the forecast model", entries)
	}
	entry := entries[0]
	if !entry.Present || entry.Location != location {
		t.Fatalf("entry = %+v, want recorded bytes present at the fixture location", entry)
	}
	if len(entry.Capabilities) != 1 {
		t.Fatalf("capabilities = %+v, want the single forecast activation", entry.Capabilities)
	}
	if entry.State.Verification == modelrecipe.StateNotVerified {
		t.Fatalf("a model verified for forecasting reads %+v", entry.State)
	}
	capability := entry.Capabilities[0]
	if capability.Task != recipe.TaskForecast || capability.Recipe != definition.ID ||
		capability.Tier != recipe.EvidenceVerified || capability.Stale != "" {
		t.Fatalf("capability = %+v, want a trusted forecast activation at its activated tier", capability)
	}

	// A measurement holds to the policy its recipe binds: a broken or absent
	// binding (a recipe activated before policies existed, or a drifted alias)
	// reports the entry stale, though it runs on the catalog's policy, and
	// restoring the binding clears it. Forecast above stays trusted throughout
	// -- tasks outside the policy catalog carry no policy requirement.
	profile := testutil.ArtifactID(t, artifact.KindProfile, "capability-inference-profile")
	definitionID := testutil.ArtifactID(t, artifact.KindModelDefinition, "capability-inference-definition")
	if _, err := store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/capability/inference-facts",
		Artifacts: []artifact.Descriptor{{ID: profile}, {ID: definitionID}},
	}); err != nil {
		t.Fatal(err)
	}
	inference := testcheck.Must(modelrecipe.InferenceWithModelDefinition(
		manifest.ID, profile, definitionID, recipe.PlacementHost,
		modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
	))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/discovery/capability/inference-candidate", inference); err != nil {
		t.Fatal(err)
	}
	if _, _, err := modelrecipe.Transition(
		ctx, store, "fixture/discovery/capability/inference-validated", inference, recipe.StatusValidated, nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	inferenceVerification := testcheck.Must(modelrecipetest.PublishVerification(
		ctx, store, "fixture/discovery/capability/inference-evidence", inference.ID,
	))(t)
	if _, _, err := modelrecipe.ActivateVerified(
		ctx, store, "fixture/discovery/capability/inference-active", inference, inferenceVerification,
		recipe.EvidenceVerified, "capability catalog inference fixture activation", nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	findInference := func(entries []CatalogEntry) Capability {
		t.Helper()
		for _, entry := range entries {
			for _, capability := range entry.Capabilities {
				if capability.Task == recipe.TaskInference {
					return capability
				}
			}
		}
		t.Fatal("inference capability absent from the catalog")
		return Capability{}
	}
	trusted, _, err := CapabilityCatalog(ctx, store, 100, nil)
	testcheck.NoError(t, err)
	if stale := findInference(trusted).Stale; stale != "" {
		t.Fatalf("policy-bound inference stale = %q, want trusted", stale)
	}
	// Point the recipe's policy alias at an artifact the store does not hold.
	policyAlias := "runtime-policy/v2/" + inference.ID.String()
	truePolicy, supported, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	if err != nil || !supported {
		t.Fatalf("inference runtime policy = (%+v, %t, %v)", truePolicy, supported, err)
	}
	bogus := testutil.ArtifactID(t, artifact.KindProfile, "capability-bogus-policy")
	if _, err := store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/capability/policy-drift",
		Artifacts: []artifact.Descriptor{{ID: bogus}},
		Aliases:   []artifact.AliasBinding{{Name: policyAlias, Target: bogus, Previous: &truePolicy.ID}},
	}); err != nil {
		t.Fatal(err)
	}
	drifted, _, err := CapabilityCatalog(ctx, store, 100, nil)
	testcheck.NoError(t, err)
	if stale := findInference(drifted).Stale; !strings.Contains(stale, "not measured") {
		t.Fatalf("drifted inference stale = %q, want the not-measured report", stale)
	}
	if _, err := store.Commit(ctx, artifact.Batch{
		Key:     "fixture/discovery/capability/policy-restore",
		Aliases: []artifact.AliasBinding{{Name: policyAlias, Target: truePolicy.ID, Previous: &bogus}},
	}); err != nil {
		t.Fatal(err)
	}
	restored, _, err := CapabilityCatalog(ctx, store, 100, nil)
	testcheck.NoError(t, err)
	if stale := findInference(restored).Stale; stale != "" {
		t.Fatalf("restored inference stale = %q, want trusted", stale)
	}
}

// TestCapabilityCatalogForTasksSkipsUnselectedPresence requires a
// task-specific lane to hash only models it can consume. Large inference and
// generation artifacts must not delay a training matrix before being
// discarded by its caller.
func TestCapabilityCatalogForTasksSkipsUnselectedPresence(t *testing.T) {
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)

	forecastModel, forecastLocation := publishCatalogCapability(t, store, "forecast", recipe.TaskForecast)
	tabularModel, tabularLocation := publishCatalogCapability(t, store, "tabular", recipe.TaskTabular)
	memo := NewMemo()
	entries, truncated, err := CapabilityCatalogForTasks(ctx, store, 100, memo, recipe.TaskTabular)
	testcheck.NoError(t, err)
	if truncated {
		t.Fatal("task-scoped catalog reported truncation inside its bound")
	}
	if len(entries) != 1 || entries[0].Model != tabularModel || len(entries[0].Capabilities) != 1 ||
		entries[0].Capabilities[0].Task != recipe.TaskTabular {
		t.Fatalf("entries = %+v, want only model %s tabular", entries, tabularModel)
	}
	if !entries[0].Present || entries[0].Location != tabularLocation {
		t.Fatalf("tabular entry = %+v, want present bytes at %s", entries[0], tabularLocation)
	}
	if _, ok := memo.entries[forecastLocation+"\x00"+artifact.KindTensorSet.String()]; ok {
		t.Fatalf("task-scoped catalog hashed unrelated model %s at %s", forecastModel, forecastLocation)
	}
	if len(memo.entries) != 1 {
		t.Fatalf("memoized identities = %d, want only the selected tabular model", len(memo.entries))
	}
	if _, ok := memo.entries[tabularLocation+"\x00"+artifact.KindTensorSet.String()]; !ok {
		t.Fatalf("task-scoped catalog did not hash selected model %s at %s", tabularModel, tabularLocation)
	}
	if _, _, err := CapabilityCatalogForTasks(ctx, store, 100, memo, recipe.Task("invalid")); err == nil {
		t.Fatal("task-scoped catalog accepted an invalid task")
	}
}

func publishCatalogCapability(
	t *testing.T,
	store *overgodb.Store,
	name string,
	task recipe.Task,
) (artifact.ID, string) {
	t.Helper()
	ctx := t.Context()
	payload := []byte("capability-catalog-" + name + "-weights")
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	location := filepath.Join(store.DataRoots().Models, name+".bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(location), 0o700))
	testcheck.NoError(t, os.WriteFile(location, payload, 0o600))
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:       "fixture/discovery/task-catalog/" + name + "/facts",
		Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{
			Artifact: component, Kind: artifact.LocationFile, Value: location,
		}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(task, manifest.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/discovery/task-catalog/"+name+"/candidate", definition); err != nil {
		t.Fatal(err)
	}
	if _, _, err := modelrecipe.Transition(
		ctx, store, "fixture/discovery/task-catalog/"+name+"/validated", definition, recipe.StatusValidated, nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	verification := testcheck.Must(modelrecipetest.PublishVerification(
		ctx, store, "fixture/discovery/task-catalog/"+name+"/evidence", definition.ID,
	))(t)
	if _, _, err := modelrecipe.ActivateVerified(
		ctx, store, "fixture/discovery/task-catalog/"+name+"/active", definition, verification,
		recipe.EvidenceVerified, "task-scoped capability catalog fixture", nil, nil,
	); err != nil {
		t.Fatal(err)
	}
	return manifest.ID, location
}

// rememberedCatalog is the capability catalog listed given no memo, over the store's own, kept (Remembered).
func rememberedCatalog(ctx context.Context, store *overgodb.Store) ([]CatalogEntry, bool, error) {
	return CapabilityCatalog(ctx, store, 100, nil)
}
