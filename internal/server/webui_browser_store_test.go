package server

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Seed a disposable journey store with exact local activations and file references.
// Canonical history and model weights stay in place; browser writes stay private.
func prepareBrowserJourneyStore(ctx context.Context, source, destination string) error {
	store, err := overgodb.OpenReadOnly(source)
	if err != nil {
		return err
	}
	defer store.Close()
	// The data root's catalog is copied whole, past the 256 models it held on 2026-10-31 (discovery.CatalogBound).
	entries, truncated, err := discovery.CapabilityCatalog(ctx, store, discovery.CatalogBound, discovery.LoadMemo(ctx, store))
	if err != nil || truncated {
		return errors.Join(errors.New("browser fixture: incomplete source catalog"), err)
	}
	var pending []artifact.ID
	for _, entry := range entries {
		if !entry.Present || strings.HasPrefix(entry.Location, "remote://") {
			continue
		}
		if _, err := os.Stat(entry.Location); err != nil {
			return fmt.Errorf("browser fixture: local weights %q: %w", entry.Location, err)
		}
		pending = append(pending, entry.Model)
		for _, capability := range entry.Capabilities {
			if capability.Stale != "" {
				continue
			}
			active, found, err := modelrecipe.ActiveRecord(ctx, store, entry.Model, capability.Task)
			if err != nil || !found {
				return errors.Join(fmt.Errorf("browser fixture: activation %s/%s is unavailable", entry.Model, capability.Task), err)
			}
			pending = append(pending, active.Definition.ID, active.Event.ID)
		}
	}
	if len(pending) == 0 {
		return errors.New("browser fixture: no local activated models")
	}
	if memo, found, err := artifact.ResolveAlias(ctx, store, discovery.IdentityEvidenceAlias); err != nil {
		return err
	} else if found {
		pending = append(pending, memo)
	}
	// The Library registers a model against its architecture's registered profile, which an activated definition names
	// only until a profile change republishes the registry: the registry's profiles are copied whole.
	if err := store.VisitAliases(ctx, modelrecipe.RegisteredProfileAliasPrefix, func(alias overgodb.AliasView) error {
		pending = append(pending, alias.Target)
		return nil
	}); err != nil {
		return err
	}
	batch := artifact.Batch{Key: "browser-journey/inputs", ExpectedHead: new(artifact.CommitID)}
	seen := map[artifact.ID]bool{}
	for len(pending) > 0 {
		id := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if seen[id] {
			continue
		}
		seen[id] = true
		descriptor, found, err := store.Artifact(ctx, id)
		if err != nil || !found {
			return errors.Join(fmt.Errorf("browser fixture: missing dependency %s", id), err)
		}
		batch.Artifacts = append(batch.Artifacts, descriptor)
		if content, found, err := artifact.ReadContent(ctx, store, id); err != nil {
			return err
		} else if found {
			batch.Contents = append(batch.Contents, content)
		}
		if manifest, found, err := store.Manifest(ctx, id); err != nil {
			return err
		} else if found {
			batch.Manifests = append(batch.Manifests, manifest)
			for _, component := range manifest.Components {
				pending = append(pending, component.Artifact)
			}
		}
		parents, err := store.Parents(ctx, id)
		if err != nil {
			return err
		}
		batch.Lineage = append(batch.Lineage, parents...)
		for _, parent := range parents {
			pending = append(pending, parent.Parent)
		}
		locations, err := store.RawLocations(ctx, id)
		if err != nil {
			return err
		}
		seenLoc := map[artifact.Location]bool{}
		for _, location := range locations {
			if location.Kind == artifact.LocationFile || location.Kind == artifact.LocationDirectory {
				if _, managed := artifact.ParseManagedLocation(location.Value); !managed {
					continue
				}
			}
			if seenLoc[location] {
				continue
			}
			seenLoc[location] = true
			batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
		}
	}
	// Alias counts are independent of the model catalog size. Walk them once
	// after selecting the closure instead of truncating each artifact's aliases.
	// An alias goes when its target and every artifact its name holds are
	// copied: a runtime policy's is named for its recipe and targets the policy
	// every recipe of a task shares, and one carried for a recipe left behind
	// refused that recipe's registration in the copy, its name already bound.
	if err := store.VisitAliases(ctx, "", func(alias overgodb.AliasView) error {
		if seen[alias.Target] && namesOnly(alias.Name, seen) {
			batch.Aliases = append(batch.Aliases, artifact.AliasBinding{Name: alias.Name, Target: alias.Target})
		}
		return nil
	}); err != nil {
		return err
	}
	// Expose the source data root's role folders beside the private store so
	// copied managed:<role>/<relative> locations resolve to the real weights
	// while all store writes stay isolated in destination.
	srcRoots := store.DataRoots()
	dstBase := filepath.Dir(destination)
	for _, pair := range [][2]string{
		{"models", srcRoots.Models},
		{"checkpoints", srcRoots.Checkpoints},
		{"datasets", srcRoots.Datasets},
		{"references", srcRoots.References()},
	} {
		link := filepath.Join(dstBase, pair[0])
		if _, err := os.Lstat(link); os.IsNotExist(err) {
			if _, statErr := os.Stat(pair[1]); statErr == nil {
				if symErr := os.Symlink(pair[1], link); symErr != nil {
					return symErr
				}
			}
		}
	}
	// The destination is a store of the journey's own, which opening alone no longer starts (c4af5a1b6).
	private, err := overgodb.Create(destination)
	if err != nil {
		return err
	}
	defer private.Close()
	if head, _ := private.Head(); head.Valid() {
		return errors.New("browser fixture: destination already contains history")
	}
	_, err = artifact.CommitBatch(ctx, private, batch)
	return err
}

// namesOnly says whether every artifact identity name holds, between its slashes and dots, is in copied.
func namesOnly(name string, copied map[artifact.ID]bool) bool {
	for _, part := range strings.FieldsFunc(name, func(r rune) bool { return r == '/' || r == '.' }) {
		if id, err := artifact.ParseID(part); err == nil && !copied[id] {
			return false
		}
	}
	return true
}

func TestBrowserJourneyStoreIsolation(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	source := roots.Store
	payload := []byte("browser fixture shared weights")
	weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weights}}))(t)
	location := filepath.Join(roots.Models, "weights.bin")
	testcheck.NoError(t, os.WriteFile(location, payload, 0o600))
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key: "browser-fixture/model", Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{Artifact: weights, Kind: artifact.LocationFile, Value: location}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, manifest.ID))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "browser-fixture/active", definition))
	unrelated := testutil.ArtifactID(t, artifact.KindEvidence, "unrelated historical result")
	testutil.PublishArtifact(t, store, unrelated)
	// A registered profile no activated definition names: the registry republished after the model's activation.
	registered := testutil.ArtifactID(t, artifact.KindProfile, "republished registered profile")
	testutil.PublishArtifact(t, store, registered)
	registeredAlias := modelrecipe.RegisteredProfileAliasPrefix + "fixture"
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key: "browser-fixture/registry", Aliases: []artifact.AliasBinding{{Name: registeredAlias, Target: registered}},
	}); err != nil {
		t.Fatal(err)
	}
	aliasBatch := artifact.Batch{Key: "browser-fixture/many-aliases"}
	for index := range laneCatalogLimit + 1 {
		aliasBatch.Aliases = append(aliasBatch.Aliases, artifact.AliasBinding{Name: fmt.Sprintf("browser-fixture/alias/%d", index), Target: manifest.ID})
	}
	// A binding named for an artifact the copy leaves out, to an artifact it copies, as a runtime policy is named for
	// its recipe and targets the policy every recipe of its task shares.
	uncopied := testutil.ArtifactID(t, artifact.KindRecipe, "a recipe of a model the copy leaves out")
	namedForUncopied := "browser-fixture/named/" + uncopied.String()
	aliasBatch.Aliases = append(aliasBatch.Aliases, artifact.AliasBinding{Name: namedForUncopied, Target: manifest.ID})
	if _, err := artifact.CommitBatch(ctx, store, aliasBatch); err != nil {
		t.Fatal(err)
	}
	memo := discovery.NewMemo()
	if entries, truncated, err := discovery.CapabilityCatalog(ctx, store, laneCatalogLimit, memo); err != nil || truncated || len(entries) != 1 || !entries[0].Present {
		t.Fatalf("source fixture: %v %v", entries, err)
	}
	testcheck.NoError(t, discovery.PublishMemo(ctx, store, memo))
	before, sequence := store.Head()
	memoID, found, err := artifact.ResolveAlias(ctx, store, discovery.IdentityEvidenceAlias)
	if err != nil || !found {
		t.Fatalf("source identity memo: %v", err)
	}
	destination := dataroot.ForBase(t.TempDir()).Store
	testcheck.NoError(t, prepareBrowserJourneyStore(ctx, source, destination))
	private := overgodbtest.Create(t, destination)
	aliases := 0
	if err := private.VisitAliases(ctx, "browser-fixture/alias/", func(alias overgodb.AliasView) error {
		if alias.Target != manifest.ID {
			return errors.New("copied alias changed target")
		}
		aliases++
		return nil
	}); err != nil || aliases != laneCatalogLimit+1 {
		t.Fatalf("aliases truncated or changed: %d %v", aliases, err)
	}
	active, found, err := modelrecipe.ActiveRecord(ctx, private, manifest.ID, recipe.TaskForecast)
	if err != nil || !found || active.Definition.ID != definition.ID {
		t.Fatalf("exact activation did not survive: %+v %v", active, err)
	}
	if _, found, err := private.Artifact(ctx, unrelated); err != nil || found {
		t.Fatalf("unrelated history copied: %t %v", found, err)
	}
	if _, found, err := artifact.ResolveAlias(ctx, private, namedForUncopied); err != nil || found {
		t.Fatalf("a binding named for an artifact the copy left out was copied: %t %v", found, err)
	}
	if copied, found, err := artifact.ResolveAlias(ctx, private, registeredAlias); err != nil || !found || copied != registered {
		t.Fatalf("the registered profile the Library registers against was not copied: %s %v", copied, err)
	}
	if copied, found, err := artifact.ResolveAlias(ctx, private, discovery.IdentityEvidenceAlias); err != nil || !found || copied != memoID {
		t.Fatalf("exact digest memo was not reused: %s %v", copied, err)
	}
	locations, err := private.Locations(ctx, weights)
	if err != nil || len(locations) != 1 {
		t.Fatalf("weights were relocated: %v %v", locations, err)
	}
	wantInfo, wantErr := os.Stat(location)
	gotInfo, gotErr := os.Stat(locations[0].Value)
	if wantErr != nil || gotErr != nil || !os.SameFile(wantInfo, gotInfo) {
		t.Fatalf("weights were relocated: got %q (%v), want same file as %q (%v)", locations[0].Value, gotErr, location, wantErr)
	}
	if stored, err := private.HasContent(ctx, weights); err != nil || stored {
		t.Fatalf("weights were copied into store content: %t %v", stored, err)
	}
	mutation := testutil.ArtifactID(t, artifact.KindModel, "private browser declaration")
	testutil.PublishArtifact(t, private, mutation)
	testcheck.NoError(t, private.Close())
	reopened := overgodbtest.OpenReadOnly(t, destination)
	if _, found, err := reopened.Artifact(ctx, mutation); err != nil || !found {
		t.Fatalf("private result did not survive reopen: %t %v", found, err)
	}
	if err := prepareBrowserJourneyStore(ctx, source, destination); err == nil {
		t.Fatal("populated destination accepted")
	}
	if err := prepareBrowserJourneyStore(ctx, source, source); err == nil {
		t.Fatal("source accepted as destination")
	}
	freshSource := overgodbtest.OpenReadOnly(t, source)
	if after, afterSequence := freshSource.Head(); after != before || afterSequence != sequence {
		t.Fatal("browser preparation or mutation changed source history")
	}
	if _, found, err := freshSource.Artifact(ctx, mutation); err != nil || found {
		t.Fatalf("browser fixture leaked into source: %t %v", found, err)
	}
}
