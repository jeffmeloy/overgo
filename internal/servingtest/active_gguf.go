// Package servingtest opens fixtures through the real recipe lifecycle.
package servingtest

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/envsetting"
	"overgo/internal/gguf"
	"overgo/internal/hfconvert"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pathidentity"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// ModelMemo shares the lane's file identities across private activations.
// A direct test without the lane handoff starts cold and remembers its own reads.
var ModelMemo = sync.OnceValues(func() (*discovery.Memo, error) {
	path := envsetting.Neutral(discovery.MemoEnvironment, "a stat miss reads the same weights directly")
	if path == "" {
		return discovery.NewMemo(), nil
	}
	store, err := overgodb.OpenReadOnly(path)
	if err != nil {
		return nil, err
	}
	memo := discovery.LoadMemo(context.Background(), store)
	return memo, errors.Join(memo.Unread(), store.Close())
})

// ResolveActiveGGUFWithPolicy resolves a serving fixture with exact session and residency identity.
func ResolveActiveGGUFWithPolicy(
	t testing.TB,
	path string,
	placement recipe.Placement,
	session modelrecipe.DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) (modelrecipe.LoadedProgram, error) {
	t.Helper()
	realPath, err := pathidentity.Canonical(path)
	if err != nil {
		return modelrecipe.LoadedProgram{}, err
	}
	var (
		roots dataroot.Roots
		store *overgodb.Store
	)
	// A test binary the live root is refused to holds none (dataroot.Held), and resolves the fixture in a root of its own.
	liveRoots, held, err := dataroot.Held()
	if err != nil {
		t.Fatal(err)
	}
	if held && liveRoots.Store != "" {
		base := testcheck.Must(pathidentity.Canonical(filepath.Dir(liveRoots.Store)))(t)
		if pathidentity.Within(base, realPath) {
			roots, store = overgodbtest.ScratchDataRoot(t, base)
		}
	}
	if store == nil {
		roots, store = overgodbtest.DataRoot(t)
	}
	staged := overgodbtest.StageModel(t, roots, realPath)
	ctx := t.Context()
	inventory, err := publishActiveGGUF(ctx, store, staged, placement, session, residency)
	if err != nil {
		return modelrecipe.LoadedProgram{}, err
	}
	// Resolution opens the staged files publication hashed: a shard still at the path and of the size publication
	// recorded is claimed from its inventory, not hashed again, and the program carries the claims, which its open
	// proves before serving (modelrecipe.LoadedProgram.Take). Any other input is hashed.
	return modelrecipe.ResolveClaimedGGUF(ctx, store, staged, hfconvert.OpenDirectory, inventory.Claim)
}

// PublishActiveGGUFWithPolicy provisions one verified serving recipe.
func PublishActiveGGUFWithPolicy(
	ctx context.Context,
	store artifact.Repository,
	path string,
	placement recipe.Placement,
	session modelrecipe.DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) error {
	_, err := publishActiveGGUF(ctx, store, path, placement, session, residency)
	return err
}

// publishActiveGGUF is PublishActiveGGUFWithPolicy returning the inventory it hashed.
func publishActiveGGUF(
	ctx context.Context,
	store artifact.Repository,
	path string,
	placement recipe.Placement,
	session modelrecipe.DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) (modelartifact.Inventory, error) {
	file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	inventory, err := modelartifact.FromGGUF(file, artifact.KindModel)
	if err != nil {
		return modelartifact.Inventory{}, errors.Join(err, file.Close())
	}
	spec, err := model.ReadSpec(file)
	if err != nil {
		return modelartifact.Inventory{}, errors.Join(err, file.Close())
	}
	profile := spec.Profile()
	profileDocument, err := modelrecipe.NewProfileDocument(profile)
	if err != nil {
		return modelartifact.Inventory{}, errors.Join(err, file.Close())
	}
	document, err := modelrecipe.NewModelDefinitionDocument(profileDocument, inventory.TensorInventory, spec)
	closeErr := file.Close()
	if err != nil || closeErr != nil {
		return modelartifact.Inventory{}, errors.Join(err, closeErr)
	}
	resolved, err := document.Resolve(profileDocument, inventory.TensorInventory)
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	prefix := "fixture/serving/" + inventory.Manifest.ID.String()
	if err := modelrecipe.PublishResolvedModelDefinition(ctx, store, inventory, resolved); err != nil {
		return modelartifact.Inventory{}, err
	}
	definition, err := modelrecipe.InferenceWithModelDefinition(
		inventory.Manifest.ID, profileDocument.ID, document.ID, placement,
		session, residency,
	)
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	return inventory, modelrecipetest.PublishActivation(ctx, store, prefix, definition)
}
