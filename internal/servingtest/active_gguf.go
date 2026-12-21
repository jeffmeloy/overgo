// Package servingtest opens fixtures through the real recipe lifecycle.
package servingtest

import (
	"context"
	"errors"
	"log"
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
	var store *overgodb.Store
	staged := realPath
	// A test binary the live root is refused to holds none (dataroot.Held), and resolves the fixture in a root of its own.
	liveRoots, held, err := dataroot.Held()
	if err != nil {
		t.Fatal(err)
	}
	if held && liveRoots.Store != "" {
		// A scratch store reads the source root directly. Keep its paths so
		// directory views and individual shards use their recorded names.
		base := testcheck.Must(pathidentity.Canonical(filepath.Dir(liveRoots.Store)))(t)
		if _, managed, err := artifact.EncodeManagedLocation(dataroot.Roots{Source: base}, realPath); err != nil {
			return modelrecipe.LoadedProgram{}, err
		} else if managed {
			_, store = overgodbtest.ScratchDataRoot(t, base)
		}
	}
	if store == nil {
		var roots dataroot.Roots
		roots, store = overgodbtest.DataRoot(t)
		staged = overgodbtest.StageModel(t, roots, realPath)
	}
	ctx := t.Context()
	inventory, err := publishActiveGGUF(ctx, store, staged, realPath, placement, session, residency)
	if err != nil {
		return modelrecipe.LoadedProgram{}, err
	}
	// Resolve with the published inventory. The loader proves the claims
	// before serving (modelrecipe.LoadedProgram.Take).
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
	_, err := publishActiveGGUF(ctx, store, path, path, placement, session, residency)
	return err
}

// publishActiveGGUF returns the inventory used to publish a fixture.
func publishActiveGGUF(
	ctx context.Context,
	store artifact.Repository,
	path, source string,
	placement recipe.Placement,
	session modelrecipe.DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) (modelartifact.Inventory, error) {
	memo, err := ModelMemo()
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	claim := memo.Claim
	if path != source {
		// StageModel links each shard under its own basename. A link may
		// claim the original only while both names refer to the same file.
		claim = func(shard string) (artifact.ID, uint64, bool) {
			original := filepath.Join(filepath.Dir(source), filepath.Base(shard))
			if same, err := pathidentity.Same(original, shard); err != nil {
				log.Printf("serving fixture: checking staged shard directly: %v", err)
			} else if same {
				return memo.Claim(original)
			}
			return memo.Claim(shard)
		}
	}
	file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	inventory, err := modelartifact.FromGGUFContext(ctx, file, artifact.KindModel, claim)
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
