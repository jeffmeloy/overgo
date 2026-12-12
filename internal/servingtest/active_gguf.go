// Package servingtest opens fixtures through the real recipe lifecycle.
package servingtest

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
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
)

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
	if liveRoots, resolveErr := dataroot.Resolve(); resolveErr == nil && liveRoots.Store != "" {
		if base, baseErr := pathidentity.Canonical(filepath.Dir(liveRoots.Store)); baseErr == nil {
			if rel, relErr := filepath.Rel(base, realPath); relErr == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
				roots, store = overgodbtest.ScratchDataRoot(t, base)
			}
		}
	}
	if store == nil {
		roots, store = overgodbtest.DataRoot(t)
	}
	staged := overgodbtest.StageModel(t, roots, realPath)
	ctx := t.Context()
	if err := PublishActiveGGUFWithPolicy(ctx, store, staged, placement, session, residency); err != nil {
		return modelrecipe.LoadedProgram{}, err
	}
	return modelrecipe.ResolveActiveGGUF(ctx, store, path, hfconvert.OpenDirectory)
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
	file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
	if err != nil {
		return err
	}
	inventory, err := modelartifact.FromGGUF(file, artifact.KindModel)
	if err != nil {
		_ = file.Close()
		return err
	}
	spec, err := model.ReadSpec(file)
	if err != nil {
		_ = file.Close()
		return err
	}
	profile := spec.Profile()
	profileDocument, err := modelrecipe.NewProfileDocument(profile)
	if err != nil {
		_ = file.Close()
		return err
	}
	document, err := modelrecipe.NewModelDefinitionDocument(profileDocument, inventory.TensorInventory, spec)
	closeErr := file.Close()
	if err != nil || closeErr != nil {
		return errors.Join(err, closeErr)
	}
	resolved, err := document.Resolve(profileDocument, inventory.TensorInventory)
	if err != nil {
		return err
	}
	prefix := "fixture/serving/" + inventory.Manifest.ID.String()
	if err := modelrecipe.PublishResolvedModelDefinition(ctx, store, inventory, resolved); err != nil {
		return err
	}
	definition, err := modelrecipe.InferenceWithModelDefinition(
		inventory.Manifest.ID, profileDocument.ID, document.ID, placement,
		session, residency,
	)
	if err != nil {
		return err
	}
	return modelrecipetest.PublishActivation(ctx, store, prefix, definition)
}
