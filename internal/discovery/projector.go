package discovery

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// ErrNoBytesOnDisk is the refusal of a model, or an activation's component (a projector or a draft), that has no
// recorded bytes on disk: the store names it and this machine does not hold it.
var ErrNoBytesOnDisk = errors.New("discovery: the component has no recorded bytes on disk")

// ActiveProjector resolves the projector bytes a model's active projection
// recipe binds: the file the server loads when its command line names no
// projector, so every launcher (the swap proxy, the desktop launcher, the
// browser lane) serves the modalities the store declares for the model. A
// model without a projection activation serves text only (ok false, no
// error). An activation whose projector bytes are absent or differ from
// the recorded artifact is refused, never served: presence means the
// recorded bytes, as it does for the model itself.
func ActiveProjector(ctx context.Context, store *overgodb.Store, modelID artifact.ID, memo *Memo) (string, bool, error) {
	return activeComponent(ctx, store, modelID, recipe.TaskProjection, recipe.DependencyProjector, memo)
}

// ActiveDraft resolves the draft bytes a model's active speculation recipe
// binds, as ActiveProjector resolves a projector's: the draft the server
// loads when its command line names none, so every launcher speculates
// through the draft the store declares for the model. A model without a
// speculation activation decodes a token a step (ok false, no error).
func ActiveDraft(ctx context.Context, store *overgodb.Store, modelID artifact.ID, memo *Memo) (string, bool, error) {
	return activeComponent(ctx, store, modelID, recipe.TaskSpeculation, recipe.DependencyDraft, memo)
}

// activeComponent resolves the bytes of the role a model's active recipe for task binds.
func activeComponent(
	ctx context.Context, store *overgodb.Store, modelID artifact.ID, task recipe.Task, role recipe.DependencyRole, memo *Memo,
) (path string, found bool, err error) {
	if memo == nil {
		err = Remembered(ctx, store, func(memo *Memo) (err error) {
			path, found, err = activeComponent(ctx, store, modelID, task, role, memo)
			return err
		})
		return path, found, err
	}
	activation, active, err := modelrecipe.ActiveRecord(ctx, store, modelID, task)
	if err != nil {
		return "", false, err
	}
	if !active {
		return "", false, nil
	}
	program, err := modelrecipe.CompileCapability(activation.Definition)
	if err != nil {
		return "", false, err
	}
	componentID, ok := program.Definition().PrimaryDependency(role)
	if !ok {
		return "", false, fmt.Errorf("discovery: the active %s recipe binds no %s", task, role)
	}
	manifest, found, err := store.Manifest(ctx, componentID)
	if err != nil {
		return "", false, err
	}
	if !found {
		return "", false, fmt.Errorf("discovery: %s %s has no manifest in the store", role, componentID)
	}
	location, present, err := presence(ctx, store, store.DataRoots(), manifest, map[string]fileIdentity{}, memo)
	if err != nil {
		return "", false, err
	}
	if !present {
		return "", false, fmt.Errorf("discovery: %s %s for model %s has no recorded bytes on disk (recorded location %q): %w", role, componentID, modelID, location, ErrNoBytesOnDisk)
	}
	return location, true, nil
}
