package main

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// retireOrphan retires an activation whose own trust check fails: the
// positional argument is the model artifact ID the stale alias binds,
// because an orphaned identity no longer resolves from any file.
func retireOrphan(repository, modelID string, task recipe.Task, reason string) error {
	model, err := artifact.ParseID(modelID)
	if err != nil {
		return errors.Join(errors.New("retire-orphan takes the model artifact ID, not a path"), err)
	}
	revision, err := modelintake.CleanRevision(context.Background())
	if err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	var bound func(path string) (artifact.ID, error)
	if task != recipe.TaskTraining {
		bound = func(path string) (artifact.ID, error) {
			inventory, err := taskModelInventory(context.Background(), store, path, task)
			if err != nil {
				return artifact.ID{}, err
			}
			return inventory.Manifest.ID, nil
		}
	}
	if err := modelrecipe.RetireOrphanedActivation(context.Background(), store, model, task, revision, reason, bound); err != nil {
		return err
	}
	fmt.Printf("retired orphaned %s activation for %s\n", task, model)
	return nil
}
