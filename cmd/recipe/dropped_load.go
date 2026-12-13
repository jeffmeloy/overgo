package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
)

// loadFiles are the files of the inventories, the files a load of their model reads, each once, in the order the
// inventories list them.
func loadFiles(inventories ...modelartifact.Inventory) []string {
	var files []string
	listed := map[string]bool{}
	for _, inventory := range inventories {
		for _, location := range inventory.Locations {
			if location.Kind == artifact.LocationFile && !listed[location.Value] {
				listed[location.Value] = true
				files = append(files, location.Value)
			}
		}
	}
	return files
}

// droppedLoad drops from the page cache every file of the inventories (loadFiles, processmeasure.DropFromPageCache), so
// a measured load starts from none of them resident wherever the work before it left them, and says how many bytes
// those files hold and how many stayed resident through the drop (runrecord.LoadCache). Where the process's harness
// dropped them itself (servingattempt.LoadDropped), it drops nothing and says nothing: the harness made the one drop
// both arms of its comparison start from, and recorded it.
func droppedLoad(inventories ...modelartifact.Inventory) (runrecord.LoadCache, error) {
	var cache runrecord.LoadCache
	if servingattempt.LoadDropped() {
		return cache, nil
	}
	for _, file := range loadFiles(inventories...) {
		size, resident, err := processmeasure.DropFromPageCache(file)
		if err != nil {
			return runrecord.LoadCache{}, fmt.Errorf("recipe: drop %s from the page cache: %w", file, err)
		}
		cache.FileBytes, cache.ResidentBytes = cache.FileBytes+size, cache.ResidentBytes+resident
	}
	return cache, nil
}

// listLoadFiles prints, as JSON, each file a measured load of the model at path reads and its size
// (runrecord.RestorationInput): the files measure drops before its clock (droppedLoad), an inference model's or a
// capability's with the inventories its capability resolves beside it, so a restoration control's harness drops the
// same files before each of its arms. It loads no model.
func listLoadFiles(ctx context.Context, repository, path string, task recipe.Task, capability mediacapability.Capability, known bool) error {
	var inventories []modelartifact.Inventory
	switch {
	case task == recipe.TaskInference:
		inventory, _, _, err := measuredInventory(ctx, repository, path)
		if err != nil {
			return err
		}
		inventories = []modelartifact.Inventory{inventory}
	case !known || capability.Resolve == nil:
		return fmt.Errorf("task %q has no registered runtime to name the files its load reads", task)
	default:
		store, err := overgodb.Open(repository)
		if err != nil {
			return err
		}
		source, err := discovery.Identified(ctx, store, path, capability.Resolve)
		if err = errors.Join(err, store.Close()); err != nil {
			return err
		}
		inventories = append([]modelartifact.Inventory{source.Inventory}, source.Related...)
	}
	var inputs []runrecord.RestorationInput
	for _, file := range loadFiles(inventories...) {
		info, err := os.Stat(file)
		if err != nil {
			return fmt.Errorf("recipe: a file the load reads: %w", err)
		}
		inputs = append(inputs, runrecord.RestorationInput{Path: file, Bytes: uint64(info.Size())})
	}
	return json.NewEncoder(os.Stdout).Encode(inputs)
}
