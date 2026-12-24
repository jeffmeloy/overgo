package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"overgo/internal/discovery"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
)

// droppedLoad drops from the page cache every file of the inventories (runrecord.LoadFiles, processmeasure.DropFromPageCache), so
// a measured load starts from none of them resident wherever the work before it left them, and says how many bytes
// those files hold, how many stayed resident through the drop and how many their filesystem stores compressed
// (runrecord.LoadCache, processmeasure.StoredEncoded), which it also says aloud. Where the process's harness
// dropped them itself (servingattempt.LoadDropped), it drops nothing and says nothing: the harness made the one drop
// both arms of its comparison start from, and recorded it.
func droppedLoad(inventories ...modelartifact.Inventory) (runrecord.LoadCache, error) {
	var cache runrecord.LoadCache
	if servingattempt.LoadDropped() {
		return cache, nil
	}
	for _, file := range runrecord.LoadFiles(inventories...) {
		size, resident, err := processmeasure.DropFromPageCache(file)
		if err != nil {
			return runrecord.LoadCache{}, fmt.Errorf("recipe: drop %s from the page cache: %w", file, err)
		}
		encoded, err := processmeasure.StoredEncoded(file)
		if err != nil {
			return runrecord.LoadCache{}, fmt.Errorf("recipe: read how %s is stored: %w", file, err)
		}
		cache.FileBytes, cache.ResidentBytes, cache.EncodedBytes = cache.FileBytes+size, cache.ResidentBytes+resident, cache.EncodedBytes+encoded
	}
	if cache.EncodedBytes != 0 {
		fmt.Fprintf(os.Stderr, "recipe: %d of the %d bytes this load reads are stored compressed, which reads many times slower than plain once memory is short: store the weights uncompressed\n", cache.EncodedBytes, cache.FileBytes)
	}
	return cache, nil
}

// listLoadFiles prints, as JSON, each file a measured load of the model at path reads and its size
// (runrecord.WriteLoadFiles): the files measure drops before its clock (droppedLoad), an inference model's or a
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
	return runrecord.WriteLoadFiles(os.Stdout, runrecord.LoadFiles(inventories...)...)
}
