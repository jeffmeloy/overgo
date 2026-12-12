package main

import (
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

// droppedLoad drops from the page cache every file of the inventories, the files a load of their model reads
// (processmeasure.DropFromPageCache), so a measured load starts from none of them resident wherever the work before it
// left them, and says how many bytes those files hold and how many stayed resident through the drop
// (runrecord.LoadCache). Each file is dropped once.
func droppedLoad(inventories ...modelartifact.Inventory) (runrecord.LoadCache, error) {
	var cache runrecord.LoadCache
	dropped := map[string]bool{}
	for _, inventory := range inventories {
		for _, location := range inventory.Locations {
			if location.Kind != artifact.LocationFile || dropped[location.Value] {
				continue
			}
			dropped[location.Value] = true
			size, resident, err := processmeasure.DropFromPageCache(location.Value)
			if err != nil {
				return runrecord.LoadCache{}, fmt.Errorf("recipe: drop %s from the page cache: %w", location.Value, err)
			}
			cache.FileBytes, cache.ResidentBytes = cache.FileBytes+size, cache.ResidentBytes+resident
		}
	}
	return cache, nil
}
