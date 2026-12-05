package main

import (
	"errors"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// mediaPending lists the media capabilities and inactive media recipes put
// into the shared store before the frozen image-video inventory recorded
// them, each addition under the finding that names it. The inventory's
// acceptance sets exactly these aside until their owner freezes them.
type mediaPending struct {
	Additions []mediaAddition `json:"additions"`
}

// mediaAddition is one lane's capabilities and inactive recipes the
// inventory has not frozen yet, with why and whose freezing them is.
type mediaAddition struct {
	Finding  string               `json:"finding"`
	Owner    string               `json:"owner"`
	Reason   string               `json:"reason"`
	Cells    []mediaPendingCell   `json:"cells"`
	Inactive []imageVideoInactive `json:"inactive,omitempty"`
}

type mediaPendingCell struct {
	Model  artifact.ID `json:"model"`
	Task   recipe.Task `json:"task"`
	Recipe artifact.ID `json:"recipe"`
}

func loadMediaPending(root string) (mediaPending, error) {
	var value mediaPending
	if err := jsonfile.DecodeStrict(filepath.Join(root, "cmd/validate/testdata/media_pending.json"), &value); err != nil {
		return value, err
	}
	for _, addition := range value.Additions {
		if addition.Finding == "" || addition.Owner == "" || addition.Reason == "" {
			return value, errors.New("media pending: an addition names its finding, owner and reason")
		}
	}
	return value, nil
}

// listed gathers what every addition lists.
func listed[T any](p mediaPending, of func(mediaAddition) []T) []T {
	var all []T
	for _, addition := range p.Additions {
		all = append(all, of(addition)...)
	}
	return all
}

// cells are every addition's pending capabilities.
func (p mediaPending) cells() []mediaPendingCell {
	return listed(p, func(addition mediaAddition) []mediaPendingCell { return addition.Cells })
}

// inactive are every addition's pending inactive recipes.
func (p mediaPending) inactive() []imageVideoInactive {
	return listed(p, func(addition mediaAddition) []imageVideoInactive { return addition.Inactive })
}

// pends reports whether the capability is a pending addition.
func (p mediaPending) pends(model artifact.ID, task recipe.Task, definition artifact.ID) bool {
	return slices.Contains(p.cells(), mediaPendingCell{Model: model, Task: task, Recipe: definition})
}

// catalogEntries removes the pending capabilities from catalog entries and
// drops an entry left with none.
func (p mediaPending) catalogEntries(entries []discovery.CatalogEntry) []discovery.CatalogEntry {
	result := make([]discovery.CatalogEntry, 0, len(entries))
	for _, entry := range entries {
		entry.Capabilities = slices.DeleteFunc(slices.Clone(entry.Capabilities), func(capability discovery.Capability) bool {
			return p.pends(entry.Model, capability.Task, capability.Recipe)
		})
		if len(entry.Capabilities) > 0 {
			result = append(result, entry)
		}
	}
	return result
}

// TestMediaPendingAdditions validates every pending addition by its recorded
// immutable identities against the frozen inventory and committed recipe/model
// artifacts without scanning the live mutable catalog (SQA-619).
func TestMediaPendingAdditions(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	pending := testcheck.Must(loadMediaPending(root))(t)
	inventory := testcheck.Must(loadFrozenMediaInventory(root))(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	store := overgodbtest.OpenReadOnly(t, retainedReferenceStore(roots.Store))
	for _, cell := range pending.cells() {
		if !slices.Contains(inventory.Tasks, cell.Task) {
			t.Errorf("pending %s/%s is not a media task", cell.Model, cell.Task)
		}
		if slices.ContainsFunc(inventory.Cells, func(frozen imageVideoInventoryCell) bool {
			return frozen.Model == cell.Model && frozen.Task == cell.Task && frozen.Recipe == cell.Recipe
		}) {
			t.Errorf("pending %s/%s is frozen now; remove it from media_pending.json", cell.Model, cell.Task)
		}
		if _, found, err := store.Artifact(t.Context(), cell.Model); err != nil || !found {
			t.Errorf("pending model %s absent from store: found=%t err=%v", cell.Model, found, err)
		}
		definition, err := recipe.RequireDefinition(t.Context(), store, cell.Recipe)
		if err != nil {
			t.Errorf("pending recipe %s absent from store: %v", cell.Recipe, err)
			continue
		}
		if definition.Task != cell.Task {
			t.Errorf("pending recipe %s task %q differs from listed %q", cell.Recipe, definition.Task, cell.Task)
		}
	}
	for _, inactive := range pending.inactive() {
		if slices.ContainsFunc(inventory.Inactive, func(frozen imageVideoInactive) bool { return frozen.Recipe == inactive.Recipe }) {
			t.Errorf("pending inactive %s is frozen now; remove it from media_pending.json", inactive.Recipe)
		}
		if inactive.Status == recipe.StatusActive {
			t.Errorf("pending inactive %s lists active status", inactive.Recipe)
		}
		definition, err := recipe.RequireDefinition(t.Context(), store, inactive.Recipe)
		if err != nil {
			t.Errorf("pending inactive recipe %s absent from store: %v", inactive.Recipe, err)
			continue
		}
		if !slices.Contains(inventory.Tasks, definition.Task) {
			t.Errorf("pending inactive recipe %s task %q is not a media task", inactive.Recipe, definition.Task)
		}
	}
}
