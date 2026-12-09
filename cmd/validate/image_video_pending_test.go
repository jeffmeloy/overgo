package main

import (
	"overgo/internal/artifact"
	"overgo/internal/recipe"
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
