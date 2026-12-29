//go:build modeltest

package modelintake

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/model"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
)

// BridgeWeights holds the four groups of the mixed state translator. Only
// the evaluation build can open it. Neither base is registered or activated.
type BridgeWeights struct {
	Parent, Compact, Terminal, Means safetensors.F32Catalog
}

// OpenStateBridge checks both base identities and every pinned release file.
func OpenStateBridge(ctx context.Context, path string, source, target artifact.ID) (BridgeWeights, error) {
	base, err := PrepareInferenceCandidate(ctx, nil, path, SessionOverride{}, recipe.ResidencyHybridNative)
	if err != nil {
		return BridgeWeights{}, err
	}
	if base.Inventory.Manifest.ID != target {
		return BridgeWeights{}, fmt.Errorf("bridge target: %w", artifact.ErrContentMismatch)
	}
	adapters, err := prepareAdapters(ctx, base, adapterReleases)
	if err != nil {
		return BridgeWeights{}, err
	}
	var chosen *adapterCandidate
	for i, a := range adapters {
		if a.pin.Files["bridge/compact.safetensors"] == "" {
			continue
		}
		for _, dep := range a.definition.Dependencies {
			if dep.Role == recipe.DependencyModel && dep.Slot == 1 && dep.Artifact == source {
				if chosen != nil {
					return BridgeWeights{}, errors.New("multiple bridges for this pair")
				}
				chosen = &adapters[i]
			}
		}
	}
	if chosen == nil {
		return BridgeWeights{}, fmt.Errorf("no mixed state bridge for this source: %w", artifact.ErrContentMismatch)
	}
	var w BridgeWeights
	for _, group := range []struct {
		name string
		dst  *safetensors.F32Catalog
	}{
		{"bridge/parent.safetensors", &w.Parent}, {"bridge/compact.safetensors", &w.Compact},
		{"bridge/h.safetensors", &w.Terminal}, {"constants/population_means.safetensors", &w.Means},
	} {
		*group.dst, err = chosen.readWeights(group.name)
		if err != nil {
			return BridgeWeights{}, err
		}
	}
	return w, nil
}

// BridgeHeadOrder reuses the source conversion's permutation for both
// the value channels in the convolution and each head's state matrix.
func BridgeHeadOrder(spec model.Spec) ([]uint32, error) {
	axes, err := adapterAxes(spec)
	if err != nil {
		return nil, err
	}
	return axes.GroupedHead, nil
}
