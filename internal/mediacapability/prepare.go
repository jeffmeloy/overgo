package mediacapability

import (
	"context"
	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
)

// PrepareIdentified publishes the capability's source facts and resolves its
// definition with the caller's file identifier. It does not activate a recipe.
func PrepareIdentified(ctx context.Context, store artifact.Repository, path string, task recipe.Task, capability Capability, identify modelartifact.Identifier) (artifact.ID, recipe.Definition, error) {
	if err := ctx.Err(); err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	source, err := capability.Resolve(ctx, path, identify)
	if err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	return PrepareSource(ctx, store, task, source)
}

// PrepareSource publishes the source already identified for a capability.
func PrepareSource(ctx context.Context, store artifact.Repository, task recipe.Task, source Source) (artifact.ID, recipe.Definition, error) {
	var err error
	modelID := source.Inventory.Manifest.ID
	var definition recipe.Definition
	var facts []artifact.Content
	if source.Define != nil {
		definition, facts, err = source.Define(modelID)
	} else {
		definition, err = modelrecipe.CapabilityDefinition(task, modelID)
	}
	if err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	batch, err := source.Inventory.Batch("recipe/facts/" + modelID.String())
	if err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	for _, related := range source.Related {
		relatedBatch, err := related.Batch(batch.Key)
		if err != nil {
			return artifact.ID{}, recipe.Definition{}, err
		}
		batch.Artifacts = append(batch.Artifacts, relatedBatch.Artifacts...)
		batch.Contents = append(batch.Contents, relatedBatch.Contents...)
		batch.Manifests = append(batch.Manifests, relatedBatch.Manifests...)
		batch.Lineage = append(batch.Lineage, relatedBatch.Lineage...)
		batch.Locations = append(batch.Locations, relatedBatch.Locations...)
	}
	batch.Contents = append(batch.Contents, facts...)
	batch.Manifests = append(batch.Manifests, source.Manifests...)
	if err := modelartifact.PreserveRawFileDescriptors(ctx, store, &batch); err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	if err := modelrecipe.PublishFacts(ctx, store, batch); err != nil {
		return artifact.ID{}, recipe.Definition{}, err
	}
	return modelID, definition, nil
}

// ACEStepSource supplies library intake only. The catalog has no music
// executor until the native stages and reference comparison qualify.
func ACEStepSource(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	inventory, err := modelrecipe.ACEStepInventory(ctx, path, identify)
	if err != nil {
		return Source{}, err
	}
	return bindACEStepStages(inventory)
}

func bindACEStepStages(inventory modelartifact.Inventory) (Source, error) {
	bindings, manifests, err := stageBindings(inventory.Manifest, []stageGroup{
		{"plan", "acestep-5Hz-lm-1.7B"}, {"encode", "Qwen3-Embedding-0.6B"}, {"denoise", "acestep-v15-turbo"}, {"decode", "vae"},
	}, false)
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Manifests: manifests, Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		def, err := modelrecipe.GenerationDefinitionWithComponents(modelrecipe.ModuleACEStepPlan, modelID, artifact.ID{}, bindings)
		return def, nil, err
	}}, nil
}
