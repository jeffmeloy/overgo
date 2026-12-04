package modelintake

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestProjectionFactsPublicationBindsCompleteCandidate(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	inventory := func(kind artifact.Kind, name string) modelartifact.Inventory {
		t.Helper()
		weights := testutil.ArtifactID(t, artifact.KindTensorSet, name)
		manifest := testcheck.Must(artifact.NewManifest(kind, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weights}}))(t)
		tensors := testcheck.Must(modelartifact.NewTensorInventoryDocument(manifest.ID, modelartifact.TensorFormatGGUF, []modelartifact.TensorFact{{Name: "weight", Shape: []uint64{1}, Storage: "f32", Bytes: 4}}))(t)
		return modelartifact.Inventory{Manifest: manifest, TensorInventory: tensors, Components: []artifact.Descriptor{{ID: weights}}}
	}
	model, media := inventory(artifact.KindModel, "language"), inventory(artifact.KindProjector, "media")
	makeCandidate := func(policy, source string) ProjectionCandidate {
		t.Helper()
		config := testcheck.Must(modelartifact.NewModelConfigDocument(model.Manifest.ID, nil, &modelartifact.GenerationEssentials{ImageAttention: policy}, []modelartifact.ConfigSource{{Name: "config.json", SHA256: strings.Repeat(source, 64)}}))(t)
		processor := testcheck.Must((projector.MediaPreprocessProfile{Version: artifact.InitialDocumentVersion}).BindModelConfig(config))(t)
		definition := testcheck.Must(modelrecipe.ProjectionDefinition(model.Manifest.ID, media.Manifest.ID, processor.ID, recipe.DataImage))(t)
		return ProjectionCandidate{Model: model, Projector: media, Processor: &processor, Config: &config, Definition: definition, Media: []recipe.DataKind{recipe.DataImage}}
	}
	first, changed := makeCandidate("causal", "a"), makeCandidate("vision", "b")
	for _, candidate := range []ProjectionCandidate{first, changed} {
		testcheck.NoError(t, RegisterProjectionCandidate(t.Context(), store, candidate))
	}
	before, sequence := store.Head()
	for _, candidate := range []ProjectionCandidate{first, changed} {
		testcheck.NoError(t, RegisterProjectionCandidate(t.Context(), store, candidate))
		if _, err := recipe.RequireDefinition(t.Context(), store, candidate.Definition.ID); err != nil {
			t.Fatal(err)
		}
	}
	if after, n := store.Head(); after != before || n != sequence {
		t.Fatal("exact candidate replay mutated store")
	}
	// A location is a fact too. Relocation must not reuse a different batch's key.
	moved := changed
	movedDir := filepath.Join(roots.Models, "moved-projection")
	testcheck.NoError(t, os.MkdirAll(movedDir, 0o700))
	moved.Model.Locations = []artifact.Location{{Artifact: model.Manifest.ID, Kind: artifact.LocationDirectory, Value: movedDir}}
	testcheck.NoError(t, RegisterProjectionCandidate(t.Context(), store, moved))
}
