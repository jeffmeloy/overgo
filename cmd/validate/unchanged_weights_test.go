package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// A warm lookup must still notice new bytes under the old size and mtime.
func TestUnchangedWeightsAreNotRehashed(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "unchanged")
	files := map[string]string{
		"model.safetensors": "declared weights", "config.json": "{}", "README.md": "a model card",
		"text_encoders/encoder.safetensors": "side weights",
	}
	for name, text := range files {
		testcheck.WriteTextFile(t, directory, name, text, 0o600)
	}
	weights := filepath.Join(directory, "model.safetensors")
	model := creditModel(t, store, weights, filepath.Join(directory, "config.json"))
	testcheck.NoError(t, store.Close())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "unchanged")
	bound := func() ModelValidation {
		t.Helper()
		reader := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
		cells := []ModelValidation{{Model: model, ModelName: "unchanged", Recipe: recipeID, Kind: recipe.TaskImageGen, Validation: "image-proof",
			Location: weights, Directory: directory}}
		testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), reader, cells))
		testcheck.NoError(t, reader.Close())
		return cells[0]
	}
	// rewrite gives the file name other bytes of the size its own have, under the modification time it had.
	rewrite := func(name string) {
		t.Helper()
		path := filepath.Join(directory, filepath.FromSlash(name))
		info := testcheck.Must(os.Stat(path))(t)
		other := []byte(files[name])
		for at := range other {
			other[at] ^= 1
		}
		testcheck.NoError(t, os.WriteFile(path, other, 0o600))
		modified := info.ModTime()
		testcheck.NoError(t, os.Chtimes(path, modified, modified))
	}

	first := bound()
	if first.Consumed == "" || first.Withheld != "" {
		t.Fatalf("an unchanged model directory was not judged: consumed %q, withheld %q", first.Consumed, first.Withheld)
	}
	if again := bound(); again.Withheld != "" || again.Consumed != first.Consumed {
		t.Fatalf("unchanged binding: consumed %q, then %q withheld %q",
			first.Consumed, again.Consumed, again.Withheld)
	}
	rewrite("README.md")
	if moved := bound(); moved.Withheld != "" || moved.Consumed == first.Consumed {
		t.Fatalf("a side file whose bytes changed was not read again: consumed %q, then %q withheld %q", first.Consumed, moved.Consumed, moved.Withheld)
	}
	rewrite("model.safetensors")
	if moved := bound(); !strings.Contains(moved.Withheld, weights) {
		t.Fatalf("declared weights whose bytes changed were not read again: withheld %q", moved.Withheld)
	}
}
