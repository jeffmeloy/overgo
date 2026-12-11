package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestUnchangedWeightsAreNotRehashed holds a model directory's binding, as each phase of a measurement binds it in a
// process of its own over the store validate reads, opened for reading, to reading no file an earlier binding read
// while the file's size and modification time are those it was read under: a dry run's binding and a preflight's had
// each read every file a cell consumes, 230.95 GB in 3m24s at fc0a24612 (SQA-756). That no file is read is the
// store's digest memo's own evidence: bytes rewritten under the size and time they were read under are judged as the
// bytes read then, which a binding that read them would not judge them as. A file whose time moves is read again and
// judged by its bytes: a side file's makes the cell another, and a declared component's, bytes its manifest does not
// declare, withholds the cell's credit.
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
	// rewrite gives the file name other bytes of the size its own have, under the modification time it had, or, moved,
	// under a later one.
	rewrite := func(name string, moved bool) {
		t.Helper()
		path := filepath.Join(directory, filepath.FromSlash(name))
		info := testcheck.Must(os.Stat(path))(t)
		other := []byte(files[name])
		for at := range other {
			other[at] ^= 1
		}
		testcheck.NoError(t, os.WriteFile(path, other, 0o600))
		modified := info.ModTime()
		if moved {
			modified = modified.Add(time.Second)
		}
		testcheck.NoError(t, os.Chtimes(path, modified, modified))
	}

	first := bound()
	if first.Consumed == "" || first.Withheld != "" {
		t.Fatalf("an unchanged model directory was not judged: consumed %q, withheld %q", first.Consumed, first.Withheld)
	}
	for name := range files {
		rewrite(name, false)
	}
	if again := bound(); again.Withheld != "" || again.Consumed != first.Consumed {
		t.Fatalf("a binding read again files an earlier one read, of the size and time they were read under: consumed %q, then %q withheld %q",
			first.Consumed, again.Consumed, again.Withheld)
	}
	rewrite("README.md", true)
	if moved := bound(); moved.Withheld != "" || moved.Consumed == first.Consumed {
		t.Fatalf("a side file whose time moved was not read again: consumed %q, then %q withheld %q", first.Consumed, moved.Consumed, moved.Withheld)
	}
	rewrite("model.safetensors", true)
	if moved := bound(); !strings.Contains(moved.Withheld, weights) {
		t.Fatalf("declared weights whose time moved were not read again: withheld %q", moved.Withheld)
	}
}
