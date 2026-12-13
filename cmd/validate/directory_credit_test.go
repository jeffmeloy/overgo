package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAnUnchangedModelDirectoryKeepsItsCredit holds a capability model's cell to every file its directory holds
// (SQA-755). A real model's checkout holds files its manifest does not declare, a README, its training command, a side
// weights file: while none changes, each binding, as each process of a retried cycle binds it, finds the same consumed
// digest, so the cell keeps its key and its credit, and the plan the cycle's obligations are read from is the same, so
// its phases resume; adding or editing such a file makes it another cell. Each such directory had been answered by a
// fresh nonce, so none of the 23 directory capability models measured resumed a cell or a phase.
func TestAnUnchangedModelDirectoryKeepsItsCredit(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "capability")
	write := func(name, text string) {
		t.Helper()
		testcheck.WriteTextFile(t, directory, name, text, 0o600)
	}
	write("model.safetensors", "weights")
	write("config.json", "{}")
	write("README.md", "a model card")
	write("training-command.json", `{"steps":1}`)
	write("text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "side weights")
	write(".git/logs/HEAD", "checkout")
	model := creditModel(t, store, filepath.Join(directory, "model.safetensors"), filepath.Join(directory, "config.json"))
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "capability")
	bound := func() Selected {
		t.Helper()
		cells := []ModelValidation{{Model: model, ModelName: "capability", Recipe: recipeID, Kind: recipe.TaskImageGen, Validation: "image-proof",
			Location: filepath.Join(directory, "model.safetensors"), Directory: directory}}
		testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), store, cells))
		return Selected{ModelValidation: cells[0], Reason: "activated"}
	}
	planned := func(cell Selected) []byte {
		t.Helper()
		return testcheck.Must(json.Marshal(cell))(t)
	}
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	credited := func(cell Selected) bool {
		t.Helper()
		return creditedTo(t, testcheck.Must(openCellCredit(path, "store", codeOf("code")))(t), cell.ModelValidation)
	}

	first := bound()
	if first.Consumed == "" || bytes.Contains(planned(first), []byte(`"withheld"`)) {
		t.Fatalf("an unchanged model directory was not judged: %s", planned(first))
	}
	testcheck.NoError(t, testcheck.Must(openCellCredit(path, "store", codeOf("code")))(t).record(first.ModelValidation, false))
	again := bound()
	if again.Consumed != first.Consumed || cellKey(again.ModelValidation) != cellKey(first.ModelValidation) || !bytes.Equal(planned(again), planned(first)) {
		t.Fatalf("an unchanged model directory bound as another cell: consumed %q then %q", first.Consumed, again.Consumed)
	}
	if !credited(again) {
		t.Fatal("an unchanged model directory lost its credit to the next binding")
	}
	write(".git/logs/HEAD", "checkout and a pull")
	if !credited(bound()) {
		t.Error("a changed git log cost the model's credit")
	}

	for name, change := range map[string]struct{ file, text string }{
		"an added file":            {"added.bin", "new"},
		"an edited README":         {"README.md", "a longer model card"},
		"an edited command":        {"training-command.json", `{"steps":2}`},
		"an edited side weights":   {"text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "other side weights"},
		"an edited declared input": {"config.json", `{"do_resize":true}`},
	} {
		before, err := os.ReadFile(filepath.Join(directory, change.file))
		added := errors.Is(err, fs.ErrNotExist)
		if !added {
			testcheck.NoError(t, err)
		}
		write(change.file, change.text)
		changed := bound()
		if changed.Consumed == first.Consumed || cellKey(changed.ModelValidation) == cellKey(first.ModelValidation) || bytes.Equal(planned(changed), planned(first)) || credited(changed) {
			t.Errorf("%s kept the model's cell and its credit", name)
		}
		if added {
			testcheck.NoError(t, os.Remove(filepath.Join(directory, change.file)))
		} else {
			write(change.file, string(before))
		}
		if restored := bound(); restored.Consumed != first.Consumed || !credited(restored) {
			t.Errorf("undoing %s did not bring the model's credit back", name)
		}
	}
}
