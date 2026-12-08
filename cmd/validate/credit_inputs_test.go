package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestACellsCreditFollowsWhatItRunsAndReads holds SQA-687 and SQA-688's second half: a cell is credited while what its
// command builds and reads is as it was, and only that. The E4B projection proof runs go test -tags modeltest over
// internal/server, so an edit to its test file, to a file only its tag builds, or to the committed oracle it is
// grounded on stands it again; the guard runs cmd/longform over a committed corpus, so a corpus edit stands the guard
// again and leaves the proof credited; and an edit to a package neither links leaves both credited. The code identity
// had dropped the test verb and the tags and skipped relative inputs, so the first three left the proof's pass standing.
func TestACellsCreditFollowsWhatItRunsAndReads(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root, storeRoot := t.TempDir(), filepath.Join(t.TempDir(), "overgodb-store")
	files := map[string]string{
		"go.mod":                                 "module overgo\n\ngo 1.26\n",
		"internal/server/server.go":              "package server\n\n// Serve serves.\nfunc Serve() int { return 1 }\n",
		"internal/server/tagged.go":              "//go:build modeltest\n\npackage server\n\nconst tagged = 1\n",
		"internal/server/e4b_modalities_test.go": "//go:build modeltest\n\npackage server\n\nimport \"testing\"\n\nfunc TestE4BHTTPModalities(t *testing.T) { _ = tagged }\n",
		protocolOracle:                           "{\"cases\": []}\n",
		"cmd/longform/main.go":                   "package main\n\nfunc main() {}\n",
		guardCorpus:                              "a guard's text\n",
		"internal/latentvideo/bounds.go":         "package latentvideo\n\nconst bound = 1\n",
	}
	for name, content := range files {
		testcheck.WriteTextFile(t, root, name, content)
	}
	model, recipeID := testutil.ArtifactID(t, artifact.KindModel, "credit-inputs"), testutil.ArtifactID(t, artifact.KindRecipe, "credit-inputs")
	proof := ModelValidation{Model: model, ModelName: "e4b", Kind: recipe.TaskProjection, Validation: projectionProof, Recipe: recipeID, Grounding: protocolOracle}
	guard := ModelValidation{Model: model, ModelName: "guarded", Kind: recipe.TaskInference, Validation: guardValidation, Recipe: recipeID, Location: filepath.Join(t.TempDir(), "model")}
	for _, cell := range []ModelValidation{proof, guard} {
		if cellKey(cell) == "" {
			t.Fatalf("the fixture cell %s names no inputs", cell.ModelName)
		}
	}
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	for _, edit := range []struct {
		file                   string
		proofStays, guardStays bool
	}{
		{"internal/server/e4b_modalities_test.go", false, true},
		{"internal/server/tagged.go", false, true},
		{protocolOracle, false, true},
		{guardCorpus, true, false},
		{"internal/latentvideo/bounds.go", true, true},
	} {
		kept := testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot)))(t)
		testcheck.NoError(t, kept.record(proof, false))
		testcheck.NoError(t, kept.record(guard, false))
		files[edit.file] += "\n// edited\n"
		if filepath.Ext(edit.file) != ".go" {
			files[edit.file] = "{\"edited\": true}\n"
		}
		testcheck.WriteTextFile(t, root, edit.file, files[edit.file])
		after := testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot)))(t)
		if got := creditedTo(t, after, proof); got != edit.proofStays {
			t.Errorf("after an edit to %s the E4B proof is credited %t; want %t", edit.file, got, edit.proofStays)
		}
		if got := creditedTo(t, after, guard); got != edit.guardStays {
			t.Errorf("after an edit to %s the guard is credited %t; want %t", edit.file, got, edit.guardStays)
		}
	}
}
