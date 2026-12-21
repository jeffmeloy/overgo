package main

import (
	"cmp"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingworkflow"
)

// TestACellsCreditFollowsWhatItRunsAndReads holds SQA-687 and SQA-688's second half: a cell is credited while what its
// command builds and reads is as it was, and only that. The E4B projection proof runs recipe verify's protocol
// acceptance, so the command, its protocol input and the media the input sends stand it again; the guard
// runs cmd/longform over a committed corpus; the dit proof trains on fixtures/wan, which its recorded command names; an
// exact projection suite is read with the pictures its cases name, in another suite's directory, and the moss proof's
// picture manifest with the pictures it names; a DNA guard's smoke reads the committed oracles and the reference they declare; and an edit to a package
// nothing links, or to a file beside a grounding no producer reads, stands nothing again. The code identity had dropped
// the test verb and the tags, skipped relative inputs, and missed a default directory, a manifest's media and the
// smoke oracles, then took every sibling of a file in, which missed the suite's pictures and voided the dit and DNA
// cells on an unrelated edit beside them (SQA-687).
func TestACellsCreditFollowsWhatItRunsAndReads(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root, storeRoot := t.TempDir(), filepath.Join(t.TempDir(), "overgodb-store")
	exactSuite, mossPictures := "docs/verification/fixtures/gemma-4-12b/suite.json", "fixtures/moss/training-pictures/pictures.tsv"
	files := map[string]string{
		"go.mod":                                        "module overgo\n\ngo 1.26\n",
		"internal/server/server.go":                     "package server\n\n// Serve serves.\nfunc Serve() int { return 1 }\n",
		"internal/server/tagged.go":                     "//go:build modeltest\n\npackage server\n\nconst tagged = 1\n",
		"internal/latentvideo/bounds.go":                "package latentvideo\n\nconst bound = 1\n",
		"cmd/longform/main.go":                          "package main\n\nfunc main() {}\n",
		"cmd/train/main.go":                             "package main\n\nfunc main() {}\n",
		"cmd/recipe/main.go":                            "package main\n\nfunc main() {}\n",
		"cmd/validate/main.go":                          "package main\n\nfunc main() {}\n",
		e4bProtocol:                                     `{"media": {"fixtures/e4b_protocol/audio.wav": "file:sha256:370a4ebdc663ee7e78b53f8a1b2cd4ae068c8574e04fc4d6e96245bfadb85042"}, "cases": [{"name": "audio", "route": "/v1/chat/completions", "body": {"data": "@base64:fixtures/e4b_protocol/audio.wav"}}]}` + "\n",
		"fixtures/e4b_protocol/audio.wav":               "a recording\n",
		guardCorpus:                                     "a guard's text\n",
		"fixtures/wan/g3_denoise.json":                  "{\"seed\": 1}\n",
		exactSuite:                                      `{"cases": [{"name": "image-0", "prompt": "{\"kind\": \"image\", \"files\": [{\"kind\": \"image\", \"path\": \"docs/verification/fixtures/qwen27/image-0.png\"}], \"text\": [\"\", \"a\"]}"}]}`,
		"docs/verification/measured_models.json":        "{}\n",
		"docs/verification/fixtures/qwen27/image-0.png": "a picture\n",
		mossPictures:                                    "pic.png\ta caption\n",
		"fixtures/moss/training-pictures/pic.png":       "a picture\n",
		smokeOraclePath:                                 "[{\"reference_file\": \"docs/verification/smoke-carbon-reference.json\"}]\n",
		"docs/verification/smoke-carbon-reference.json": "[]\n",
	}
	for name, content := range files {
		testcheck.WriteTextFile(t, root, name, content)
	}
	model, recipeID := testutil.ArtifactID(t, artifact.KindModel, "credit-inputs"), testutil.ArtifactID(t, artifact.KindRecipe, "credit-inputs")
	elsewhere := func(name string) string { return filepath.Join(t.TempDir(), name) }
	dit := &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-fixtures", "fixtures/wan", "-schedule-index", "0", "-model-dir", elsewhere("wan")}}
	moss := &trainingworkflow.RecordedCommand{Route: "moss", Args: []string{"-pictures", mossPictures, "-size", "64", "-model", elsewhere("moss")}}
	cells := map[string]ModelValidation{
		"proof": {Model: model, ModelName: "e4b", Kind: recipe.TaskProjection, Validation: projectionProof, Recipe: recipeID, Grounding: e4bProtocol, Location: elsewhere("e4b"), Projector: elsewhere("e4b-projector")},
		"guard": {Model: model, ModelName: "guarded", Kind: recipe.TaskInference, Validation: guardValidation, Recipe: recipeID, Location: elsewhere("model")},
		"dit":   {Model: model, ModelName: "wan", Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: recipeID, Recorded: dit, Location: elsewhere("wan")},
		"exact": {Model: model, ModelName: "qwen27", Kind: recipe.TaskProjection, Validation: projectionProof, Recipe: recipeID, Grounding: exactSuite, Location: elsewhere("weights"), Projector: elsewhere("projector")},
		"moss":  {Model: model, ModelName: "moss", Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: recipeID, Recorded: moss, Location: elsewhere("moss-weights"), Directory: elsewhere("moss")},
		"dna":   {Model: model, ModelName: "carbon", Kind: recipe.TaskInference, Validation: guardValidation, Modality: dnaModality, Recipe: recipeID},
	}
	for name, cell := range cells {
		if cellKey(cell) == "" {
			t.Fatalf("the fixture cell %s names no inputs", name)
		}
	}
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	for _, edit := range []struct {
		file, content string
		stood         []string
	}{
		{"cmd/recipe/main.go", "", []string{"exact", "proof"}},
		{"internal/server/tagged.go", "", nil},
		{e4bProtocol, files[e4bProtocol] + "\n", []string{"proof"}},
		{"fixtures/e4b_protocol/audio.wav", "another recording\n", []string{"proof"}},
		{guardCorpus, "", []string{"guard"}},
		{"internal/latentvideo/bounds.go", "", nil},
		{"fixtures/wan/g3_denoise.json", "{\"seed\": 2}\n", []string{"dit"}},
		{"docs/verification/fixtures/qwen27/image-0.png", "", []string{"exact"}},
		{"fixtures/moss/training-pictures/pic.png", "", []string{"moss"}},
		{"docs/verification/measured_models.json", "{\"edited\": true}\n", nil},
		{smokeOraclePath, "[{\"reference_file\": \"docs/verification/smoke-carbon-reference.json\", \"claim\": \"edited\"}]\n", []string{"dna"}},
		{"docs/verification/smoke-carbon-reference.json", "[{}]\n", []string{"dna"}},
	} {
		kept := testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t)
		for _, cell := range cells {
			testcheck.NoError(t, kept.record(cell, false))
		}
		files[edit.file] = cmp.Or(edit.content, files[edit.file]+"\n// edited\n")
		testcheck.WriteTextFile(t, root, edit.file, files[edit.file])
		after := testcheck.Must(openCellCredit(path, storeRoot, cellCode(ctx, root, storeRoot, runReach(ctx, root), map[string]string{})))(t)
		for name, cell := range cells {
			if want := !slices.Contains(edit.stood, name); creditedTo(t, after, cell) != want {
				t.Errorf("after an edit to %s the %s cell is credited %t; want %t", edit.file, name, !want, want)
			}
		}
	}
}

// TestFailedFirstReadsEachCellOnce holds SQA-690's first part: the cells are put in order by each one's standing, read
// once a cell, and a standing that cannot be read is the order's error. The sort had read two standings a comparison,
// each walking the data root, and dropped their errors. A cell's inputs are read only where its last ending passed, as
// one that failed or never ran is credited under none (SQA-757).
func TestFailedFirstReadsEachCellOnce(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	cell := servingCells(t, "ordered")
	reads := 0
	code := func(ModelValidation, bool) (string, error) { reads++; return "v1", nil }
	credit := testcheck.Must(openCellCredit(path, "store", code))(t)
	testcheck.NoError(t, credit.record(cell("failed").ModelValidation, true))
	testcheck.NoError(t, credit.record(cell("passed").ModelValidation, false))
	cells := []Selected{cell("a"), cell("b"), cell("failed"), cell("passed"), cell("c")}
	reads = 0
	ordered := testcheck.Must(failedFirst(cells, credit))(t)
	if reads != 1 || ordered[0].ModelName != "failed" {
		t.Errorf("the order read the inputs of %d cells and put %s first; want those of the one whose last ending passed and the failed first", reads, ordered[0].ModelName)
	}
	broken := testcheck.Must(openCellCredit(path, "store", func(ModelValidation, bool) (string, error) { return "", os.ErrPermission }))(t)
	if _, err := failedFirst(cells, broken); !errors.Is(err, os.ErrPermission) {
		t.Errorf("an unreadable standing ordered the cells with %v; want its error", err)
	}
}
