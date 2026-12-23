package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/fixtureasset"
	"overgo/internal/fsatomic"
	"overgo/internal/fsatomic/fsatomictest"
	"overgo/internal/hfbpe"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pathidentity"
	"overgo/internal/peft"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingworkflow"
	"overgo/internal/vitencoder"
)

// TestCellCreditSurvivesAKilledRun checks persisted credit against declared content; what the code a cell's command runs
// is, its code identity names (TestACellsCreditFollowsWhatItRunsAndReads).
//   - The same commit, store, model, recipe and inputs retain completed work
//   - Unknown authority and changed bytes cannot inherit completed work
//   - Metadata changes alone preserve identical content
//   - File-link coverage is reported unavailable when the host refuses its fixture
func TestCellCreditSurvivesAKilledRun(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	model, recipeID := testutil.ArtifactID(t, artifact.KindModel, "credit"), testutil.ArtifactID(t, artifact.KindRecipe, "credit")
	cell := ModelValidation{Model: model, Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: recipeID, Directory: "d:/models/a",
		Recorded: &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-fixtures", "fixtures/wan"}}}

	first := testcheck.Must(openCellCredit(path, "store-a", codeOf("code-a")))(t)
	if creditedTo(t, first, cell) {
		t.Fatal("a cell is credited before any run acquired it")
	}
	testcheck.NoError(t, first.record(cell, false))
	// The next process reads the same file.
	second := testcheck.Must(openCellCredit(path, "store-a", codeOf("code-a")))(t)
	if !creditedTo(t, second, cell) {
		t.Fatal("a cell a killed run acquired is not credited to the run that continues it")
	}
	measured := cell
	measured.Cost = 9e9
	if !creditedTo(t, second, measured) {
		t.Error("what a run changes of a cell (its cost) made it another cell")
	}

	for name, change := range map[string]func(*ModelValidation){
		"recipe":    func(c *ModelValidation) { c.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "other") },
		"protocol":  func(c *ModelValidation) { c.Protocol = "chat-template" },
		"directory": func(c *ModelValidation) { c.Directory = "d:/models/b" },
		"grounding": func(c *ModelValidation) { c.Grounding = "dataset:2" },
		"recorded command": func(c *ModelValidation) {
			c.Recorded = &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-fixtures", "fixtures/wan", "-checkpoint", "d:/edit.pt"}}
		},
		"projector": func(c *ModelValidation) { c.Projector = "d:/mmproj.gguf" },
	} {
		other := cell
		change(&other)
		if creditedTo(t, second, other) {
			t.Errorf("another %s retained credit", name)
		}
	}

	for name, credit := range map[string]*cellCredit{
		"another code":  testcheck.Must(openCellCredit(path, "store-a", codeOf("code-b")))(t),
		"another store": testcheck.Must(openCellCredit(path, "store-b", codeOf("code-a")))(t),
		"no file":       testcheck.Must(openCellCredit("", "store-a", codeOf("code-a")))(t),
	} {
		if creditedTo(t, credit, cell) {
			t.Errorf("%s credited a cell it did not acquire", name)
		}
	}
	// A run under another code replaces the cell's ending, which credits that code and no longer the earlier: a cell
	// keeps one ending, its last, whatever inputs it ended under (SQA-757).
	other := testcheck.Must(openCellCredit(path, "store-a", codeOf("code-b")))(t)
	testcheck.NoError(t, other.record(cell, false))
	if !creditedTo(t, testcheck.Must(openCellCredit(path, "store-a", codeOf("code-b")))(t), cell) ||
		creditedTo(t, testcheck.Must(openCellCredit(path, "store-a", codeOf("code-a")))(t), cell) || len(other.Cells) != 1 {
		t.Errorf("a run under another code kept %d endings of one cell, or did not credit that code alone", len(other.Cells))
	}

	roots, store := overgodbtest.DataRoot(t)
	directory, kept := filepath.Join(roots.Models, "dir"), filepath.Join(t.TempDir(), "cycle_credit.json")
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	weights, beside := filepath.Join(directory, "model.bin"), filepath.Join(directory, "processor", "config.json")
	write := func(path, text string) {
		t.Helper()
		testcheck.NoError(t, errors.Join(os.MkdirAll(filepath.Dir(path), 0700), os.WriteFile(path, []byte(text), 0600)))
	}
	// replace gives path other bytes under a modification time of their own, a second after the one it had, as any
	// rewrite of a file a cell consumes has: a file is judged through the store's digest memo, read again once its size
	// or time moves (SQA-756). Bytes replaced under both the size and the time they had are judged as the bytes they
	// replaced, as the catalog judges a model's presence: each binding had read every declared file whole to see them.
	replace := func(path, text string) {
		t.Helper()
		info := testcheck.Must(os.Stat(path))(t)
		write(path, text)
		testcheck.NoError(t, os.Chtimes(path, info.ModTime().Add(time.Second), info.ModTime().Add(time.Second)))
	}
	write(weights, "weights")
	write(beside, "{}")
	model = creditModel(t, store, weights)
	directoryModel := creditModel(t, store, weights, beside)
	bound := func(cell ModelValidation) ModelValidation {
		t.Helper()
		cells := []ModelValidation{cell}
		testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), store, cells))
		return cells[0]
	}
	serving := func() ModelValidation {
		return bound(ModelValidation{Model: model, Recipe: recipeID, Kind: recipe.TaskInference, Validation: servingValidation, Location: weights})
	}
	proof := func() ModelValidation {
		return bound(ModelValidation{Model: directoryModel, Recipe: recipeID, Kind: recipe.TaskImageGen, Validation: "image-proof", Location: weights, Directory: directory})
	}
	smoke := func() ModelValidation {
		c := serving()
		c.Modality = dnaModality
		c.Validation = guardValidation
		return bound(c)
	}
	acquired := testcheck.Must(openCellCredit(kept, "store-a", codeOf("code-a")))(t)
	acquire := func(cells ...ModelValidation) {
		t.Helper()
		for _, c := range cells {
			testcheck.NoError(t, acquired.record(c, false))
		}
	}
	resumed := func(c ModelValidation) bool {
		return creditedTo(t, testcheck.Must(openCellCredit(kept, "store-a", codeOf("code-a")))(t), c)
	}
	acquire(serving(), proof(), smoke())
	if !resumed(serving()) || !resumed(proof()) || !resumed(smoke()) {
		t.Fatal("unchanged declared files lost credit")
	}
	data, err := json.Marshal(proof())
	if err != nil || !bytes.Contains(data, []byte("\"consumed\":")) {
		t.Fatalf("phase input identity missing: %s %v", data, err)
	}
	if got := bound(ModelValidation{Kind: recipe.TaskImageGen, Validation: "image-proof", Location: weights}).Consumed; !strings.HasPrefix(got, "no command: ") {
		t.Fatalf("an unbound command consumes %q, want no file read, the missing binding named", got)
	}
	replace(beside, "{\"do_resize\":true}")
	if resumed(proof()) || !resumed(serving()) || !resumed(smoke()) {
		t.Fatal("a companion change did not respect the declared input boundary")
	}
	directoryModel = creditModel(t, store, weights, beside)
	acquire(proof())
	for _, path := range []string{weights, filepath.Dir(beside)} {
		testcheck.NoError(t, os.Chtimes(path, time.Now(), time.Now()))
	}
	if !resumed(serving()) || !resumed(proof()) {
		t.Fatal("metadata alone invalidated identical content")
	}
	replace(weights, "changed")
	if resumed(serving()) || resumed(smoke()) || resumed(proof()) {
		t.Fatal("same-size replacement retained credit")
	}
	model = creditModel(t, store, weights)
	directoryModel = creditModel(t, store, weights, beside)
	acquire(serving(), proof(), smoke())
	if !resumed(serving()) || !resumed(proof()) {
		t.Fatal("new declared model content could not earn credit")
	}
	testcheck.NoError(t, os.Rename(beside, beside+".moved"))
	if resumed(proof()) {
		t.Fatal("missing declared companion retained credit")
	}
	beside += ".moved"
	directoryModel = creditModel(t, store, weights, beside)
	acquire(proof())
	write(filepath.Join(directory, "unlisted.bin"), "unknown")
	if resumed(proof()) {
		t.Fatal("added undeclared directory content retained credit")
	}
	acquire(proof())
	if !resumed(proof()) {
		t.Fatal("a directory holding undeclared content could not earn credit")
	}
	testcheck.NoError(t, os.Remove(filepath.Join(directory, "unlisted.bin")))
	linked := filepath.Join(roots.RoleRoot(dataroot.RoleReferences), "tokenizer.json")
	write(linked, "{}")
	link := filepath.Join(directory, "tokenizer.json")
	testcheck.NoError(t, os.Symlink(linked, link))
	directoryModel = creditModel(t, store, weights, beside, link)
	acquire(proof())
	if !resumed(proof()) {
		t.Fatal("declared file link could not earn credit")
	}
	replace(linked, "[]")
	if resumed(proof()) {
		t.Fatal("changed file-link target retained credit")
	}
	testcheck.NoError(t, os.Remove(linked))
	if withheld := proof().Withheld; !strings.Contains(withheld, link) {
		t.Fatalf("a broken file link was withheld as %q, naming no %s", withheld, link)
	}
	testcheck.NoError(t, os.Remove(link))
	directoryModel = creditModel(t, store, weights, beside)
	acquire(proof())
	link = filepath.Join(directory, "linked-directory")
	target := t.TempDir()
	testcheck.NoError(t, fsatomictest.LinkDirectory(target, link))
	acquire(proof())
	if resumed(proof()) {
		t.Fatal("unresolved directory link retained credit")
	}
	if withheld := proof().Withheld; !strings.Contains(withheld, link) {
		t.Fatalf("a directory link was withheld as %q, naming no %s", withheld, link)
	}
	write(filepath.Join(target, "new.bin"), "changed")
	if resumed(proof()) {
		t.Fatal("changed directory-link target retained credit")
	}
	// An input binding cannot judge withholds credit by its name, and a run of it keeps no key no later run finds.
	for _, location := range []string{filepath.Join(directory, "absent.gguf"), "https://provider.example/v1/models/remote"} {
		c := serving()
		c.Location = location
		c = bound(c)
		kept := len(acquired.Cells)
		acquire(c)
		if resumed(bound(c)) || len(acquired.Cells) != kept {
			t.Fatalf("unknown input retained or kept credit: %s", location)
		}
		if again := bound(c).Withheld; again != c.Withheld || !strings.Contains(again, filepath.Base(location)) {
			t.Fatalf("unknown input %s was withheld as %q, then %q", location, c.Withheld, again)
		}
	}
	apart := filepath.Join(roots.Models, "apart", "config.json")
	write(apart, "{}")
	apartModel := creditModel(t, store, apart)
	together := func() []ModelValidation {
		t.Helper()
		cells := []ModelValidation{{Model: apartModel, Recipe: recipeID, Kind: recipe.TaskImageGen, Validation: "image-proof", Location: apart, Directory: filepath.Dir(apart)}, {Model: model, Recipe: recipeID, Kind: recipe.TaskInference, Validation: servingValidation, Location: weights}}
		testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), store, cells))
		return cells
	}
	acquire(together()...)
	replace(weights, "another")
	again := together()
	if !resumed(again[0]) || resumed(again[1]) {
		t.Fatal("one changed input invalidated the wrong binding")
	}

}

// TestResumedRunStartsAgainACellWhoseWeightsChanged holds the run that continues a cycle to
// what it starts: a guard cell an earlier run of the cycle measured under its inputs is not
// started while its weights file and the code its command runs are as they were, and is started
// again once the file has changed. The fixture's command ends at once, failed, which is how the
// test sees that it was started.
func TestResumedRunStartsAgainACellWhoseWeightsChanged(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/longform/main.go", "package main\n\nimport \"os\"\n\nfunc main() { os.Exit(1) }\n")
	roots, store := overgodbtest.DataRoot(t)
	storeRoot := testcheck.Must(filepath.Abs(roots.Store))(t)
	kept, weights := filepath.Join(t.TempDir(), "cycle_credit.json"), filepath.Join(roots.Models, "model.gguf")
	ctx := withRecords(t.Context(), runRecords{credit: kept})
	testcheck.NoError(t, os.WriteFile(weights, []byte("weights"), 0o600))
	model := creditModel(t, store, weights)
	bound := func() Plan {
		t.Helper()
		cells := []ModelValidation{{
			Model: model, ModelName: "kept", Kind: recipe.TaskInference, Validation: guardValidation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "kept"), Location: weights,
		}}
		testcheck.NoError(t, bindCells(t.Context(), testcheck.RepoRoot(t), store, cells))
		return Plan{Run: []Selected{{ModelValidation: cells[0]}}}
	}
	testcheck.NoError(t, testcheck.Must(openCellCredit(kept, storeRoot, cellCode(t.Context(), root, storeRoot, runReach(t.Context(), root), map[string]string{})))(t).record(bound().Run[0].ModelValidation, false))
	var out bytes.Buffer
	if err := executeRun(ctx, &out, root, storeRoot, nil, bound(), scopeCells); err != nil || !strings.Contains(out.String(), "kept credited") {
		t.Fatalf("a cell whose weights are as they were was started again: %v\n%s", err, out.String())
	}
	before := testcheck.Must(os.Stat(weights))(t)
	testcheck.NoError(t, os.WriteFile(weights, []byte("changed"), 0o600))
	testcheck.NoError(t, os.Chtimes(weights, before.ModTime().Add(time.Second), before.ModTime().Add(time.Second)))
	out.Reset()
	if err := executeRun(ctx, &out, root, storeRoot, nil, bound(), scopeCells); err == nil || !strings.Contains(err.Error(), "1 failed") || strings.Contains(out.String(), "credited") {
		t.Fatalf("a cell whose weights changed was not started again: %v\n%s", err, out.String())
	}
}

// TestACellsCreditOutlivesUnrelatedDataWrites holds a cycle's cell to what it read of the data root (SQA-757). A guard
// whose command reads the upscale reading, noting it as the data root's reader does (dataroot.ReadsEnvironment), keeps
// its credit through a training command written beside another model's weights, a checkpoint written, a change to a
// file of the data root it does not read and the reading taken again on another day reading what it did; a change to
// the reading it read, to its dataset or reference, or to the shared runtime measures it again. Every cell had been held
// by the whole data root's digest, read once a run, and the reading the upscale-reading cell wrote at 15:28 voided all
// 109 cells a cycle measured, 3h20m of the card, its own among them.
func TestACellsCreditOutlivesUnrelatedDataWrites(t *testing.T) {
	// Serial: it names the data root in the process environment.
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/longform/main.go", `package main

import "os"

// main notes that it reads the data root's upscale reading, as the data root's reader does, and passes.
func main() {
	notes := os.Getenv("OVERGO_DATA_READS")
	if notes == "" {
		return
	}
	file, err := os.OpenFile(notes, os.O_WRONLY|os.O_APPEND, 0)
	if err == nil {
		_, err = file.WriteString("upscale-reading.json\ndatasets/a panel\nreferences/keys/key\nreferences/optional\n")
	}
	if err != nil || file.Close() != nil {
		os.Exit(1)
	}
}
`)
	roots, store := overgodbtest.DataRoot(t)
	base, storeRoot := filepath.Dir(roots.Store), testcheck.Must(filepath.Abs(roots.Store))(t)
	t.Setenv(dataroot.Env, base)
	ctx := withRecords(t.Context(), runRecords{credit: filepath.Join(t.TempDir(), "cycle_credit.json")})
	weights := filepath.Join(roots.Models, "model.gguf")
	testcheck.NoError(t, os.WriteFile(weights, []byte("weights"), 0o600))
	model := creditModel(t, store, weights)
	reading := latentvideo.UpscaleReading{Read: "2026-12-10", Levels: []latentvideo.LevelReading{{Level: "high", Factor: 2, VMAF: 99}}}
	testcheck.Must(latentvideo.WriteUpscaleReading(roots, reading))(t)
	testcheck.WriteTextFile(t, roots.Datasets, "a panel/nested/rows", "original")
	testcheck.WriteTextFile(t, roots.RoleRoot(dataroot.RoleReferences), "keys/key", "original")
	bound := func() Plan {
		t.Helper()
		cells := []ModelValidation{{
			Model: model, ModelName: "reader", Kind: recipe.TaskInference, Validation: guardValidation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "reader"), Location: weights,
		}}
		testcheck.NoError(t, bindCells(ctx, testcheck.RepoRoot(t), store, cells))
		return Plan{Run: []Selected{{ModelValidation: cells[0]}}}
	}
	// credited runs the cycle's cells and says whether the cell was credited; one that was not is measured and credited.
	credited := func() bool {
		t.Helper()
		var out bytes.Buffer
		if err := executeRun(ctx, &out, root, storeRoot, nil, bound(), scopeCells); err != nil {
			t.Fatalf("the cycle's cells: %v\n%s", err, out.String())
		}
		return strings.Contains(out.String(), "reader credited")
	}
	if credited() || !credited() {
		t.Fatal("the cell was credited before a run measured it, or not after")
	}
	for _, unrelated := range []struct {
		what  string
		write func()
	}{
		{"a training command written beside another model's weights", func() {
			testcheck.WriteTextFile(t, roots.Models, "other/training-command.json", "{\"args\": []}\n")
		}},
		{"an unrelated dataset", func() { testcheck.WriteTextFile(t, roots.Datasets, "added/rows", "new") }},
		{"a sibling of a read reference", func() { testcheck.WriteTextFile(t, roots.RoleRoot(dataroot.RoleReferences), "keys/other", "new") }},
		{"a checkpoint written", func() { testcheck.WriteTextFile(t, roots.Checkpoints, "trained/model.safetensors", "trained") }},
		{"a change to a file of the data root it does not read", func() { testcheck.WriteTextFile(t, base, "transcription_policy.json", "{}\n") }},
		{"the reading taken again on another day, reading what it did", func() {
			again := reading
			again.Read = "2026-12-11"
			testcheck.Must(latentvideo.WriteUpscaleReading(roots, again))(t)
		}},
	} {
		unrelated.write()
		if !credited() {
			t.Errorf("%s measured the cell again", unrelated.what)
		}
	}
	for _, read := range []struct {
		what  string
		write func()
	}{
		{"a change to the reading it read", func() {
			changed := reading
			changed.Levels = []latentvideo.LevelReading{{Level: "high", Factor: 2, VMAF: 98}}
			testcheck.Must(latentvideo.WriteUpscaleReading(roots, changed))(t)
		}},
		{"a nested dataset edit", func() { testcheck.WriteTextFile(t, roots.Datasets, "a panel/nested/rows", "changed rows") }},
		{"a read reference changed", func() { testcheck.WriteTextFile(t, roots.RoleRoot(dataroot.RoleReferences), "keys/key", "new key") }},
		{"a missing input arrived", func() { testcheck.WriteTextFile(t, roots.RoleRoot(dataroot.RoleReferences), "optional", "new") }},
		{"a runtime changed", func() { testcheck.WriteTextFile(t, base, "runtimes/bin", "new") }},
		{"a library changed", func() { testcheck.WriteTextFile(t, roots.Libraries(), "lib", "new") }},
	} {
		read.write()
		if credited() {
			t.Errorf("the cell was credited after %s", read.what)
		}
	}
}

// TestCellReadsBindWholeRootsAndRefuseBadNotes checks root reads, legacy credit and malformed notes.
func TestCellReadsBindWholeRootsAndRefuseBadNotes(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	credit := &cellCredit{Store: dataroot.ForBase(base).Store}
	for _, tree := range []string{"datasets", "references"} {
		// Whole-tree credit predates read notes. An uninstalled root was
		// recorded as an empty tree, even on a machine that never used it.
		legacy := testcheck.Must(credit.reads(nil))(t)
		legacy[tree] = testcheck.Must(plan.TreeDigest(base, tree))(t)
		if !testcheck.Must(credit.holds(legacy))(t) {
			t.Errorf("lost earlier credit for missing %s", tree)
		}
		missing := testcheck.Must(credit.reads(&notes{files: []string{tree + "/missing"}}))(t)
		if missing[tree+"/missing"] != "absent" {
			t.Fatal("missing subtree was recorded as an empty tree", missing)
		}
		testcheck.WriteTextFile(t, base, tree+"/entry", "one")
		if testcheck.Must(credit.holds(legacy))(t) {
			t.Errorf("legacy %s ignored a newly installed tree", tree)
		}
		testcheck.NoError(t, os.MkdirAll(filepath.Join(base, tree, "missing"), 0o700))
		if testcheck.Must(credit.holds(missing))(t) {
			t.Errorf("missed a newly available candidate under %s", tree)
		}
		read := testcheck.Must(credit.reads(&notes{files: []string{tree}}))(t)
		if read[tree] != testcheck.Must(plan.TreeDigest(base, tree))(t) || !testcheck.Must(credit.holds(read))(t) {
			t.Fatalf("whole %s does not hold: %v", tree, read)
		}
		testcheck.WriteTextFile(t, base, tree+"/sibling", "two")
		if testcheck.Must(credit.holds(read))(t) {
			t.Errorf("a bare %s read survived a new sibling", tree)
		}
	}
	credit.path = filepath.Join(t.TempDir(), "cycle_credit.json")
	for _, body := range []string{"", base + "\ndatasets/partial", t.TempDir() + "\ndatasets/complete\n"} {
		env, ended, err := credit.reading()
		testcheck.NoError(t, err)
		path := strings.TrimPrefix(env[0], dataroot.ReadsEnvironment+"=")
		if body == "" {
			testcheck.NoError(t, os.Remove(path))
		} else {
			testcheck.NoError(t, os.WriteFile(path, []byte(body), 0o600))
		}
		ended()
		if _, err := credit.reads(credit.noted); err == nil {
			t.Fatal("kept missing, truncated or misbound notes")
		}
	}
	for _, name := range []string{
		"", "../datasets", "datasets/../models", "references//a", "references/./x", "/datasets",
		"datasets/.git/input", "references/line\nbreak", "models", "checkpoints", "models/.cache/hidden", "checkpoints/../other", "scratch/other",
	} {
		if _, err := credit.reads(&notes{files: []string{name}}); err == nil {
			t.Errorf("kept corrupt note %q", name)
		}
	}
}

// TestAPassClearsACellsEarlierFailure holds a cell's credit to its last ending (SQA-757): a pass after a failure, under
// other inputs, replaces it, so the cell is credited, stands failed nowhere and is not run first, and the credit keeps
// one ending of it; a failure after a pass withdraws the pass, whatever inputs it was kept under. Kept by their inputs,
// every ending had stayed, and a cell that had failed twice ran first, failed, after a pass.
func TestAPassClearsACellsEarlierFailure(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	cell := servingCells(t, "cleared")
	code := map[string]string{"cleared": "v1", "never": "v1"}
	codeOfCell := func(c ModelValidation, _ bool) (string, error) { return code[c.ModelName], nil }
	credit := testcheck.Must(openCellCredit(path, "store", codeOfCell))(t)
	testcheck.NoError(t, credit.record(cell("cleared").ModelValidation, true))
	code["cleared"] = "v2"
	testcheck.NoError(t, credit.record(cell("cleared").ModelValidation, false))
	rerun := testcheck.Must(openCellCredit(path, "store", codeOfCell))(t)
	passed, failed, err := rerun.standing(cell("cleared").ModelValidation)
	ordered := testcheck.Must(failedFirst([]Selected{cell("never"), cell("cleared")}, rerun))(t)
	if err != nil || !passed || failed || ordered[0].ModelName != "never" || len(rerun.Cells) != 1 {
		t.Errorf("a pass after a failure stands passed %t, failed %t (%v), runs %s first and keeps %d endings; want passed, not failed, the cells in their order and one ending",
			passed, failed, err, ordered[0].ModelName, len(rerun.Cells))
	}
	code["cleared"] = "v3"
	testcheck.NoError(t, rerun.record(cell("cleared").ModelValidation, true))
	code["cleared"] = "v2"
	if creditedTo(t, testcheck.Must(openCellCredit(path, "store", codeOfCell))(t), cell("cleared").ModelValidation) {
		t.Error("a pass kept under earlier inputs outlived the failure that followed it")
	}
}

// creditModel declares the exact files two recovery fixtures consume.
// creditView registers a model as a native directory view is: one image no file
// holds, located at the directory it reads from.
func creditView(t *testing.T, store *overgodb.Store, directory string) artifact.ID {
	t.Helper()
	image := testutil.ArtifactID(t, artifact.KindTensorSet, "view image")
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: image}}))(t)
	location := testcheck.Must(artifact.CanonicalLocalLocation(image, artifact.LocationDirectory, directory))(t)
	if _, err := artifact.Publish(t.Context(), store, artifact.Batch{
		Key: "test/credit/view/" + manifest.ID.String(), Artifacts: []artifact.Descriptor{{ID: image, Size: 1}}, Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	return manifest.ID
}

// TestCellCreditCoversADirectoryView holds resume credit for a model registered as
// a native view: its image is no file, so the credit rests on the directory's
// files. Unchanged files earn the same credit; a changed or an added one does not,
// and a view whose directory is gone cannot be judged, which withholds it any.
func TestCellCreditCoversADirectoryView(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "view")
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	weights, config := filepath.Join(directory, "model.safetensors"), filepath.Join(directory, "config.json")
	write := func(path, text string) {
		testcheck.WriteTextFile(t, filepath.Dir(path), filepath.Base(path), text, 0o600)
	}
	write(weights, "weights")
	write(config, "{}")
	model := creditView(t, store, directory)
	cell := ModelValidation{Model: model, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "view"), Kind: recipe.TaskImageGen, Validation: "image-proof", Location: directory, Directory: directory}
	consumed := func() string {
		t.Helper()
		return testcheck.Must(consumedFiles(t.Context(), store, cell, discovery.NewMemo().Identify))(t)
	}
	first := consumed()
	if first == "" || first != consumed() {
		t.Fatalf("an unchanged view earned %q, then %q", first, consumed())
	}
	write(weights, "changed")
	changed := consumed()
	if changed == first {
		t.Fatal("changed weights kept the view's credit")
	}
	write(weights, "weights")
	if consumed() != first {
		t.Fatal("restored weights did not earn the view's credit back")
	}
	write(filepath.Join(directory, "added.bin"), "new")
	if consumed() == first {
		t.Fatal("an added file kept the view's credit")
	}
	testcheck.NoError(t, os.RemoveAll(directory))
	if _, err := consumedFiles(t.Context(), store, cell, discovery.NewMemo().Identify); !errors.Is(err, errUnjudged) {
		t.Fatalf("a view whose directory is gone was judged: %v", err)
	}
}

// TestAdminTreesAreNotData holds what validate reads of a model's directory to the model's files, its checkout's
// administration, .git and .cache at any depth, left out (SQA-518, SQA-752). A view's credit reads nothing under either,
// where the run at efa59bd59 had hashed 127 paths and 15.65 GB under .git, two of them a second copy of Gemma's weight
// shards, and pocket-tts's .cache had been read as its files: a changed git log or download lock keeps the credit, and a
// changed weight costs it. The inventory takes no administration for a model directory, nor weights under one for the
// directory's.
func TestAdminTreesAreNotData(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "git-view")
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	weights, log, lock := filepath.Join(directory, "model.safetensors"), filepath.Join(directory, ".git", "logs", "HEAD"), filepath.Join(directory, ".cache", "huggingface", "download", "model.safetensors.lock")
	write := func(path, text string) {
		testcheck.WriteTextFile(t, filepath.Dir(path), filepath.Base(path), text, 0o600)
	}
	write(weights, "weights")
	write(log, "checkout")
	write(lock, "downloading")
	write(filepath.Join(directory, ".git", "lfs", "objects", "weights"), "weights")
	cell := ModelValidation{Model: creditView(t, store, directory), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "git-view"), Kind: recipe.TaskImageGen, Validation: "image-proof", Location: directory, Directory: directory}
	consumed := func() (string, []string) {
		t.Helper()
		var read []string
		identify := func(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, uint64, error) {
			read = append(read, path)
			return discovery.NewMemo().Identify(ctx, path, kind)
		}
		return testcheck.Must(consumedFiles(t.Context(), store, cell, identify))(t), read
	}
	first, read := consumed()
	if want := []string{testcheck.Must(pathidentity.Canonical(weights))(t)}; !slices.Equal(read, want) {
		t.Fatalf("a view read %q, want only its weights %q", read, want)
	}
	write(log, "checkout and a pull")
	write(lock, "downloaded")
	if again, _ := consumed(); again != first {
		t.Error("a changed git log or download lock cost the view's credit")
	}
	write(weights, "changed")
	if changed, _ := consumed(); changed == first {
		t.Error("changed weights kept the view's credit")
	}

	inventoried := t.TempDir()
	testcheck.WriteTextFile(t, inventoried, ".cache/huggingface/download/model.safetensors.metadata", "fetched")
	testcheck.WriteTextFile(t, inventoried, "Fetched/.git/lfs/objects/model.safetensors", "weights")
	testcheck.WriteTextFile(t, inventoried, "Fetched/README.md", "not yet pulled")
	directories := testcheck.Must(modelDirectories([]string{inventoried}))(t)
	if len(directories) != 1 || filepath.Base(directories[0].Path) != "Fetched" || directories[0].Weights {
		t.Errorf("the inventory read %+v, want Fetched alone, holding no weights of its own", directories)
	}
}

// TestAModelWithNoManifestIsItsOwnBytes holds a training-proof cell whose model is one weights file the store holds no
// manifest for, as Qwen2.5-0.5B's model.safetensors is, to that file: its inputs are judged, the same while its bytes
// are, and bytes that are not the model's, a model the store does not hold and a location that is no file cannot be
// judged (errUnjudged). Each of four such cells had been unjudged for having no manifest, and the cells phase at
// 615967c66, every cell passed, kept no coverage.
func TestAModelWithNoManifestIsItsOwnBytes(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "own")
	weights := filepath.Join(directory, "model.safetensors")
	testcheck.WriteTextFile(t, directory, "model.safetensors", "weights", 0o600)
	model := testcheck.Must(artifact.IdentifyFile(artifact.KindModel, weights))(t)
	if _, err := artifact.Publish(t.Context(), store, artifact.Batch{Key: "test/credit/own/" + model.String(),
		Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(len("weights"))}}}); err != nil {
		t.Fatal(err)
	}
	cell := ModelValidation{Model: model, Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "own"),
		Location: weights, Recorded: &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-fixtures", "fixtures/wan"}}}
	consumed := func(cell ModelValidation) (string, error) {
		return consumedFiles(t.Context(), store, cell, discovery.NewMemo().Identify)
	}
	first, err := consumed(cell)
	if err != nil || first == "" || strings.HasPrefix(first, "no command") {
		t.Fatalf("a model that is its own bytes consumed %q (%v); want its file judged", first, err)
	}
	if again := testcheck.Must(consumed(cell))(t); again != first {
		t.Fatalf("unchanged bytes consumed %q, then %q", first, again)
	}
	// A managed absolute path and an ordinary checkout path support
	// the same flag spellings as the recorded training command.
	extra := filepath.Join(roots.Models, "extra=part.gguf")
	testcheck.WriteTextFile(t, roots.Models, filepath.Base(extra), "side weights")
	separate, joined := cell, cell
	separate.Recorded = &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-model", extra, "-fixtures", "fixtures/wan"}}
	joined.Recorded = &trainingworkflow.RecordedCommand{Route: "dit", Args: []string{"-model=" + extra, "-fixtures=fixtures/wan"}}
	before := testcheck.Must(consumed(joined))(t)
	if before == first || before != testcheck.Must(consumed(separate))(t) {
		t.Error("joined and separate model arguments must bind the same extra weights")
	}
	testcheck.WriteTextFile(t, roots.Models, filepath.Base(extra), "changed weights")
	if testcheck.Must(consumed(joined))(t) == before {
		t.Error("retained the joined model input after its bytes changed")
	}
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "fixtures/wan/a.json", "{}")
	reference := func(command ModelValidation) string {
		t.Helper()
		args, _, err := boundCommand(command, roots.Store)
		testcheck.NoError(t, err)
		return testcheck.Must(repositoryInputs(repo, command, args, map[string]string{}))(t)
	}
	old := reference(joined)
	if old != reference(separate) {
		t.Error("joined and separate fixture arguments read different paths")
	}
	testcheck.WriteTextFile(t, repo, "fixtures/wan/a.json", `{"frame":1}`)
	if old == reference(joined) {
		t.Error("retained the joined fixture after its bytes changed")
	}
	testcheck.WriteTextFile(t, directory, "model.safetensors", "changed", 0o600)
	if _, err := consumed(cell); !errors.Is(err, errUnjudged) {
		t.Errorf("bytes that are not the model's were judged: %v", err)
	}
	testcheck.WriteTextFile(t, directory, "model.safetensors", "weights", 0o600)
	unheld := cell
	unheld.Model = testutil.ArtifactID(t, artifact.KindModel, "unheld")
	if _, err := consumed(unheld); !errors.Is(err, errUnjudged) {
		t.Errorf("a model the store does not hold was judged: %v", err)
	}
	located := cell
	located.Location = directory
	if _, err := consumed(located); !errors.Is(err, errUnjudged) {
		t.Errorf("a model with no manifest located at a directory was judged: %v", err)
	}
}

// TestRepositoryInputsFollowSymlinks holds a cell's repository inputs to what the links under a tree its command reads
// name (SQA-924): a linked file by the bytes of the file it names, and a linked folder by every file under it. The walk
// had passed every link as no regular file, so a suite's linked case or linked pictures changed and the cell's credit
// carried. A link back into the tree ends the walk, and a link that names nothing is no input until it names one.
func TestRepositoryInputsFollowSymlinks(t *testing.T) {
	t.Parallel()
	repo, elsewhere := t.TempDir(), t.TempDir()
	suite := filepath.Join(repo, "fixtures", "suite")
	testcheck.WriteTextFile(t, suite, "own.json", "{}")
	testcheck.WriteTextFile(t, elsewhere, "case.json", "{}")
	testcheck.WriteTextFile(t, elsewhere, "pictures/a.png", "first")
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "case.json"), filepath.Join(suite, "case.json")))
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "pictures"), filepath.Join(suite, "pictures")))
	testcheck.NoError(t, os.Symlink(filepath.Join(repo, "fixtures"), filepath.Join(suite, "back")))
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "later.json"), filepath.Join(suite, "names_nothing")))
	inputs := func() string {
		t.Helper()
		return testcheck.Must(repositoryInputs(repo, ModelValidation{}, []string{"evaluate", "-suite", "fixtures/suite"}, map[string]string{}))(t)
	}
	held := inputs()
	if again := inputs(); again != held {
		t.Fatalf("unchanged inputs read as %q, then %q", held, again)
	}
	for _, step := range []struct{ said, name, content string }{
		{"the file a link names was rewritten", "case.json", `{"frame":1}`},
		{"a file under the linked folder was rewritten", "pictures/a.png", "second"},
		{"a file was added under the linked folder", "pictures/b.png", "added"},
		{"the file a link named came to be", "later.json", "{}"},
	} {
		testcheck.WriteTextFile(t, elsewhere, step.name, step.content)
		now := inputs()
		if now == held {
			t.Errorf("after %s, the inputs read as before", step.said)
		}
		held = now
	}
}

func creditModel(t *testing.T, store *overgodb.Store, paths ...string) artifact.ID {
	t.Helper()
	var batch artifact.Batch
	var components []artifact.Component
	for index, path := range paths {
		id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t)
		info := testcheck.Must(os.Stat(path))(t)
		location := testcheck.Must(artifact.CanonicalLocalLocation(id, artifact.LocationFile, path))(t)
		components = append(components, artifact.Component{Role: artifact.ComponentConfig, Ordinal: uint32(index), Name: filepath.Base(path), Artifact: id})
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: id, Size: uint64(info.Size())})
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, components))(t)
	batch.Manifests = []artifact.Manifest{manifest}
	batch.Key = "test/credit/" + manifest.ID.String()
	if _, err := artifact.Publish(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	return manifest.ID
}

// servingCells makes serving cells of one model and recipe, both named label, each cell named and located by its name.
func servingCells(t *testing.T, label string) func(name string) Selected {
	model, recipeID := testutil.ArtifactID(t, artifact.KindModel, label), testutil.ArtifactID(t, artifact.KindRecipe, label)
	return func(name string) Selected {
		return Selected{ModelValidation: ModelValidation{Model: model, ModelName: name, Kind: recipe.TaskInference, Validation: servingValidation, Recipe: recipeID, Location: "/models/" + name}}
	}
}

// codeOf is a cell's code read as the one named, whatever the cell.
func codeOf(code string) func(ModelValidation, bool) (string, error) {
	return func(ModelValidation, bool) (string, error) { return code, nil }
}

// holds says the data root is as it was where a run read it (cellCredit.moved).
func (credit *cellCredit) holds(read map[string]string) (bool, error) {
	moved, err := credit.moved(read, time.Time{})
	return moved == "" && err == nil, err
}

// creditedTo says credit holds a pass of cell under the inputs it has now.
func creditedTo(t *testing.T, credit *cellCredit, cell ModelValidation) bool {
	t.Helper()
	passed, _, err := credit.standing(cell)
	testcheck.NoError(t, err)
	return passed
}

// TestARerunMeasuresOnlyWhatFailedOrChanged holds a rerun of a cycle's cells to what a fix could have changed
// (cells-resume-by-inputs): a cell that passed under the inputs it has now is credited, whatever commit it ran at; one
// whose code changed since it passed, one that failed and one never run are measured, the failed first. Credit kept by
// commit had gone with every fix, and a 3h15m cells phase that failed on one cell ran whole again.
func TestARerunMeasuresOnlyWhatFailedOrChanged(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "cycle_credit.json")
	cell := servingCells(t, "rerun")
	code := map[string]string{"passed": "v1", "failed": "v1", "changed": "v0", "never": "v1"}
	codeOfCell := func(c ModelValidation, _ bool) (string, error) { return code[c.ModelName], nil }
	first := testcheck.Must(openCellCredit(path, "store", codeOfCell))(t)
	testcheck.NoError(t, first.record(cell("passed").ModelValidation, false))
	testcheck.NoError(t, first.record(cell("failed").ModelValidation, true))
	testcheck.NoError(t, first.record(cell("changed").ModelValidation, false))
	code["changed"] = "v1"
	rerun := testcheck.Must(openCellCredit(path, "store", codeOfCell))(t)
	for name, want := range map[string]bool{"passed": true, "failed": false, "changed": false, "never": false} {
		if creditedTo(t, rerun, cell(name).ModelValidation) != want {
			t.Errorf("the %s cell is credited %t; want %t", name, !want, want)
		}
	}
	var order []string
	for _, selected := range testcheck.Must(failedFirst([]Selected{cell("never"), cell("changed"), cell("passed"), cell("failed")}, rerun))(t) {
		order = append(order, selected.ModelName)
	}
	if want := []string{"failed", "never", "changed", "passed"}; !slices.Equal(order, want) {
		t.Errorf("the rerun orders the cells %v; want the failed first and the rest as given, %v", order, want)
	}
}

// TestCellCreditTracksIndirectManifestInputs follows the same manifest to
// the clip it names and the reference used to check it.
func TestCellCreditTracksIndirectManifestInputs(t *testing.T) {
	// Serial because the command's read log is passed through the environment.
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	checkpoint, golden := "checkpoints/bridge/weights.safetensors", "references/keys/oracle.f32"
	encoder, depth := "models/encoder/config.json", "models/depth/weights.pth"
	testcheck.WriteTextFile(t, base, encoder, "{}")
	testcheck.WriteTextFile(t, base, depth, "truncated checkpoint")
	testcheck.WriteTextFile(t, base, golden, "\x00\x00\x80\x3f")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(base, checkpoint)), 0700))
	testcheck.NoError(t, safetensors.Save(filepath.Join(base, checkpoint), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
	manifest := "datasets/clips/list"
	clip, oracle := "datasets/clips/a.mp4", "references/keys/a"
	testcheck.WriteTextFile(t, base, manifest, "\"a.mp4\"")
	testcheck.WriteTextFile(t, base, clip, "clip")
	testcheck.WriteTextFile(t, base, oracle, "oracle")
	pictures, photo := "datasets/clips/pictures", "datasets/clips/photo.png"
	audio, questions := "datasets/clips/sound.wav", "references/questions.json"
	testcheck.WriteTextFile(t, base, pictures, "photo.png\ta photo\n")
	testcheck.WriteTextFile(t, base, photo, "pixels")
	testcheck.WriteTextFile(t, base, audio, "sound")
	testcheck.WriteTextFile(t, base, questions, `[{"id":"1","caption":"a photo","question":"Photo?","choices":["yes","no"],"answer":"yes"}]`)
	credit := &cellCredit{Store: roots.Store, path: filepath.Join(base, "credit.json")}
	func() {
		env, end, err := credit.reading()
		testcheck.NoError(t, err)
		defer end()
		name, log, _ := strings.Cut(env[0], "=")
		t.Setenv(name, log)
		t.Chdir(base)
		testcheck.Must(fixtureasset.LoadF32(".", golden, artifact.SHA256Hex([]byte("\x00\x00\x80\x3f")), 1))(t)
		testcheck.NoError(t, testcheck.Must(safetensors.OpenFile(checkpoint))(t).Close())
		// Even an unsuccessful open must track what the loader chose.
		if _, err := vitencoder.Load(filepath.Dir(encoder)); err == nil {
			t.Fatal("accepted incomplete encoder")
		}
		if _, err := vitencoder.LoadDepthAnything(depth); err == nil {
			t.Fatal("accepted incomplete depth weights")
		}
		var entry string
		testcheck.NoError(t, jsonfile.DecodeStrict(dataroot.ReadPath(manifest), &entry))
		testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(roots.Datasets, "clips", entry)))(t)
		testcheck.Must(artifact.ReadContentFile(filepath.Join(base, oracle)))(t)
		_, _, err = trainingworkflow.PictureManifest(pictures)
		testcheck.NoError(t, err)
		testcheck.Must(evaluation.PickTIFA(questions, 1, 0))(t)
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("sound")))(t)
		reader := testcheck.Must(dataset.NewAudioPayloadReader(64))(t)
		testcheck.Must(reader.Read(t.Context(), dataset.AudioPayloadReference{Path: audio, Audio: id, Origin: dataset.AudioPayloadOrigin{Container: id}}, 64))(t)
		testcheck.NoError(t, reader.Close())
	}()
	reads := testcheck.Must(credit.reads(credit.noted))(t)
	for _, name := range []string{"datasets/clips/other.mp4", "models/unrelated/weights", "checkpoints/other/weights"} {
		testcheck.WriteTextFile(t, base, name, "unrelated")
	}
	if !testcheck.Must(credit.holds(reads))(t) {
		t.Fatal("unrelated clip invalidated the manifest")
	}
	for _, name := range []string{clip, oracle, manifest, photo, pictures, audio, questions, golden, checkpoint, encoder, depth} {
		path := filepath.Join(base, name)
		held := testcheck.Must(os.Stat(path))(t)
		original := testcheck.Must(os.ReadFile(path))(t)
		testcheck.NoError(t, os.WriteFile(path, []byte("changed input"), 0600))
		if testcheck.Must(credit.holds(reads))(t) {
			t.Errorf("retained credit after editing %s", name)
		}
		testcheck.NoError(t, os.Remove(path))
		if testcheck.Must(credit.holds(reads))(t) {
			t.Errorf("retained credit after removing %s", name)
		}
		testcheck.NoError(t, os.WriteFile(path, original, 0600))
		testcheck.NoError(t, os.Chtimes(path, held.ModTime(), held.ModTime()))
		if testcheck.Must(credit.holds(reads))(t) {
			t.Fatalf("restored mtime revived credit for %s", name)
		}
		reads = testcheck.Must(credit.reads(credit.noted))(t)
		if !testcheck.Must(credit.holds(reads))(t) {
			t.Fatal("fresh observation did not hold", name)
		}
	}
}

// TestCellCreditBindsIndirectMetadata exercises the loaders used by a measured
// process, including optional files absent when it ran.
func TestCellCreditBindsIndirectMetadata(t *testing.T) {
	// Serial because a cell passes its read log to loaders in the environment.
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	adapter := filepath.Join(roots.Checkpoints, "adapter-a")
	testcheck.NoError(t, peft.Save(adapter, peft.Adapter{
		Config:  peft.Config{Rank: 1, Alpha: 8, BaseModel: "fixture"},
		Modules: map[string]peft.Module{"layer.q_proj": {Rank: 1, In: 1, Out: 1, Alpha: 8, Down: []float32{1}, Up: []float32{2}}},
	}))
	tokenizer := "models/sibling-tok/tokenizer.json"
	testcheck.WriteTextFile(t, base, tokenizer, `{"model":{"type":"BPE","vocab":{"x":0}}}`)
	testcheck.WriteTextFile(t, base, "models/split/vocab.json", `{"a":0,"b":1,"ab":2}`)
	testcheck.WriteTextFile(t, base, "models/split/merges.txt", "a b\n")
	const checkpoint = "models/wan.safetensors"
	testcheck.WriteTextFile(t, base, checkpoint, "single file")
	credit := &cellCredit{Store: roots.Store, path: filepath.Join(base, "credit.json")}
	func() {
		env, end, err := credit.reading()
		testcheck.NoError(t, err)
		defer end()
		name, log, _ := strings.Cut(env[0], "=")
		t.Setenv(name, log)
		testcheck.Must(peft.Load(adapter))(t)
		testcheck.Must(hfbpe.Load(filepath.Join(roots.Models, "sibling-tok")))(t)
		testcheck.Must(hfbpe.LoadSplit(filepath.Join(roots.Models, "split")))(t)
		if err := jsonfile.Decode(filepath.Join(base, checkpoint, "config.json"), new(any)); err == nil {
			t.Fatal("read a config under a single file")
		}
	}()
	reads := testcheck.Must(credit.reads(credit.noted))(t)
	if reads[checkpoint+"/config.json"] != "absent" {
		t.Errorf("missing checkpoint config probe in %v", reads)
	}
	for _, name := range []string{"models/other/tokenizer.json", "checkpoints/other/adapter_config.json"} {
		testcheck.WriteTextFile(t, base, name, "{}")
	}
	if !testcheck.Must(credit.holds(reads))(t) {
		t.Fatal("unrelated input revoked credit")
	}
	for name, value := range map[string]string{
		"checkpoints/adapter-a/adapter_config.json": `{"peft_type":"LORA","r":1,"lora_alpha":64}`,
		tokenizer:                        `{"model":{"type":"BPE","vocab":{"x":0,"y":1}}}`,
		"models/split/vocab.json":        `{"a":0,"b":1,"ab":2,"c":3}`,
		"models/split/merges.txt":        "a b\nb c\n",
		"models/split/added_tokens.json": `{"<reserved>":3}`,
	} {
		testcheck.WriteTextFile(t, base, name, value)
		if testcheck.Must(credit.holds(reads))(t) {
			t.Errorf("retained credit after changing %s", name)
		}
		// Refresh just this file before checking the next independent edit.
		reads[name] = testcheck.Must(credit.readDigest(name, ""))(t)
		if !testcheck.Must(credit.holds(reads))(t) {
			t.Fatalf("unexpected dependency on %s", name)
		}
	}
}

func TestLegacyCellReadsKeepOnlyUnchangedInputs(t *testing.T) {
	t.Parallel()
	roots, _ := overgodbtest.DataRoot(t)
	base := filepath.Dir(roots.Store)
	const dir = "models/nested"
	const name = dir + "/weights"
	testcheck.WriteTextFile(t, base, name, "one")
	file := filepath.Join(base, name)
	info := testcheck.Must(os.Stat(file))(t)
	stamp := strconv.FormatInt(info.ModTime().UnixNano(), 10)
	credit := testcheck.Must(openCellCredit(filepath.Join(t.TempDir(), "cells.json"), roots.Store, codeOf("unchanged")))(t)
	cell := servingCells(t, "served")("example").ModelValidation
	testcheck.NoError(t, credit.record(cell, false))
	key := cellIdentity(cell)
	end := credit.Cells[key]
	// The cell ended well after its file was written, as a cell kept before a read named its file's version did: a
	// change's date lags the clock, and one within that lag of the cell's end is taken for one made after it.
	end.Ended = end.Ended.Add(time.Hour)
	credit.Cells[key] = end
	end.Reads[name] = "file:3:" + stamp
	end.Reads[dir] = "sha256:" + artifact.SHA256Hex([]byte(name+"\x003\x00"+stamp+"\n"))
	if !creditedTo(t, credit, cell) {
		t.Fatal("stamp migration lost unchanged cell")
	}
	end.Ended = time.Time{}
	credit.Cells[key] = end
	if creditedTo(t, credit, cell) {
		t.Fatal("undated legacy credit")
	}
	testcheck.NoError(t, os.WriteFile(file, []byte("two"), 0600))
	testcheck.NoError(t, os.Chtimes(file, info.ModTime(), info.ModTime()))
	end.Ended = fsatomic.ChangedAt(testcheck.Must(os.Stat(file))(t))
	credit.Cells[key] = end
	for _, key := range []string{dir, name} {
		if creditedTo(t, credit, cell) {
			t.Fatal("kept a rewritten cell input", key)
		}
		delete(end.Reads, key)
	}
}
