package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// unboundValidation names a validation no command is bound for.
const unboundValidation = "no-such-validation"

// chosenCells is the choice reachedCells makes, without the cells only their reaches leave standing.
func chosenCells(ctx context.Context, root, storeRoot string, compared *scorecard.Record, registered []ModelValidation) (func(ModelValidation) bool, error) {
	reach, err := reachedCells(ctx, root, storeRoot, compared, registered)
	return reach.chosen, err
}

// commandRecord reads the published wire format, including the command
// bindings of each cell as formed under the earlier store and the driver,
// cards and device libraries of this machine.
func commandRecord(t *testing.T, commit, store string, cells []ModelValidation) *scorecard.Record {
	t.Helper()
	commands := map[string]string{}
	for _, cell := range cells {
		if cell.Withheld != "" || cell.Validation == unboundValidation {
			continue
		}
		name, args, env, err := cellCommand(cell, store)
		testcheck.NoError(t, err)
		input := fmt.Sprintf("%q %q %q", name, args, cellEnvironment(cell.Validation, env))
		commands[cellKey(cell)] = fmt.Sprintf("%x", sha256.Sum256([]byte(input)))
	}
	data := testcheck.Must(json.Marshal(map[string]any{"commit": commit, "cell_commands": commands, "machine_identity": plan.MachineIdentity()}))(t)
	var record scorecard.Record
	testcheck.NoError(t, json.Unmarshal(data, &record))
	return &record
}

// TestReachedCellsCoverCommandDependencies holds the cells a change-selected run measures to the command each cell runs
// (SQA-780): a change reaches a cell when the binary its command builds links the changed package, whichever package
// its task is served by, and leaves it standing when nothing its command builds or reads changed. The fixture is a
// module of its own whose commands import what the real ones do beside a task's own package: recipe the serving
// attempt, the capability runtime, text generation, the model's command-line opening and the server; evaluate the
// evaluation and the benchmark record. The answers are go list's over that module, and a table by task had reached
// none of the cells below from an edit to any of those packages. Every cell of the twelve tasks that table named, a
// benchmark, a guard, a judge's calibration, the upscale reading and the projection proof, a protocol acceptance recipe
// verify sends, are judged. A
// change the cycle's trigger counts (scorecard.SurfaceClosure) inside a cell's command always reaches that cell, so no
// cell an edit can move is carried as unchosen.
func TestReachedCellsCoverCommandDependencies(t *testing.T) {
	t.Parallel()
	repository, _ := fixtureRepository(t)
	git := func(args ...string) string {
		return runTestGit(t, repository, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	commit := func(message string) string {
		git("add", "-A")
		git("commit", "-q", "-m", message)
		return git("rev-parse", "HEAD")
	}
	write := func(file, text string) { testcheck.WriteTextFile(t, repository, file, text) }
	// packageOf names the package of a directory of the fixture: a command's is main.
	packageOf := func(directory string) string {
		if strings.HasPrefix(directory, "cmd/") {
			return "main"
		}
		return path.Base(directory)
	}
	// command writes a command of the fixture that imports the named packages, each a file alone.
	command := func(directory string, imports ...string) {
		text := "package " + packageOf(directory) + "\n\n"
		for _, imported := range imports {
			text += "import _ \"overgo/internal/" + imported + "\"\n"
			if _, err := os.Stat(filepath.Join(repository, "internal", imported, "doc.go")); errors.Is(err, fs.ErrNotExist) {
				write("internal/"+imported+"/doc.go", "package "+path.Base(imported)+"\n")
			} else {
				testcheck.NoError(t, err)
			}
		}
		if strings.HasPrefix(directory, "cmd/") {
			text += "\nfunc main() {}\n"
		}
		write(directory+"/doc.go", text)
	}
	write("go.mod", "module overgo\n\ngo 1.26\n")
	command("cmd/recipe", "inference", "modelcli", "servingattempt", "capabilityruntime", "textgeneration", "server", "latentvideo", "mediacapability")
	command("cmd/evaluate", "evaluation", "benchmarkrecord", "modelcli", "inference")
	command("cmd/longform", "inference", "textgeneration")
	command("cmd/train", "inference")
	command("cmd/server", "server")
	command("cmd/validate", "evaluation")
	command("internal/server", "servingattempt")
	write("internal/server/server_test.go", "package server\n")
	write("internal/server/external_test.go", "package server_test\n")
	write("internal/server/testdata/request.json", "{}\n")
	write("internal/evaluation/evaluation_test.go", "package evaluation\n")
	write("internal/benchmarkrecord/extra.go", "package benchmarkrecord\n")
	write("internal/unlinked/doc.go", "package unlinked\n")
	write("kernels/cuda/ops.cu", "// kernel\n")
	write(guardCorpus, "corpus\n")
	write(e4bProtocol, `{"media": {"fixtures/e4b_protocol/image.png": "file:sha256:4be03b812f1f04284e6e69ea2426be3e933fc2c6b771ccabf57aff9670c8b2ac"}, "cases": [{"name": "image", "route": "/v1/chat/completions", "body": {"image": "data:image/png;base64,@base64:fixtures/e4b_protocol/image.png"}}]}`+"\n")
	write("fixtures/e4b_protocol/image.png", "a picture\n")
	write("docs/notes.md", "notes\n")
	before := commit("the fixture's commands")

	cell := func(name string, task recipe.Task, validation string) ModelValidation {
		return ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name),
			ModelName: name, Kind: task, Validation: validation, Location: "/models/" + name + ".gguf", Directory: "/models/" + name,
		}
	}
	// The twelve tasks the table named, each a serving cell recipe measures.
	var cells []ModelValidation
	var serving []string
	for _, task := range []recipe.Task{
		recipe.TaskInference, recipe.TaskEmbedding, recipe.TaskRerank, recipe.TaskSpeculation, recipe.TaskGeneration, recipe.TaskForecast,
		recipe.TaskTabular, recipe.TaskSeq2Seq, recipe.TaskSpeech, recipe.TaskActivityDetection, recipe.TaskImageEmbedding, recipe.TaskVQA,
	} {
		cells = append(cells, cell("serving-"+string(task), task, servingValidation))
		serving = append(serving, "serving-"+string(task))
	}
	judge := cell("judge", recipe.TaskProjection, judgeCalibration)
	judge.Projector = "/models/judge/projector.gguf"
	proof := cell("proof", recipe.TaskProjection, projectionProof)
	proof.Grounding, proof.Projector = e4bProtocol, "/models/proof/projector.gguf"
	cells = append(cells,
		cell("benchmark", recipe.TaskInference, "mmlu-pro"), cell("guard", recipe.TaskInference, guardValidation), judge, proof,
		ModelValidation{ModelName: "upscale", Kind: recipe.TaskVideoGen, Validation: upscaleReading, Consumed: "runtime"},
		cell("unbound", recipe.TaskVideoGen, unboundValidation),
	)
	evaluate, everyone := []string{"benchmark", "judge", "upscale"}, []string{"benchmark", "guard", "judge", "proof", "upscale"}
	everyone = append(everyone, serving...)
	// with is the names given and the cell no command is bound for, which every change reaches: what moves it is unknown.
	with := func(groups ...[]string) []string {
		names := []string{"unbound"}
		for _, group := range groups {
			names = append(names, group...)
		}
		sort.Strings(names)
		return slices.Compact(names)
	}
	surface := func() map[string]bool { return testcheck.Must(scorecard.SurfaceClosure(t.Context(), repository))(t) }
	for _, change := range []struct {
		name, file string
		delete     bool
		want       []string
	}{
		{"the evaluation, which evaluate alone links", "internal/evaluation/doc.go", false, with(evaluate)},
		{"the benchmark record", "internal/benchmarkrecord/doc.go", false, with(evaluate)},
		{"a file deleted from a package evaluate links", "internal/benchmarkrecord/extra.go", true, with(evaluate)},
		{"the serving attempt, which recipe and the server's tests link", "internal/servingattempt/doc.go", false, with(serving, []string{"proof"})},
		{"the capability runtime", "internal/capabilityruntime/doc.go", false, with(serving, []string{"proof"})},
		{"text generation, which recipe and longform link", "internal/textgeneration/doc.go", false, with(serving, []string{"guard", "proof"})},
		{"the model's command-line opening, which recipe and evaluate link", "internal/modelcli/doc.go", false, with(serving, evaluate, []string{"proof"})},
		{"the server", "internal/server/doc.go", false, with(serving, []string{"proof"})},
		{"the video runtime, which recipe links for every task", "internal/latentvideo/doc.go", false, with(serving, []string{"proof"})},
		{"a test of a package recipe links", "internal/server/server_test.go", false, with()},
		{"an external test of a package recipe links", "internal/server/external_test.go", false, with()},
		{"a package's test data", "internal/server/testdata/request.json", false, with()},
		{"a fixture no command reads", "fixtures/other.json", false, with()},
		{"the protocol input the proof is grounded on", e4bProtocol, false, with([]string{"proof"})},
		{"a medium the protocol input sends", "fixtures/e4b_protocol/image.png", false, with([]string{"proof"})},
		{"the guard's corpus", guardCorpus, false, with([]string{"guard"})},
		{"a test of a package a go run links", "internal/evaluation/evaluation_test.go", false, with()},
		{"a package no command links", "internal/unlinked/doc.go", false, with()},
		{"a file no command reads", "docs/notes.md", false, with()},
		{"a test of the code that builds commands", "cmd/validate/run_test.go", false, with()},
		{"a validator edit that changes no command", "cmd/validate/doc.go", false, with()},
		{"a kernel", "kernels/cuda/ops.cu", false, with(everyone)},
		{"the module's requirements", "go.mod", false, with(everyone)},
	} {
		if change.delete {
			testcheck.NoError(t, os.Remove(filepath.Join(repository, filepath.FromSlash(change.file))))
		} else {
			existing, _ := os.ReadFile(filepath.Join(repository, filepath.FromSlash(change.file)))
			text := string(existing) + "\n"
			if strings.HasSuffix(change.file, ".go") && len(existing) == 0 {
				text = "package " + packageOf(path.Dir(change.file)) + "\n"
			}
			write(change.file, text)
		}
		after := commit(change.name)
		reached := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", commandRecord(t, before, "/stores/selected", cells), cells))(t)
		var got []string
		for _, each := range cells {
			if reached(each) {
				got = append(got, each.ModelName)
			}
		}
		sort.Strings(got)
		if !slices.Equal(got, change.want) {
			t.Errorf("a change to %s (%s) reaches %v, want %v", change.name, change.file, got, change.want)
		}
		// What the cycle's trigger counts inside a cell's command reaches that cell.
		trigger, closures := surface(), map[string]map[string]bool{}
		for _, each := range cells {
			// No command is bound for the unbound cell, which every change reaches.
			if each.Validation == unboundValidation {
				continue
			}
			_, args, _, err := cellCommand(each, "/stores/selected")
			testcheck.NoError(t, err)
			build := commandBuild(args)
			closure, listed := closures[strings.Join(build, " ")]
			if !listed {
				closure = testcheck.Must(scorecard.CommandClosure(t.Context(), repository, build...))(t)
				closures[strings.Join(build, " ")] = closure
			}
			if scorecard.TouchesSurface(repository, change.file, trigger) && scorecard.TouchesSurface(repository, change.file, closure) && !reached(each) {
				t.Errorf("a change to %s (%s) starts a cycle and is in %s's command, which the cycle would leave unchosen", change.name, change.file, each.ModelName)
			}
		}
		before = after
	}

	// A cell binding could not judge is measured whatever changed, and nothing changed reaches no bound cell.
	unjudged := cell("unjudged", recipe.TaskInference, servingValidation)
	unjudged.Withheld = "a component with no live file"
	reached := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", commandRecord(t, before, "/stores/selected", cells), append(slices.Clone(cells), unjudged)))(t)
	if !reached(unjudged) || reached(cells[0]) {
		t.Errorf("with nothing changed a cell binding could not judge is reached %t and a serving cell %t, want true and false", reached(unjudged), reached(cells[0]))
	}
	// A missing binding, an altered argument and a different data root
	// each invalidate only the affected command, even without a code edit.
	first, other := cells[0], cells[1]
	stale := func(store string, changeArg bool) *scorecard.Record {
		name, args, env, err := cellCommand(first, store)
		testcheck.NoError(t, err)
		if changeArg {
			args = append(args, "-previous-flag")
		}
		record := commandRecord(t, before, "/stores/selected", cells)
		input := fmt.Sprintf("%q %q %q", name, args, cellEnvironment(first.Validation, env))
		update := map[string]map[string]string{"cell_commands": {cellKey(first): fmt.Sprintf("%x", sha256.Sum256([]byte(input)))}}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(update))(t), record))
		return record
	}
	for name, old := range map[string]*scorecard.Record{
		"missing":     commandRecord(t, before, "/stores/selected", []ModelValidation{other}),
		"argument":    stale("/stores/selected", true),
		"environment": stale("/other/store", false),
	} {
		chosen := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", old, cells))(t)
		if !chosen(first) || chosen(other) {
			t.Errorf("%s: first reached %t, other %t, want true and false", name, chosen(first), chosen(other))
		}
	}
	upgraded := commandRecord(t, before, "/stores/selected", cells)
	upgraded.MachineIdentity = "another driver"
	for _, old := range []*scorecard.Record{{Commit: before}, commandRecord(t, before, "/other/store", cells), upgraded} {
		chosen := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", old, cells))(t)
		if !chosen(first) || !chosen(other) {
			t.Error("a legacy record, a different environment or another driver left a cell unmeasured")
		}
	}
	// Without a record to compare with, every cell is measured.
	if all := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", nil, cells))(t); !all(cells[0]) {
		t.Error("with no scorecard record a serving cell is left unmeasured")
	}
}

// TestAssemblyReachesLinkedCells holds a cell's reach to the assembly its command's binary compiles (SQA-787): in a
// module whose evaluate command links a package of Go and an assembly kernel and whose recipe command does not, an edit
// of the kernel alone, its renaming and its deletion each reach the benchmark cell evaluate runs and leave the serving
// cell recipe runs standing, and a kernel of a package no command links reaches neither. Go files alone had been read,
// so an edit of internal/hostexpert's AVX2 kernels chose no cell.
func TestAssemblyReachesLinkedCells(t *testing.T) {
	t.Parallel()
	repository, _ := fixtureRepository(t)
	git := func(args ...string) string {
		return runTestGit(t, repository, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	write := func(file, text string) { testcheck.WriteTextFile(t, repository, file, text) }
	write("go.mod", "module overgo\n\ngo 1.26\n")
	write("cmd/evaluate/main.go", "package main\n\nimport _ \"overgo/internal/hostkernel\"\n\nfunc main() {}\n")
	write("cmd/recipe/main.go", "package main\n\nimport _ \"overgo/internal/servingattempt\"\n\nfunc main() {}\n")
	write("internal/servingattempt/doc.go", "package servingattempt\n")
	write("internal/hostkernel/rows.go", "package hostkernel\n")
	write("internal/hostkernel/rows.s", "// base\n")
	write("internal/unlinked/doc.go", "package unlinked\n")
	write("internal/unlinked/rows.s", "// base\n")
	git("add", "-A")
	git("commit", "-q", "-m", "the fixture's commands")
	before := git("rev-parse", "HEAD")
	cell := func(name string, task recipe.Task, validation string) ModelValidation {
		return ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name),
			ModelName: name, Kind: task, Validation: validation, Location: "/models/" + name + ".gguf", Directory: "/models/" + name,
		}
	}
	cells := []ModelValidation{cell("benchmark", recipe.TaskInference, "mmlu-pro"), cell("serving", recipe.TaskInference, servingValidation)}
	for _, change := range []struct {
		name string
		make func()
		want []string
	}{
		{"an edit of the kernel alone", func() { write("internal/hostkernel/rows.s", "// shipped\n") }, []string{"benchmark"}},
		{"the kernel renamed", func() { git("mv", "internal/hostkernel/rows.s", "internal/hostkernel/kernel.s") }, []string{"benchmark"}},
		{"the kernel deleted", func() { git("rm", "-q", "internal/hostkernel/kernel.s") }, []string{"benchmark"}},
		{"a kernel of a package no command links", func() { write("internal/unlinked/rows.s", "// shipped\n") }, nil},
	} {
		change.make()
		git("add", "-A")
		git("commit", "-q", "-m", change.name)
		reached := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", commandRecord(t, before, "/stores/selected", cells), cells))(t)
		var got []string
		for _, each := range cells {
			if reached(each) {
				got = append(got, each.ModelName)
			}
		}
		if !slices.Equal(got, change.want) {
			t.Errorf("%s reaches %v, want %v", change.name, got, change.want)
		}
		before = git("rev-parse", "HEAD")
	}
}
