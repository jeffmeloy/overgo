package main

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// chosenCells exercises the source comparison used to check a named
// result. Only the request decides whether to schedule a measurement.
func chosenCells(ctx context.Context, root, storeRoot, commit string, registered []ModelValidation) (func(ModelValidation) bool, error) {
	code, err := newCodeReach(ctx, root)
	if err != nil {
		return nil, err
	}
	changed, err := code.changed(commit)
	if err != nil {
		return nil, err
	}
	moved := map[string]bool{}
	for _, cell := range registered {
		args, digest, err := boundCommand(cell, storeRoot)
		if err != nil {
			return nil, err
		}
		why, err := code.reaches(cell, args, digest, commit, changed)
		if err != nil {
			return nil, err
		}
		moved[cellKey(cell)] = why != ""
	}
	return func(cell ModelValidation) bool { return moved[cellKey(cell)] }, nil
}

// Source checks follow the actual command, including linked packages,
// compiled kernels and explicitly consumed files.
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
	)
	evaluate, everyone := []string{"benchmark", "judge", "upscale"}, []string{"benchmark", "guard", "judge", "proof", "upscale"}
	everyone = append(everyone, serving...)
	with := func(groups ...[]string) []string {
		var names []string
		for _, group := range groups {
			names = append(names, group...)
		}
		sort.Strings(names)
		return slices.Compact(names)
	}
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
		reached := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", before, cells))(t)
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
		before = after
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
		reached := testcheck.Must(chosenCells(t.Context(), repository, "/stores/selected", before, cells))(t)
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
