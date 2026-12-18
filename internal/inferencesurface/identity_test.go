package inferencesurface

import (
	"os"
	"overgo/internal/devicelibraries"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestCapabilityIdentityMovesOnlyWithItsOwnSources counts a tree with two
// capabilities and holds each identity to what its results depend on. A
// source outside an identity's closure leaves it where it was. A source of
// its closure, a file it embeds, a kernel source where it runs kernels, a
// source of the executor, a source of the catalog and a build setting each
// move it; the capability that runs no kernel keeps its identity when a
// kernel source changes. A read of the environment nothing declares leaves
// the package that reaches it with no identity. In a process, a library on
// the search path and the value of a result setting each move the identity,
// and a build that counted nothing holds none, so it gives again nothing an
// older process answered.
func TestCapabilityIdentityMovesOnlyWithItsOwnSources(t *testing.T) {
	root := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content) }
	write("go.mod", "module fixture\n\ngo 1.26\n")
	write("internal/mediacapability/catalog.go", "package mediacapability\n\nimport (\n\t_ \"fixture/internal/capabilityruntime\"\n\t_ \"fixture/internal/picture\"\n\t_ \"fixture/internal/speech\"\n)\n")
	write("internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	write("internal/picture/picture.go", "package picture\n\nimport (\n\t_ \"embed\"\n\n\t_ \"fixture/internal/cuda/kernel\"\n\t_ \"fixture/internal/shared\"\n)\n\n//go:embed profile.json\nvar profile []byte\n")
	write("internal/picture/profile.json", `{"steps":4}`)
	write("internal/speech/speech.go", "package speech\n\nimport _ \"fixture/internal/shared\"\n")
	write("internal/shared/shared.go", "package shared\n")
	write("internal/cuda/kernel/kernel.go", "package kernel\n")
	write("internal/training/train.go", "package training\n")
	write("kernels/manifest.json", "{}")
	write("kernels/cuda/ops.cu", "")
	ctx := t.Context()
	const picture, speech = "fixture/internal/picture", "fixture/internal/speech"
	count := func() map[string]string {
		t.Helper()
		counted, _, err := identities(ctx, root)
		testcheck.NoError(t, err)
		return counted
	}
	before := count()
	if before[picture] == "" || before[speech] == "" || before[picture] == before[speech] {
		t.Fatalf("the tree counts %v: want an identity for each capability's package, and not the same one", before)
	}
	for _, change := range []struct {
		what, file, content string
		moves               []string
	}{
		{"a source no capability depends on", "internal/training/train.go", "package training // changed\n", nil},
		{"a source of one capability", "internal/picture/picture.go", "package picture\n\nimport (\n\t_ \"embed\"\n\n\t_ \"fixture/internal/cuda/kernel\"\n\t_ \"fixture/internal/shared\"\n)\n\n//go:embed profile.json\nvar profile []byte // changed\n", []string{picture}},
		{"a file one capability embeds", "internal/picture/profile.json", `{"steps":8}`, []string{picture}},
		{"a kernel source", "kernels/cuda/ops.cu", "__global__ void op() {}\n", []string{picture}},
		{"a source both depend on", "internal/shared/shared.go", "package shared // changed\n", []string{picture, speech}},
		{"a source of the executor", "internal/capabilityruntime/runtime.go", "package capabilityruntime // changed\n", []string{picture, speech}},
		{"a source of the catalog", "internal/mediacapability/catalog.go", "package mediacapability\n\nimport (\n\t_ \"fixture/internal/capabilityruntime\"\n\t_ \"fixture/internal/picture\"\n\t_ \"fixture/internal/speech\"\n) // changed\n", []string{picture, speech}},
	} {
		write(change.file, change.content)
		after := count()
		var moved []string
		for _, entry := range []string{picture, speech} {
			if after[entry] != before[entry] {
				moved = append(moved, entry)
			}
		}
		if !slices.Equal(moved, change.moves) {
			t.Errorf("%s moved the identities of %v; want %v", change.what, moved, change.moves)
		}
		before = after
	}

	t.Setenv("GOFLAGS", "-tags=wide")
	if tagged := count(); tagged[picture] == before[picture] || tagged[speech] == before[speech] {
		t.Error("a build setting left an identity where it was")
	}
	t.Setenv("GOFLAGS", "")

	write("internal/speech/speech.go", "package speech\n\nimport (\n\t\"os\"\n\n\t_ \"fixture/internal/shared\"\n)\n\nvar precision = os.Getenv(\"FIXTURE_PRECISION\")\n")
	counted, refused, err := identities(ctx, root)
	testcheck.NoError(t, err)
	if _, held := counted[speech]; held || len(refused[speech]) != 1 || !strings.HasSuffix(refused[speech][0], `speech.go reads "FIXTURE_PRECISION"`) || counted[picture] == "" {
		t.Errorf("a read of the environment nothing declares counted %v and refused %v; want the package that reads it refused with the read, and the other counted", counted, refused)
	}
	write("internal/envsetting/envsetting.go", "package envsetting\n\nimport \"os\"\n\nfunc Result(name string) string { return os.Getenv(name) }\n\nfunc Neutral(name, because string) string { return os.Getenv(name) }\n")
	write("internal/speech/speech.go", "package speech\n\nimport (\n\t\"fixture/internal/envsetting\"\n\t_ \"fixture/internal/shared\"\n)\n\nvar toolkit, trace = envsetting.Result(\"CUDA_PATH\"), envsetting.Neutral(\"OVERGO_LEDGER_TRACE\", \"a trace\")\n")
	if declared := count(); declared[speech] == "" || settingNames(strings.SplitN(declared[speech], settingsMark, 2)[1])[0] != "CUDA_PATH" {
		t.Errorf("a package that reads a result setting and a neutral one through envsetting is counted %q: want the result setting among its settings", declared[speech])
	}

	// In a process: the libraries and the settings it computes under.
	directory := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(directory, "lib64"), 0o755))
	library := filepath.Join(directory, "lib64", libraries()[0])
	testcheck.NoError(t, os.WriteFile(library, []byte("driver 1"), 0o644))
	settings := map[string]string{"CUDA_PATH": directory}
	lookup := func(name string) string { return settings[name] }
	executable, beside := filepath.Join(t.TempDir(), "server.exe"), t.TempDir()
	first := environment(lookup, settingNames("CUDA_PATH"), executable, beside)
	if again := environment(lookup, settingNames("CUDA_PATH"), executable, beside); again != first || !strings.Contains(first, library) {
		t.Fatalf("the environment reads %q then %q: want the same twice, naming the library in CUDA_PATH's lib64", first, again)
	}
	testcheck.NoError(t, os.WriteFile(library, []byte("driver 2 is longer"), 0o644))
	updated := environment(lookup, settingNames("CUDA_PATH"), executable, beside)
	if updated == first {
		t.Error("a changed library left the environment where it was")
	}
	settings["CUDA_PATH"] = t.TempDir()
	if environment(lookup, settingNames("CUDA_PATH"), executable, beside) == updated {
		t.Error("a changed result setting left the environment where it was")
	}
	// A library the machine holds beside overgo's data and on no search path is one a result can depend on.
	placed := filepath.Join(beside, libraries()[len(libraries())-1])
	unplaced := environment(lookup, settingNames("CUDA_PATH"), executable, beside)
	testcheck.NoError(t, os.WriteFile(placed, []byte("part"), 0o644))
	if after := environment(lookup, settingNames("CUDA_PATH"), executable, beside); after == unplaced || !strings.Contains(after, placed) {
		t.Error("a library placed beside overgo's data left the environment where it was")
	}
	settings["OVERGO_LEDGER_TRACE"] = "1"
	withTrace := environment(lookup, settingNames("CUDA_PATH"), executable, beside)
	delete(settings, "OVERGO_LEDGER_TRACE")
	if environment(lookup, settingNames("CUDA_PATH"), executable, beside) != withTrace {
		t.Error("a name that changes no result moved the environment")
	}

	held := stamp
	defer func() { stamp = held }()
	stamp = ""
	if identity, held := Execution(picture); held || identity != "" || Linked() != "" {
		t.Errorf("a build that counted nothing holds identity %q and passes on the flag %q", identity, Linked())
	}
	stamp = picture + "=" + before[picture] + "," + speech + "=" + before[speech]
	if linked := Linked(); linked != "-X=overgo/internal/inferencesurface.stamp="+stamp {
		t.Errorf("a counted build passes on the flag %q; want the one that sets this package's stamp to its own count", linked)
	}
	one, heldOne := Execution(picture)
	other, heldOther := Execution(speech)
	if _, heldNone := Execution("fixture/internal/training"); !heldOne || !heldOther || heldNone || one == other || one == before[picture] {
		t.Errorf("a counted build holds %q (%t) and %q (%t), and one for an uncounted package: %t; want one for each counted package, each joined with the process's environment", one, heldOne, other, heldOther, heldNone)
	}
	stamp = picture + "=" + strings.Repeat("0", len(before[picture]))
	if moved, _ := Execution(picture); moved == one {
		t.Error("another count gave the same identity")
	}
	// A result setting a package's code reads moves its identity in a process, and not another package's.
	stamp = picture + "=" + before[picture] + settingsMark + "FIXTURE_PRECISION," + speech + "=" + before[speech]
	t.Setenv("FIXTURE_PRECISION", "bf16")
	read, _ := Execution(picture)
	spoken, _ := Execution(speech)
	t.Setenv("FIXTURE_PRECISION", "f32")
	if again, _ := Execution(picture); again == read {
		t.Error("the value of a result setting the package reads left its identity where it was")
	}
	if again, _ := Execution(speech); again != spoken {
		t.Error("the value of a result setting another package reads moved this one's identity")
	}
}

// TestEvaluationIdentityIsItsModelsWithTheSourcesThatAskIt counts a tree that
// holds a text runner and the three packages that put an evaluation's cases
// to a model. The runner has an identity though the catalog imports no such
// package. A source of a binder moves the count of the binders and no
// package's identity; a source a binder reaches that is no model's moves
// neither; a source of the runner moves the runner's identity and not the
// binders' count. In a process, an evaluation's identity is held when the
// build counted both the model's package and the binders, and moves with
// either; a tree without one of the binders counts none, and its build keeps
// an evaluation's answers no longer than it did.
func TestEvaluationIdentityIsItsModelsWithTheSourcesThatAskIt(t *testing.T) {
	root := evaluationFixture(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content) }
	ctx := t.Context()
	const runner, speech = "fixture/internal/inference", "fixture/internal/speech"
	count := func() map[string]string {
		t.Helper()
		counted, refused, err := identities(ctx, root)
		if err != nil || len(refused) != 0 {
			t.Fatalf("the tree counts with %v, refusing %v", err, refused)
		}
		return counted
	}
	before := count()
	if before[runner] == "" || before[speech] == "" || before[evaluationCount] == "" {
		t.Fatalf("the tree counts %v: want an identity for the runner, one for the capability, and a count of the binders", before)
	}
	for _, change := range []struct {
		what, file, content string
		moves               []string
	}{
		{"the command that opens the model", "cmd/evaluate/main.go", "package main\n\nimport (\n\t_ \"fixture/internal/evaluation\"\n\t_ \"fixture/internal/modelcli\"\n)\n\nfunc main() {} // changed\n", []string{evaluationCount}},
		{"the package that asks each case", "internal/evaluation/ask.go", "package evaluation\n\nimport (\n\t_ \"fixture/internal/inference\"\n\t_ \"fixture/internal/scoring\"\n\t_ \"fixture/internal/speech\"\n) // changed\n", []string{evaluationCount}},
		{"the opener of a text model", "internal/modelcli/open.go", "package modelcli\n\nimport _ \"fixture/internal/inference\" // changed\n", []string{evaluationCount}},
		{"a source a binder reaches that is no model's", "internal/scoring/scoring.go", "package scoring // changed\n", nil},
		{"an unembedded runner fixture", "internal/inference/testdata/reference.json", "{}", nil},
		{"a source of the runner", "internal/inference/runner.go", "package inference // changed\n", []string{runner}},
		{"a source of another model", "internal/speech/speech.go", "package speech // changed\n", []string{speech}},
	} {
		write(change.file, change.content)
		after := count()
		var moved []string
		for _, entry := range []string{evaluationCount, runner, speech} {
			if after[entry] != before[entry] {
				moved = append(moved, entry)
			}
		}
		if !slices.Equal(moved, change.moves) {
			t.Errorf("%s moved %v; want %v", change.what, moved, change.moves)
		}
		before = after
	}

	held := stamp
	defer func() { stamp = held }()
	link := func(entries ...string) {
		var parts []string
		for _, entry := range entries {
			parts = append(parts, entry+"="+before[entry])
		}
		stamp = strings.Join(parts, ",")
	}
	link(runner, speech, evaluationCount)
	text, heldText := Evaluation(runner)
	spoken, heldSpoken := Evaluation(speech)
	served, _ := Execution(runner)
	if _, heldNone := Evaluation("fixture/internal/scoring"); !heldText || !heldSpoken || heldNone || text == spoken || text == served {
		t.Fatalf("a counted build holds the evaluation identities %q (%t) and %q (%t), one for an uncounted package: %t, and serves the runner under %q; want one for each counted package, each its own", text, heldText, spoken, heldSpoken, heldNone, served)
	}
	link(runner, speech)
	if identity, held := Evaluation(runner); held || identity != "" {
		t.Errorf("a build that counted no binders holds the evaluation identity %q", identity)
	}
	before[evaluationCount] = strings.Repeat("0", len(before[evaluationCount]))
	link(runner, speech, evaluationCount)
	if moved, _ := Evaluation(runner); moved == text {
		t.Error("another count of the binders gave the same evaluation identity")
	}

	testcheck.NoError(t, os.RemoveAll(filepath.Join(root, "internal", "modelcli")))
	write("cmd/evaluate/main.go", "package main\n\nimport _ \"fixture/internal/evaluation\"\n\nfunc main() {}\n")
	if partial := count(); partial[evaluationCount] != "" || partial[runner] == "" {
		t.Errorf("a tree without one of the binders counts %v; want no count of the binders, and the runner's identity still", partial)
	}
}

// environment is what a process's identity joins, as lookup and the disk give it: the value of each result setting
// names holds, then each library as a change to it shows, as processEnvironment reads them.
func environment(lookup func(string) string, names []string, executable, beside string) string {
	return settingValues(lookup, names) + libraryFacts(lookup, executable, beside)
}

// TestTheLibraryFactsNameTheLinuxLibraries holds the execution identity's library facts to every NVIDIA library the
// directories the CUDA libraries load from hold, so a driver, cuBLAS or cuDNN update changes the identity of every
// reading that used it: the facts searched Windows's system directory and found none of the four on Linux (SQA-706).
func TestTheLibraryFactsNameTheLinuxLibraries(t *testing.T) {
	t.Parallel()
	facts := libraryFacts(os.Getenv, filepath.Join(t.TempDir(), "overgo"), t.TempDir())
	for _, library := range libraries() {
		held := false
		for _, directory := range devicelibraries.ToolkitSearchDirs(os.Getenv("CUDA_PATH"), os.Getenv("CUDA_HOME")) {
			if info, err := os.Stat(filepath.Join(directory, library)); err == nil && !info.IsDir() {
				held = true
			}
		}
		if named := strings.Contains(facts, "library "+library+" "); named != held {
			t.Errorf("the facts name %s %t; the CUDA libraries' directories hold it %t:\n%s", library, named, held, facts)
		}
	}
	if facts == "" {
		t.Log("no NVIDIA library is installed here")
	}
}

// TestAssemblyChangesExecutionIdentity holds the execution identities and the inference surface's digest to the
// assembly a package of their closure compiles (SQA-787): in a tree whose picture capability and text runner link a
// package of Go and an assembly kernel, and whose speech capability does not, an edit of the kernel alone, and then its
// renaming, each move the picture's and the text runner's identities and the surface's digest, and leave the speech
// identity where it was. Go files alone had been counted, and an edit of internal/hostexpert's AVX2 kernels kept every
// identity.
func TestAssemblyChangesExecutionIdentity(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content) }
	kernel := func(body string) string {
		return "#include \"textflag.h\"\n\nTEXT ·rows(SB), NOSPLIT, $0\n\t" + body + "\n"
	}
	write("go.mod", "module fixture\n\ngo 1.26\n")
	write("internal/mediacapability/catalog.go", "package mediacapability\n\nimport (\n\t_ \"fixture/internal/capabilityruntime\"\n\t_ \"fixture/internal/picture\"\n\t_ \"fixture/internal/speech\"\n)\n")
	write("internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	write("internal/picture/picture.go", "package picture\n\nimport _ \"fixture/internal/hostkernel\"\n")
	write("internal/speech/speech.go", "package speech\n")
	write("internal/inference/inference.go", "package inference\n\nimport _ \"fixture/internal/hostkernel\"\n")
	write("internal/cuda/executor/executor.go", "package executor\n")
	write("internal/modelrecipe/recipe.go", "package modelrecipe\n")
	write("internal/hostkernel/rows.go", "package hostkernel\n\nfunc rows()\n")
	write("internal/hostkernel/rows.s", kernel("RET"))
	write("kernels/manifest.json", "{}")
	write("kernels/cuda/ops.cu", "")
	const picture, speech, runner = "fixture/internal/picture", "fixture/internal/speech", "fixture/internal/inference"
	count := func() (map[string]string, string) {
		t.Helper()
		counted, _, err := identities(t.Context(), root)
		testcheck.NoError(t, err)
		return counted, testcheck.Must(computeSurface(t.Context(), root))(t)
	}
	before, surface := count()
	for _, change := range []struct {
		what string
		make func() error
	}{
		{"an edit of the kernel alone", func() error { write("internal/hostkernel/rows.s", kernel("MOVQ $0, AX\n\tRET")); return nil }},
		{"the kernel renamed", func() error {
			return os.Rename(filepath.Join(root, "internal/hostkernel/rows.s"), filepath.Join(root, "internal/hostkernel/rows_kernel.s"))
		}},
	} {
		testcheck.NoError(t, change.make())
		after, digest := count()
		if after[picture] == before[picture] || after[runner] == before[runner] || digest == surface {
			t.Errorf("%s left the picture's identity moved %t, the text runner's %t and the surface's digest %t: want all three moved",
				change.what, after[picture] != before[picture], after[runner] != before[runner], digest != surface)
		}
		if after[speech] != before[speech] {
			t.Errorf("%s moved the identity of the speech capability, which links no assembly", change.what)
		}
		before, surface = after, digest
	}
}

func evaluationFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content) }
	write("go.mod", "module fixture\n\ngo 1.26\n")
	write("internal/mediacapability/catalog.go", "package mediacapability\n\nimport (\n\t_ \"fixture/internal/capabilityruntime\"\n\t_ \"fixture/internal/speech\"\n)\n")
	write("internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	write("internal/speech/speech.go", "package speech\n")
	write("internal/inference/runner.go", "package inference\n")
	write("internal/scoring/scoring.go", "package scoring\n")
	write("internal/evaluation/ask.go", "package evaluation\n\nimport (\n\t_ \"fixture/internal/inference\"\n\t_ \"fixture/internal/scoring\"\n\t_ \"fixture/internal/speech\"\n)\n")
	write("internal/modelcli/open.go", "package modelcli\n\nimport _ \"fixture/internal/inference\"\n")
	write("cmd/evaluate/main.go", "package main\n\nimport (\n\t_ \"fixture/internal/evaluation\"\n\t_ \"fixture/internal/modelcli\"\n)\n\nfunc main() {}\n")
	write("kernels/manifest.json", "{}")
	write("kernels/cuda/ops.cu", "")

	return root
}

// TestPilotEditsPreserveEvaluationExecution checks the actual count with a
// study command importing both the research code and the answer producer.
func TestPilotEditsPreserveEvaluationExecution(t *testing.T) {
	t.Parallel()
	root := evaluationFixture(t)
	write := func(path, content string) { testcheck.WriteTextFile(t, root, path, content) }
	write("cmd/evaluate/main.go", "package main\nimport (\n _ \"fixture/internal/pilot\"\n _ \"fixture/internal/evaluation\"\n)\nfunc main() {}\n")
	const study = "internal/pilot/study.go"
	write(study, "package pilot\nimport _ \"fixture/internal/evaluation\"\nconst Research = 1\n")
	count := func() string {
		t.Helper()
		counted, refused, err := identities(t.Context(), root)
		if err != nil || len(refused) > 0 || counted[evaluationCount] == "" {
			t.Fatal("no evaluation identity", refused, err)
		}
		return counted[evaluationCount]
	}
	before := count()
	write(study, "package pilot\nimport _ \"fixture/internal/evaluation\"\nconst Research = 2\n")
	if count() != before {
		t.Fatal("research edit invalidated evaluation answers")
	}
	const score = "internal/evaluation/score.go"
	write(score, "package evaluation\nfunc Score() bool{return true}\n")
	first := count()
	write(score, "package evaluation\nfunc Score() bool{return false}\n")
	if first == before || count() == first {
		t.Fatal("a scorer edit kept evaluation answers")
	}
}
