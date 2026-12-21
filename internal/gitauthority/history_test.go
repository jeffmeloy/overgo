package gitauthority

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestRepositoryEnvironmentRemovesGitOverrides(t *testing.T) {
	t.Setenv("OVERGO_GIT_AUTHORITY_SENTINEL", "preserved")
	t.Setenv("GIT_DIR", t.TempDir())
	t.Setenv("GIT_WORK_TREE", t.TempDir())
	t.Setenv("GIT_COMMON_DIR", t.TempDir())
	t.Setenv("GIT_OBJECT_DIRECTORY", t.TempDir())
	t.Setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", t.TempDir())
	t.Setenv("GIT_CONFIG_COUNT", "1")

	preserved := false
	for _, entry := range RepositoryEnvironment() {
		name, value, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(strings.ToUpper(name), "GIT_") {
			t.Fatalf("Git override survived authority environment: %q", entry)
		}
		if name == "OVERGO_GIT_AUTHORITY_SENTINEL" && value == "preserved" {
			preserved = true
		}
	}
	if !preserved {
		t.Fatalf("non-Git environment was removed from authority command; process environment has %d entries", len(os.Environ()))
	}
}

func TestReaderEnvironmentDisablesOptionalLocksAfterRemovingGitOverrides(t *testing.T) {
	t.Setenv("OVERGO_GIT_AUTHORITY_SENTINEL", "preserved")
	t.Setenv("GIT_DIR", t.TempDir())
	t.Setenv("GIT_OPTIONAL_LOCKS", "1")

	preserved := false
	optionalLocks := 0
	for _, entry := range ReaderEnvironment() {
		name, value, _ := strings.Cut(entry, "=")
		switch {
		case strings.EqualFold(name, "GIT_OPTIONAL_LOCKS"):
			optionalLocks++
			if value != "0" {
				t.Fatalf("reader optional-lock policy = %q, want 0", value)
			}
		case strings.HasPrefix(strings.ToUpper(name), "GIT_"):
			t.Fatalf("Git override survived reader environment: %q", entry)
		case name == "OVERGO_GIT_AUTHORITY_SENTINEL" && value == "preserved":
			preserved = true
		}
	}
	if optionalLocks != 1 {
		t.Fatalf("reader optional-lock policy count = %d, want 1", optionalLocks)
	}
	if !preserved {
		t.Fatal("reader environment removed a non-Git variable")
	}
}

func TestRepositoryRootUsesExplicitRepository(t *testing.T) {
	repository := t.TempDir()
	foreign := t.TempDir()
	gitTestCommand(t, repository, "init", "-q")
	gitTestCommand(t, foreign, "init", "-q")
	t.Setenv("GIT_DIR", filepath.Join(foreign, ".git"))
	t.Setenv("GIT_WORK_TREE", foreign)
	if _, err := RepositoryRoot(t.Context(), repository); err != nil {
		t.Fatalf("explicit repository root was redirected by ambient Git state: %v", err)
	}
	subdirectory := filepath.Join(repository, "nested")
	testcheck.NoError(t, os.Mkdir(subdirectory, 0o755))
	if _, err := RepositoryRoot(t.Context(), subdirectory); err == nil ||
		!strings.Contains(err.Error(), "exact repository root") {
		t.Fatalf("repository subdirectory result = %v", err)
	}
}

func gitTestCommand(t *testing.T, repository string, arguments ...string) string {
	t.Helper()
	command := exec.Command("git", append([]string{"--no-replace-objects"}, arguments...)...)
	command.Dir = repository
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v: %s", arguments, err, output)
	}
	return strings.TrimSpace(string(output))
}

// TestObjectsReadsManyInOneProcess holds Objects to answering every name it is asked in one git cat-file process, in
// the order asked, each file's bytes as the commit holds them, empty and blank-named ones among them, and leaving out a
// path the commit lacks (SQA-686: a judgment showed each of thousands of files by a git process of its own), and
// CleanHead to saying whether a checkout holds anything beside its commit (SQA-684).
func TestObjectsReadsManyInOneProcess(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := func(arguments ...string) {
		t.Helper()
		command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
		command.Dir = root
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
	}
	files := map[string]string{"a.go": "package a\n", "dir/b.go": "package b\n\nfunc B() {}\n", "empty.go": "", "with space.go": "package c\n"}
	for name, content := range files {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(root, name)), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, name), []byte(content), 0o600))
	}
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "fixture")
	names := []string{"HEAD:dir/b.go", "HEAD:gone.go", "HEAD:empty.go", "HEAD:with space.go", "HEAD:a.go"}
	objects := testcheck.Must(Objects(t.Context(), root, names))(t)
	for _, name := range names {
		content, found := objects[name]
		want, held := files[strings.TrimPrefix(name, "HEAD:")]
		if found != held || string(content) != want {
			t.Errorf("Objects read %s as %q (found %t); want %q (held %t)", name, content, found, want, held)
		}
	}
	if commit, clean, err := CleanHead(t.Context(), root); err != nil || !clean || len(commit) != 40 {
		t.Fatalf("a committed checkout reads %q, clean %t, %v; want its commit and clean", commit, clean, err)
	}
	for _, review := range []string{"README.md", "docs/sqa.md", "docs/sqa_findings.json", "licenses/notice"} {
		testcheck.WriteTextFile(t, root, review, "in progress")
	}
	git("add", "docs/sqa_findings.json")
	if _, clean, err := CleanHead(t.Context(), root); err != nil || !clean {
		t.Fatalf("review edits alone must leave the checkout usable: clean=%t err=%v", clean, err)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "new.go"), []byte("package a\n"), 0o600))
	if _, clean, err := CleanHead(t.Context(), root); err != nil || clean {
		t.Fatalf("a checkout holding an untracked file reads clean %t, %v; want it not clean", clean, err)
	}

	// Only the producer and the files it uses count for a named build.
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/produce/main.go", "package main\nimport _ \"fixture/lib\"\nfunc main(){}\n")
	testcheck.WriteTextFile(t, root, "lib/use.go", "package lib\nimport _ \"embed\"\n//go:embed data.txt\nvar text string\n")
	testcheck.WriteTextFile(t, root, "lib/data.txt", "input")
	testcheck.WriteTextFile(t, root, "lib/removed_test.go", "package lib\n")
	for _, command := range []string{"longform", "benchmark"} {
		testcheck.WriteTextFile(t, root, "cmd/"+command+"/main.go", "package main\nfunc main(){}\n")
	}
	git("add", "-A")
	git("commit", "-qm", "producer")
	testcheck.WriteTextFile(t, root, "cmd/other/main.go", "package main\nfunc main(){}\n")
	testcheck.WriteTextFile(t, root, "lib/use_test.go", "package lib\n")
	check := func(want string) {
		t.Helper()
		_, changes, err := ChangedInputs(t.Context(), root, "./cmd/produce")
		if err != nil || strings.Join(changes, ",") != want {
			t.Fatalf("producer inputs = %q, %v, want %q", changes, err, want)
		}
	}
	check("")
	for _, name := range []string{"lib/added.go", "lib/testdata/set 1.txt", "kernels/run.cu", "docs/verification/pin.json", "docs/image_video_validation.json", "compatibility.json"} {
		testcheck.WriteTextFile(t, root, name, "package lib\n")
		check(name)
		testcheck.NoError(t, os.Remove(filepath.Join(root, name)))
	}
	// The removed file is absent from go list, but mattered to the test binary.
	git("rm", "-q", "lib/removed_test.go")
	for _, name := range []string{"README.md", "docs/sqa.md", "docs/sqa_findings.json", "docs/plan.json", "licenses/terms", "internal/unlinked/source.go", "internal/unlinked/helper_test.go"} {
		testcheck.WriteTextFile(t, root, name, "updated")
	}
	for _, tc := range []struct {
		build, want []string
	}{
		{[]string{"-test", "-tags=modeltest", "./lib"}, []string{"lib/removed_test.go", "lib/use_test.go"}},
		{[]string{"./cmd/longform"}, []string{"README.md", "docs/sqa.md", "internal/unlinked/source.go"}},
		{[]string{"./cmd/benchmark"}, []string{"README.md"}},
		{[]string{"./cmd/produce"}, nil},
	} {
		_, changes, err := ChangedInputs(t.Context(), root, tc.build...)
		slices.Sort(changes)
		if err != nil || !slices.Equal(changes, tc.want) {
			t.Errorf("inputs for %v = %q, %v, want %q", tc.build, changes, err, tc.want)
		}
	}
	git("mv", "lib/data.txt", "lib/moved.txt")
	if _, changes, err := ChangedInputs(t.Context(), root, "./cmd/produce"); err == nil && len(changes) == 0 {
		t.Error("moving an embedded input kept the build clean")
	}
}
