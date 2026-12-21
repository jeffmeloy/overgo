package runrecord

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestVerifyingCommitRequiresCleanWorktree(t *testing.T) {
	root := t.TempDir()
	git := func(args ...string) string {
		t.Helper()
		command := exec.Command("git", append([]string{"-C", root}, args...)...)
		output, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, output)
		}
		return strings.TrimSpace(string(output))
	}
	git("init")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, root, "source.go", "package source\n")
	git("add", "source.go")
	git("commit", "-m", "fixture")
	want := git("rev-parse", "HEAD")
	if got, err := VerifyingCommit(root); err != nil || got != want {
		t.Fatalf("clean verifying commit = %q, %v; want %q", got, err, want)
	}

	testcheck.WriteTextFile(t, root, "docs/sqa_findings.json", "review in progress")
	git("add", "docs/sqa_findings.json")
	for _, name := range []string{"docs/sqa.md", "README.md", "skill.md", "SECURITY.md", "licenses/terms"} {
		testcheck.WriteTextFile(t, root, name, "review")
	}
	if got, err := VerifyingCommit(root); err != nil || got != want {
		t.Fatalf("review-only edits refused: %q, %v", got, err)
	}
	for _, name := range []string{"kernels/ops.cu", "internal/demo/testdata/input.txt", "docs/verification/bounds.json", "fixtures/prompt.json", "docs/plan.json"} {
		testcheck.WriteTextFile(t, root, name, "changed")
		if _, err := VerifyingCommit(root); err == nil || !strings.Contains(err.Error(), "dirty") {
			t.Errorf("uncommitted input %s was not refused: %v", name, err)
		}
		testcheck.NoError(t, os.Remove(filepath.Join(root, name)))
	}
	testcheck.WriteTextFile(t, root, "source.go", "package changed\n")
	if _, err := VerifyingCommit(root); err == nil || !strings.Contains(err.Error(), "dirty") {
		t.Fatalf("tracked change error = %v", err)
	}
	git("restore", "source.go")
	testcheck.WriteTextFile(t, root, "untracked.go", "package source\n")
	if _, err := VerifyingCommit(root); err == nil || !strings.Contains(err.Error(), "dirty") {
		t.Fatalf("untracked source error = %v", err)
	}
}
