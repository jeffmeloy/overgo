package plan

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestATestThatStopsSpawningIsReadAgain holds a kept mark that a test starts a process to the code it was kept over
// (SQA-712): it stands while nothing in the test's package has changed since the commit it was kept at, so the test
// runs without the coverage its process's code would waste, and once the package changes the test runs with coverage
// again, so a test moved into its own process regains what it executes. A reach that never spawned, or one kept at a
// commit the checkout cannot compare to, is read anew.
func TestATestThatStopsSpawningIsReadAgain(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := func(args ...string) string {
		t.Helper()
		command := exec.Command("git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-c", "commit.gpgsign=false"}, args...)...)
		out := testcheck.Must(command.CombinedOutput())(t)
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "p"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "p", "p_test.go"), []byte("package p\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "other.txt"), []byte("one\n"), 0o600))
	git("add", "-A")
	git("commit", "-q", "-m", "kept")
	kept := ExecutedReach{Commit: git("rev-parse", "HEAD"), Spawns: true}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "other.txt"), []byte("two\n"), 0o600))
	if !StillSpawns(root, "./p", kept) {
		t.Fatal("a spawning mark was dropped though nothing in its test's package changed")
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "p", "p_test.go"), []byte("package p\n\n// Moved in process.\n"), 0o600))
	if StillSpawns(root, "./p", kept) {
		t.Fatal("a spawning mark stood though its test's package changed since it was kept")
	}
	for name, reach := range map[string]ExecutedReach{"never spawned": {Commit: kept.Commit}, "unknown commit": {Commit: strings.Repeat("ab", 20), Spawns: true}} {
		if StillSpawns(root, "./p", reach) {
			t.Errorf("a reach that %s was read as still spawning", name)
		}
	}
}
