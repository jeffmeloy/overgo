package plan

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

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

// TestExecutedFunctionsParsesAFileOnceWhileItIsUnchanged holds the reach of each lane test to one parse of each file
// its profile covers, while the file is unchanged (SQA-717: 28,133 parses in one web UI lane): two profiles over one
// file read its functions from one parse, and an edit to the file is read anew.
func TestExecutedFunctionsParsesAFileOnceWhileItIsUnchanged(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(source string) {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "x"), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "x", "x.go"), []byte(source), 0o600))
	}
	write("package x\n\nfunc A() {\n\t_ = 1\n}\n")
	profile := filepath.Join(t.TempDir(), "cover.out")
	testcheck.NoError(t, os.WriteFile(profile, []byte("mode: set\nm/x/x.go:3.10,5.2 1 1\n"), 0o600))
	first := testcheck.Must(ExecutedFunctions(root, "m", profile))(t)
	stat := testcheck.Must(os.Stat(filepath.Join(root, "x", "x.go")))(t)
	key := fmt.Sprintf("%s %d %d", filepath.Join(root, "x", "x.go"), stat.Size(), stat.ModTime().UnixNano())
	if _, kept := parsedFiles.Load(key); !kept || !slices.Equal(first, []string{"x/x.go A"}) {
		t.Fatalf("the first profile read %v and kept the file's parse: %t; want x/x.go A, kept", first, kept)
	}
	// The kept parse answers the next profile: a parse that names B where the file says A shows it was read from there.
	parsedFiles.Store(key, []functionSpan{{key: "x/x.go B", first: 3, last: 5}})
	if again := testcheck.Must(ExecutedFunctions(root, "m", profile))(t); !slices.Equal(again, []string{"x/x.go B"}) {
		t.Fatalf("the second profile read %v; want the kept parse's x/x.go B", again)
	}
	write("package x\n\nfunc C() {\n\t_ = 22\n}\n")
	testcheck.NoError(t, os.Chtimes(filepath.Join(root, "x", "x.go"), time.Now(), stat.ModTime().Add(time.Second)))
	if edited := testcheck.Must(ExecutedFunctions(root, "m", profile))(t); !slices.Equal(edited, []string{"x/x.go C"}) {
		t.Fatalf("after an edit the profile read %v; want the file read anew, x/x.go C", edited)
	}
}
