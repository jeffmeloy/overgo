package main

import (
	"io"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestASpawnMarkReadUnderAnEarlierRuleIsReadAgain holds the re-test to reading what each lane test executes wherever its
// run can: a test whose kept reach says it spawns, read under the rule before a covered run read its own binary's
// children (33483b0e8), runs with coverage at its next run though its package is unchanged, so what it executes is read
// and its pass is judged by it, while a mark read under the rule now, a child whose coverage the run could not read,
// stands until its package changes (plan.StillSpawns). Read so, the mark had kept eight tests of internal/audioparity
// and cmd/longform running without coverage and judged by their lanes' package reach at every rerun since d3ec7846e.
func TestASpawnMarkReadUnderAnEarlierRuleIsReadAgain(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	git := func(args ...string) string {
		return runTestGit(t, root, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, ".gitignore", processlock.StateDirectory+"/\n")
	testcheck.WriteTextFile(t, root, "internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestMarkedBefore(t *testing.T) {}\n\nfunc TestMarkedNow(t *testing.T) {}\n")
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	head := git("rev-parse", "HEAD")
	const pkg = "./internal/p"
	before, now := testKey(pkg, "TestMarkedBefore"), testKey(pkg, "TestMarkedNow")
	// The record as the rule before 33483b0e8 wrote it: a child of the module's code, its binary's own among them, spawned.
	path := testcheck.Must(processlock.TestReach.Place(trunk))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, []byte(`{"functions": [], "tests": {"`+before+`": {"commit": "`+head+`", "machine": "m", "spawns": true, "spawns_read": 1}}}`), 0o600))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{now: {Commit: head, Machine: "m", Spawns: true}}))
	reaches := testcheck.Must(reachKeeper(t.Context(), io.Discard, root, trunk, true))(t)
	if plan.StillSpawns(root, pkg, reaches.known[before]) {
		t.Errorf("%s, marked spawning by the rule before its binary's children were covered, runs again without coverage, so what it executes is never read", before)
	}
	if !plan.StillSpawns(root, pkg, reaches.known[now]) {
		t.Errorf("%s, marked spawning by the rule now in a package unchanged since, runs with coverage again", now)
	}
}
