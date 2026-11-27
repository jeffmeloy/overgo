package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestACommitRefusesAtOnceWhereTheStoreDoesNotOpen holds a commit to refusing before anything is built where its data
// is not there (clone-process/data-first). The clone's first commit attempt ran about twenty minutes, seven of them
// waiting for the machine's test turn, before its test stage said the store did not open, and everything it had
// checked was then done over (2026-11-25). In a checkout that holds the store's package and names no data folder
// whose store opens, the commit command refuses at once, naming -init, which checks it and keeps the folder; with a
// folder whose store opens named by the session, or by the configuration alone, it does not refuse; and a repository
// that holds no store package, a fixture, is not asked.
func TestACommitRefusesAtOnceWhereTheStoreDoesNotOpen(t *testing.T) {
	// Serial: it changes the process's directory and environment.
	root := t.TempDir()
	t.Chdir(root)
	t.Setenv(dataroot.Env, "")

	// A fixture repository reads no store.
	testcheck.NoError(t, commitReady(loopWorktree))

	// The repository's own checkout does, and has none: the commit refuses before the checker is built. Nothing here is
	// a git repository, so a commit that went on to build its checker would fail on that instead.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "overgodb"), 0o755))
	var outcome bytes.Buffer
	err := landCommand("row/step", "", strings.NewReader(""), &outcome)
	if err == nil || !strings.Contains(err.Error(), "store") || !strings.Contains(err.Error(), "go run ./cmd/loop -init") || strings.Contains(err.Error(), "git") {
		t.Fatalf("a commit with no store = %v; want it refused at once, naming the store and -init", err)
	}
	if outcome.Len() != 0 {
		t.Fatalf("a commit refused for want of its data went on to print an outcome: %s", outcome.String())
	}
	if err := preflightCommand("row/step"); err == nil || !strings.Contains(err.Error(), "go run ./cmd/loop -init") {
		t.Fatalf("a preflight with no store = %v; want it refused as the commit is", err)
	}

	// The session names a folder whose store opens.
	folder, _ := storeUnder(t)
	t.Setenv(dataroot.Env, folder)
	testcheck.NoError(t, commitReady(loopWorktree))

	// The configuration names it and the session does not: a commit's tools run with the configuration's.
	t.Setenv(dataroot.Env, "")
	configuration := testcheck.Must(json.Marshal(map[string]any{"name": "fixture", "environment": map[string]string{dataroot.Env: folder}}))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, processlock.StateDirectory, processcontrol.LoopConfigFile), configuration, 0o600))
	testcheck.NoError(t, commitReady(loopWorktree))

	// A configured folder that holds no store is refused, the folder named.
	empty := t.TempDir()
	configuration = testcheck.Must(json.Marshal(map[string]any{"name": "fixture", "environment": map[string]string{dataroot.Env: empty}}))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, processlock.StateDirectory, processcontrol.LoopConfigFile), configuration, 0o600))
	if err := commitReady(loopWorktree); err == nil || !strings.Contains(err.Error(), filepath.Base(empty)) {
		t.Fatalf("a commit whose configured data folder holds no store = %v; want it refused, the folder named", err)
	}
}
