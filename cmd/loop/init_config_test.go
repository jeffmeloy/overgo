package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// cloneFixture is a fresh clone as git leaves one, the process standing in it: a repository that carries the trunk's
// hook with the hook off and the folder of the store's package, for which git holds an empty name and an empty email, so no setting of the machine's stands
// in for either, and no data folder named by the session. It answers the clone's root and a reader of git's setting of
// its hooks folder, empty where none is set.
func cloneFixture(t *testing.T) (root string, hooksFolder func() string) {
	t.Helper()
	root = t.TempDir()
	t.Chdir(root)
	t.Setenv(dataroot.Env, "")
	t.Setenv(plan.AutomationWorkerEnvironment, "")
	gitFixture(t, root, "init", "-q", "-b", "master")
	gitFixture(t, root, "config", "user.name", "")
	gitFixture(t, root, "config", "user.email", "")
	// Spelled, not named, so the check reads the folder and the file the repository holds.
	hooks := filepath.Join(root, "scripts", "githooks")
	testcheck.NoError(t, os.MkdirAll(hooks, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(hooks, "reference-transaction"), []byte("#!/bin/sh\nexit 0\n"), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "overgodb"), 0o755))
	return root, func() string { return gitFixture(t, root, "config", "--default", "", "--get", "core.hooksPath") }
}

// storeUnder starts an empty store under a new data folder and answers the folder and the store's path.
func storeUnder(t *testing.T) (folder, store string) {
	t.Helper()
	folder = t.TempDir()
	store = filepath.Join(folder, "overgodb-store")
	testcheck.NoError(t, testcheck.Must(overgodb.Create(store))(t).Close())
	return folder, store
}

// TestInitSetsACloneUpWhole holds go run ./cmd/loop -init to setting a clone up whole (clone-process/setup-command).
// The clone this plan runs in was stopped three times by what a clone does not bring: the commit hook was off and
// the commit tool named a git command the guard lets no session type, no data folder was named and 33 tests failed
// twenty minutes into the first commit attempt, and git held no name and no email and the fourth attempt failed as
// its commit was written, every check passed (2026-11-25). In a clone, -init switches the hook on by the
// repository's writer; it refuses where git can author no commit or no data folder holds a store that opens, naming
// in one refusal everything to give, and writes no configuration then; given them it writes the configuration with
// the data folder in it, the session's or the checkout's own, since a commit's tools run in other folders too; and
// run again it switches a hook that went off back on and leaves the configuration as it stands. A directory that
// carries no hook is no clone and is asked for nothing (TestTheDriversDefaultWorkerIsTheLocalWorker).
func TestInitSetsACloneUpWhole(t *testing.T) {
	// Serial: it changes the process's directory and environment.
	t.Run("the session names the data folder", func(t *testing.T) {
		root, hooksFolder := cloneFixture(t)
		configuration := filepath.Join(processlock.StateDirectory, "loop.json")

		// A clone that lacks a name, an email and a store: the hook is switched on, everything to give is named at
		// once, and no configuration is written.
		err := run([]string{"-init"})
		if err == nil {
			t.Fatal("-init set up a clone git can author no commit in and that holds no store")
		}
		for _, named := range []string{"user.name", "user.email", dataroot.Env, dataroot.ConfigFile} {
			if !strings.Contains(err.Error(), named) {
				t.Errorf("the refusal does not name %s: %v", named, err)
			}
		}
		if set := hooksFolder(); set != "scripts/githooks" {
			t.Fatalf("after -init git's hooks folder is %q; want the repository's own", set)
		}
		if _, statErr := os.Stat(configuration); !os.IsNotExist(statErr) {
			t.Fatalf("-init wrote a configuration for a clone that cannot commit (%v)", statErr)
		}
		if authored := landing.Authored(context.Background(), root); authored == nil || !strings.Contains(authored.Error(), "user.name") || !strings.Contains(authored.Error(), "user.email") {
			t.Fatalf("a commit's first check of who authors it = %v; want both settings named", authored)
		}

		// Given the name and the email, the store alone is asked for.
		gitFixture(t, root, "config", "user.name", "fixture")
		gitFixture(t, root, "config", "user.email", "fixture@example.invalid")
		testcheck.NoError(t, landing.Authored(context.Background(), root))
		if err := run([]string{"-init"}); err == nil || strings.Contains(err.Error(), "user.name") || !strings.Contains(err.Error(), dataroot.Env) {
			t.Fatalf("-init with a name and an email and no store = %v; want the data folder alone asked for", err)
		}

		// Given a data folder whose store opens, the clone is set up and the configuration carries the folder.
		folder, _ := storeUnder(t)
		t.Setenv(dataroot.Env, folder)
		testcheck.NoError(t, run([]string{"-init"}))
		var written config
		testcheck.NoError(t, jsonfile.DecodeStrict(configuration, &written))
		if filepath.Clean(written.Environment[dataroot.Env]) != filepath.Clean(folder) {
			t.Fatalf("the configuration's data folder = %q; want %q", written.Environment[dataroot.Env], folder)
		}

		// Run again with the hook gone off: it is switched back on, and the configuration is left as it stands.
		before := testcheck.Must(os.ReadFile(configuration))(t)
		gitFixture(t, root, "config", "--unset", "core.hooksPath")
		t.Setenv(dataroot.Env, "")
		testcheck.NoError(t, run([]string{"-init"}))
		if set := hooksFolder(); set != "scripts/githooks" {
			t.Fatalf("a second -init left git's hooks folder at %q", set)
		}
		if after := testcheck.Must(os.ReadFile(configuration))(t); string(after) != string(before) {
			t.Fatal("a second -init wrote over the configuration")
		}

		// One of the configuration's two files without the other is refused, nothing written over.
		testcheck.NoError(t, os.Remove(filepath.Join(processlock.StateDirectory, written.Prompt)))
		if err := run([]string{"-init"}); err == nil || !strings.Contains(err.Error(), "writes over nothing") {
			t.Fatalf("-init beside a configuration without its prompt = %v; want it refused", err)
		}
	})
	t.Run("the checkout's own data file names the store", func(t *testing.T) {
		root, _ := cloneFixture(t)
		gitFixture(t, root, "config", "user.name", "fixture")
		gitFixture(t, root, "config", "user.email", "fixture@example.invalid")
		_, store := storeUnder(t)
		testcheck.NoError(t, jsonfile.Write(filepath.Join(root, dataroot.ConfigFile), map[string]string{"store": store}, 0o600))
		testcheck.NoError(t, run([]string{"-init"}))
		var written config
		testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(processlock.StateDirectory, "loop.json"), &written))
		// The checkout itself is the data folder a commit's tools are given: its data file is read from there by a tool
		// that runs in another folder.
		named, here := testcheck.Must(os.Stat(written.Environment[dataroot.Env]))(t), testcheck.Must(os.Stat(root))(t)
		if !os.SameFile(named, here) {
			t.Fatalf("the configuration's data folder = %q; want the checkout %q, whose data file names the store", written.Environment[dataroot.Env], root)
		}
	})
}
