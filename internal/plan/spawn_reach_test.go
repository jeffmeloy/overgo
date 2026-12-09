package plan

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestOnlyATestRunningTheModulesCodeInAChildSpawns holds SQA-691's static half: a test file's own exec of go run, go
// test, the test binary again or a program it does not name starts the module's code, and an exec of git or ffmpeg, of
// go list, or a process started through processcontrol (read from the run's coverage) does not.
func TestOnlyATestRunningTheModulesCodeInAChildSpawns(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "p/p_test.go", `package p

func TestGoRun(t *testing.T)    { _ = exec.Command("go", "run", "./cmd/x") }
func TestSelf(t *testing.T)     { _ = exec.Command(os.Args[0], "-test.run=^TestChild$") }
func TestBuilt(t *testing.T)    { _ = exec.Command(binary) }
func TestGit(t *testing.T)      { _ = exec.CommandContext(t.Context(), "git", "rev-parse", "HEAD") }
func TestFFmpeg(t *testing.T)   { _ = exec.Command("ffmpeg", "-i", "in.mp4") }
func TestGoList(t *testing.T)   { _ = exec.Command("go", "list", "-m") }
func TestSupervised(t *testing.T) { _, _ = processcontrol.Run(t.Context(), processcontrol.Command{Path: "git"}) }
func TestLookup(t *testing.T)   { _ = exec.Command(arguments[0], arguments[1:]...) }
func TestBins(t *testing.T)     { _ = exec.Command(cfg.Bins[0]) }
func TestSpread(t *testing.T)   { _ = exec.Command("go", args...) }
func TestDirRun(t *testing.T)   { _ = exec.Command("go", "-C", "dir", "run", ".") }
func TestDirList(t *testing.T)  { _ = exec.Command("go", "-C", "dir", "list") }
func TestReaches(t *testing.T)  { helper() }
func helper()                   { _ = exec.Command("go", "test", "./q") }
`)
	for test, spawns := range map[string]bool{
		"TestGoRun": true, "TestSelf": true, "TestBuilt": true, "TestReaches": true,
		"TestLookup": true, "TestBins": true, "TestSpread": true, "TestDirRun": true, "TestDirList": false,
		"TestGit": false, "TestFFmpeg": false, "TestGoList": false, "TestSupervised": false,
	} {
		if got := TestSpawns(root, "./p", test); got != spawns {
			t.Errorf("%s spawns: %t; want %t", test, got, spawns)
		}
	}
}

// TestASpawningReadUnderTheOldRuleIsNotKnown holds SQA-691's records: a reach kept as spawning when any process a test
// started counted is read as none, so the test runs again and its coverage is read, while one kept under the rule that
// counts only a child running the module's code stands, and a reach that executed functions stands as kept.
func TestASpawningReadUnderTheOldRuleIsNotKnown(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	path := testcheck.Must(processlock.TestReach.Place(root))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, []byte(`{"functions": ["internal/x/x.go F"], "tests": {
		"old-spawning": {"commit": "a", "machine": "m", "spawns": true},
		"old-executing": {"commit": "a", "machine": "m", "executed": [0]},
		"new-spawning": {"commit": "a", "machine": "m", "spawns": true, "spawns_read": 1}}}`), 0o600))
	kept := testcheck.Must(ReadTestReach(root))(t)
	if _, known := kept["old-spawning"]; known {
		t.Error("a spawning read under the old rule is still known")
	}
	if reach, known := kept["old-executing"]; !known || len(reach.Functions) != 1 {
		t.Errorf("a reach that executed functions reads %+v (%t); want it as kept", reach, known)
	}
	if reach, known := kept["new-spawning"]; !known || !reach.Spawns {
		t.Errorf("a spawning read under the module-code rule reads %+v (%t); want it as kept", reach, known)
	}
}

// TestEveryPackagesTestsAreReadForSpawnsWhole holds SQA-691's sweep: TestSpawns reads every test file of every package
// of the tree, each call to start a process among them, without failing on any shape a call takes (an index of a
// variable had panicked it on cmd/loop's tests).
func TestEveryPackagesTestsAreReadForSpawnsWhole(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	for _, top := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(path string, entry os.DirEntry, err error) error {
			if err != nil || !entry.IsDir() || entry.Name() == "testdata" {
				return err
			}
			if tests, _ := filepath.Glob(filepath.Join(path, "*_test.go")); len(tests) > 0 {
				relative := testcheck.Must(filepath.Rel(root, path))(t)
				TestSpawns(root, "./"+filepath.ToSlash(relative), "TestNoSuchTestReachesAnything")
			}
			return nil
		}))
	}
}
