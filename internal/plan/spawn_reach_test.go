package plan

import (
	"os"
	"path/filepath"
	"strconv"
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

// TestANameLikeASpawningMethodDoesNotSpawn holds the reading of what a test spawns to the calls it makes (SQA-746): a
// variable, a parameter, a closure, a struct field or a struct literal's key named as a method that starts the module's
// code is none of the method, and only a call through a selector reaches it; a function reaches the test that calls it
// or takes it as a value. A body's every identifier had been read as a call, and an audio fixture's profile method marked
// 13 tests of internal/audioparity that start no process, each discarding what it executed and read.
func TestANameLikeASpawningMethodDoesNotSpawn(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "p/p_test.go", `package p

type fixture struct{ directory string }

type settings struct{ profile string }

func (f *fixture) profile(t *testing.T) { _ = exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestChild$") }

func start(t *testing.T) { _ = exec.Command(os.Args[0], "-test.run=^TestChild$") }

func each(t *testing.T, run func(*testing.T)) { run(t) }

func TestVariable(t *testing.T)  { profile := "cpu"; _ = profile }
func TestParameter(t *testing.T) { measure(t, "cpu") }
func measure(t *testing.T, profile string) { _ = profile }
func TestClosure(t *testing.T)   { profile := func(role string) string { return role }; _ = profile("loss") }
func TestField(t *testing.T)     { chosen := settings{profile: "cpu"}; _ = chosen.profile }
func TestRanged(t *testing.T)    { for _, profile := range []string{"cpu"} { _ = profile } }
func TestMethod(t *testing.T)    { var f fixture; f.profile(t) }
func TestValue(t *testing.T)     { each(t, start) }
func TestCalled(t *testing.T)    { start(t) }
`)
	for test, spawns := range map[string]bool{
		"TestVariable": false, "TestParameter": false, "TestClosure": false, "TestField": false, "TestRanged": false,
		"TestMethod": true, "TestValue": true, "TestCalled": true,
	} {
		if got := TestSpawns(root, "./p", test); got != spawns {
			t.Errorf("%s spawns: %t; want %t", test, got, spawns)
		}
	}
}

// TestASpawningReadUnderTheOldRuleIsNotKnown holds the records of the rules before spawnsUncovered: a reach kept as
// spawning when any process a test started counted (SQA-691), or any process of the module's code, its own binary's
// children among them, which a covered run reads since 33483b0e8, is read as none, so the test runs again and its
// coverage is read; one kept under the rule that counts only a child whose coverage the run could not read stands, and
// a reach that executed functions stands as kept.
func TestASpawningReadUnderTheOldRuleIsNotKnown(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	path := testcheck.Must(processlock.TestReach.Place(trunk))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, []byte(`{"functions": ["internal/x/x.go F"], "tests": {
		"old-spawning": {"commit": "a", "machine": "m", "spawns": true},
		"old-executing": {"commit": "a", "machine": "m", "executed": [0]},
		"module-code-spawning": {"commit": "a", "machine": "m", "spawns": true, "spawns_read": 1},
		"new-spawning": {"commit": "a", "machine": "m", "spawns": true, "spawns_read": `+strconv.Itoa(spawnsUncovered)+`}}}`), 0o600))
	kept := testcheck.Must(ReadTestReach(trunk))(t)
	for _, old := range []string{"old-spawning", "module-code-spawning"} {
		if _, known := kept[old]; known {
			t.Errorf("%s, a spawning read under an earlier rule, is still known", old)
		}
	}
	if reach, known := kept["old-executing"]; !known || len(reach.Executed) != 1 {
		t.Errorf("a reach that executed functions reads %+v (%t); want it as kept", reach, known)
	}
	if reach, known := kept["new-spawning"]; !known || !reach.Spawns {
		t.Errorf("a spawning read under the rule now reads %+v (%t); want it as kept", reach, known)
	}
}
