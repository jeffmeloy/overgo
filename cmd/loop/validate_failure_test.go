package main

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// standInExit names, for TestARedVerdictNamesWhatValidateSaid's own binary run as a stand-in for validate, the status
// it exits with after printing what a failing validate prints.
const standInExit = "OVERGO_VALIDATE_STAND_IN_EXIT"

// TestARedVerdictNamesWhatValidateSaid holds a failed re-test's run record to what validate said as it failed (SQA-675):
// a validate that prints a go test FAIL line and its failed tests and exits 1 leaves an error that holds both, which
// the run record and status say, where the exit status alone had read "exit status 1"; and one that exits with the
// incomplete-run status still reads as a yield. The stand-in is this test binary.
func TestARedVerdictNamesWhatValidateSaid(t *testing.T) {
	standInValidate()
	err := runStandIn(t, 1, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "FAIL\tovergo/internal/foo") || !strings.Contains(err.Error(), "failed tests/packages: overgo/internal/foo: TestBar") {
		t.Fatalf("a failing validate's error reads %v; want what it said", err)
	}
	if incomplete := runStandIn(t, processcontrol.IncompleteRunExitCode, io.Discard); !errors.Is(incomplete, processcontrol.ErrIncompleteRun) {
		t.Fatalf("a validate that yielded reads %v; want an incomplete run", incomplete)
	}
}

// standInValidate is, in the test binary run as a stand-in for validate (runStandIn), what a failing validate does:
// it prints a go test FAIL line, ends on an error naming the failed test, written where clioptions.Main writes it, and
// exits with the status standInExit names. Elsewhere it does nothing.
func standInValidate() {
	code := os.Getenv(standInExit)
	if code == "" {
		return
	}
	const failure = "validate: validate -run: re-acquired 1 cell(s); 1 failed: failed tests/packages: overgo/internal/foo: TestBar"
	_, _ = os.Stdout.WriteString("FAIL\tovergo/internal/foo\t0.2s\n")
	_, _ = os.Stderr.WriteString(failure + "\n")
	if errorFile := os.Getenv(clioptions.ErrorFileEnvironment); errorFile != "" {
		_ = os.WriteFile(errorFile, []byte(failure), clioptions.PrivateFileMode)
	}
	status, _ := strconv.Atoi(code)
	os.Exit(status)
}

// runStandIn runs this test binary as a validate that fails with status (standInValidate), its streams to said, as
// the lanes runner runs validate (runValidate).
func runStandIn(t *testing.T, status int, said io.Writer) error {
	return runValidate(t.Context(), processcontrol.Command{
		Path:   os.Args[0],
		Args:   []string{"-test.run=^" + t.Name() + "$"},
		Env:    append(os.Environ(), standInExit+"="+strconv.Itoa(status)),
		Stdout: said,
		Stderr: said,
	})
}

// TestARedRetestIsSaidOnceNamingItsFailure holds a red re-test's end to naming its failed test on the line the lanes
// log and status say, and to printing nothing validate printed again (SQA-747): the runner's line had read "did not
// pass: exit status 1", then repeated the last 4,000 bytes of what validate had just printed to the same log. Its
// record keeps both the failed test and validate's go test FAIL line.
func TestARedRetestIsSaidOnceNamingItsFailure(t *testing.T) {
	standInValidate()
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "notes.md"), []byte("fixture\n"), 0o644))
	gitFixture(t, root, "add", "notes.md")
	gitFixture(t, root, "commit", "-q", "-m", "fixture")
	commit := gitFixture(t, root, "rev-parse", "HEAD")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	checkout := filepath.Join(root, processlock.StateDirectory, processlock.Lanes.Name())
	// The log is a file, as the runner's is (processlock.LanesLog), which validate's two streams write side by side.
	path := filepath.Join(t.TempDir(), "lanes.log")
	log := testcheck.Must(os.Create(path))(t)
	testcheck.NoError(t, runLanesAt(t.Context(), trunkAt(t, root), checkout, lanesDue{Commit: commit}, "a fixture build", log, func(string) error {
		return runStandIn(t, 1, log)
	}))
	testcheck.NoError(t, log.Close())
	said := string(testcheck.Must(os.ReadFile(path))(t))
	if count := strings.Count(said, "FAIL\tovergo/internal/foo"); count != 1 {
		t.Fatalf("the lanes log holds validate's FAIL line %d times; want once, as validate printed it:\n%s", count, said)
	}
	if !strings.Contains(said, "did not pass: exit status 1: validate: validate -run: re-acquired 1 cell(s); 1 failed: failed tests/packages: overgo/internal/foo: TestBar after ") {
		t.Fatalf("the runner's line does not name the failed test:\n%s", said)
	}
	run, found, err := lastLanesRun(trunkAt(t, root))
	testcheck.NoError(t, err)
	if first, _, _ := strings.Cut(run.How, "\n"); !found || !strings.HasSuffix(first, "overgo/internal/foo: TestBar") || !strings.Contains(run.How, "FAIL\tovergo/internal/foo") {
		t.Fatalf("the run's record keeps %q; want its first line naming TestBar and validate's FAIL line after", run.How)
	}
}
