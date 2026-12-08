package main

import (
	"errors"
	"io"
	"os"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/processcontrol"
)

// standInExit names, for TestARedVerdictNamesWhatValidateSaid's own binary run as a stand-in for validate, the status
// it exits with after printing what a failing validate prints.
const standInExit = "OVERGO_VALIDATE_STAND_IN_EXIT"

// TestARedVerdictNamesWhatValidateSaid holds the re-test's verdict to what validate said as it failed (SQA-675): a
// validate that prints a go test FAIL line and its failed tests and exits 1 leaves an error that holds both, so the
// verdict written from it names the failing package, where the exit status alone had read "exit status 1" and named
// none; and one that exits with the incomplete-run status still reads as a yield. The stand-in is this test binary.
func TestARedVerdictNamesWhatValidateSaid(t *testing.T) {
	if code := os.Getenv(standInExit); code != "" {
		_, _ = os.Stdout.WriteString("FAIL\tovergo/internal/foo\t0.2s\n")
		_, _ = os.Stderr.WriteString("validate: validate -run: re-acquired 1 cell(s); 1 failed: failed tests/packages: overgo/internal/foo: TestBar\n")
		status, _ := strconv.Atoi(code)
		os.Exit(status)
	}
	run := func(status int) error {
		return runValidate(t.Context(), processcontrol.Command{
			Path:   os.Args[0],
			Args:   []string{"-test.run=^TestARedVerdictNamesWhatValidateSaid$"},
			Env:    append(os.Environ(), standInExit+"="+strconv.Itoa(status)),
			Stdout: io.Discard,
			Stderr: io.Discard,
		})
	}
	err := run(1)
	if err == nil || !strings.Contains(err.Error(), "failed tests/packages: overgo/internal/foo: TestBar") {
		t.Fatalf("a failing validate's error reads %v; want what it said", err)
	}
	verdict := landing.LanesVerdict{Commit: "c", Error: err.Error(), Failed: landing.ParseFailedTargets(err.Error())}
	if !verdict.FailedPackages()["./internal/foo"] {
		t.Fatalf("the verdict names failed %v of what validate said; want ./internal/foo", verdict.Failed)
	}
	if incomplete := run(processcontrol.IncompleteRunExitCode); !errors.Is(incomplete, processcontrol.ErrIncompleteRun) {
		t.Fatalf("a validate that yielded reads %v; want an incomplete run", incomplete)
	}
}
