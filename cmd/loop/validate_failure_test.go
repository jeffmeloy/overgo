package main

import (
	"errors"
	"io"
	"os"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
)

// standInExit names, for TestARedVerdictNamesWhatValidateSaid's own binary run as a stand-in for validate, the status
// it exits with after printing what a failing validate prints.
const standInExit = "OVERGO_VALIDATE_STAND_IN_EXIT"

// TestARedVerdictNamesWhatValidateSaid holds a failed re-test's run record to what validate said as it failed (SQA-675):
// a validate that prints a go test FAIL line and its failed tests and exits 1 leaves an error that holds both, which
// the run record and status say, where the exit status alone had read "exit status 1"; and one that exits with the
// incomplete-run status still reads as a yield. The stand-in is this test binary.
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
	if err == nil || !strings.Contains(err.Error(), "FAIL\tovergo/internal/foo") || !strings.Contains(err.Error(), "failed tests/packages: overgo/internal/foo: TestBar") {
		t.Fatalf("a failing validate's error reads %v; want what it said", err)
	}
	if incomplete := run(processcontrol.IncompleteRunExitCode); !errors.Is(incomplete, processcontrol.ErrIncompleteRun) {
		t.Fatalf("a validate that yielded reads %v; want an incomplete run", incomplete)
	}
}
