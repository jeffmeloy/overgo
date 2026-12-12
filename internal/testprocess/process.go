// Package testprocess stops a test's child processes and has one its test kills leave what it executed (a measured
// child's peak is its processcontrol receipt's); it
// lives apart from testutil so the packages that only compare numbers
// inherit no program-running reach from their test helpers.
package testprocess

import (
	"errors"
	"io"
	"os/exec"
	"runtime/coverage"
	"runtime/debug"
	"slices"

	"overgo/internal/processcontrol"
)

// ChildStopper closes a child process's input, kills it and reaps it, for a test's cleanup.
func ChildStopper(input io.Closer, command *exec.Cmd) func() {
	return func() { _ = input.Close(); _ = command.Process.Kill(); _ = command.Wait() }
}

// WriteCoverage writes what this process has executed so far to the coverage folder of the covered run it is part of
// (processcontrol.CoverFolder), and does nothing outside one or in a binary built without coverage. A child its test
// ends by a kill writes no counters as it dies, and its run, a named process having written none, is read as one whose
// processes' code is not known (plan's coveredChildren): such a child writes them before it can be killed.
func WriteCoverage() error {
	folder := processcontrol.CoverFolder()
	own, known := debug.ReadBuildInfo()
	if folder == "" || !known || !slices.Contains(own.Settings, debug.BuildSetting{Key: "-cover", Value: "true"}) {
		return nil
	}
	return errors.Join(coverage.WriteMetaDir(folder), coverage.WriteCountersDir(folder))
}
