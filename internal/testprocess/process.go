// Package testprocess stops a test's child processes (a measured child's peak is its processcontrol receipt's); it
// lives apart from testutil so the packages that only compare numbers inherit no program-running reach from their test
// helpers. A child whose executed code its test is to be judged by ends by its own hand: a covered test binary writes
// its counters only as it exits, and one that is killed leaves none (plan's coveredChildren).
package testprocess

import (
	"io"
	"os/exec"
)

// ChildStopper closes a child process's input, kills it and reaps it, for a test's cleanup.
func ChildStopper(input io.Closer, command *exec.Cmd) func() {
	return func() { _ = input.Close(); _ = command.Process.Kill(); _ = command.Wait() }
}
