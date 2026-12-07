// Package testprocess measures a test's child processes and stops them; it
// lives apart from testutil so the packages that only compare numbers
// inherit no program-running reach from their test helpers.
package testprocess

import (
	"io"
	"os/exec"
)

// ChildStopper closes a child process's input, kills it and reaps it, for a test's cleanup.
func ChildStopper(input io.Closer, command *exec.Cmd) func() {
	return func() { _ = input.Close(); _ = command.Process.Kill(); _ = command.Wait() }
}
