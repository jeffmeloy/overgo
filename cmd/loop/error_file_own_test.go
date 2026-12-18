package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestEachMeasurementWritesItsOwnErrorFile checks that two validate invocations never share a parent's error channel.
func TestEachMeasurementWritesItsOwnErrorFile(t *testing.T) {
	if os.Getenv(standInExit) != "" {
		_, _ = os.Stdout.WriteString(os.Getenv(clioptions.ErrorFileEnvironment))
		os.Exit(0)
	}
	t.Parallel()
	var previous string
	for range 2 {
		var stdout bytes.Buffer
		env := append(os.Environ(), standInExit+"=0", clioptions.ErrorFileEnvironment+"=parent")
		testcheck.NoError(t, runValidate(t.Context(), processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^" + t.Name() + "$"}, Env: env, Stdout: &stdout, Stderr: io.Discard,
		}))
		name := stdout.String()
		if _, err := os.Stat(name); name == "" || name == "parent" || name == previous || !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("validate wrote to %q after %q, stat %v", name, previous, err)
		}
		previous = name
	}
}
