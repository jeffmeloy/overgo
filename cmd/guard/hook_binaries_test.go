package main

import (
	"errors"
	"os/exec"
	"strings"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/testcheck"
)

// TestGuardRequiresAReadableCall checks the real exit status the shell adapter receives.
func TestGuardRequiresAReadableCall(t *testing.T) {
	t.Parallel()
	var binaries gosource.Binaries
	defer func() { testcheck.NoError(t, binaries.Remove()) }()
	binary := testcheck.Must(binaries.Binary(t.Context(), testcheck.RepoRoot(t), nil, "./cmd/guard"))(t)
	check := func(input string) error {
		cmd := exec.CommandContext(t.Context(), binary)
		cmd.Stdin = strings.NewReader(input)
		return cmd.Run()
	}
	for _, input := range []string{"{", "null", "{}", `{"tool_name":"Bash","tool_input":{"command":"git commit -m raw"}}`} {
		var exit *exec.ExitError
		if err := check(input); !errors.As(err, &exit) || exit.ExitCode() != 2 {
			t.Errorf("%q: got %v, want exit 2", input, err)
		}
	}
	testcheck.NoError(t, check(`{"tool_name":"Bash","tool_input":{"command":"git status --short"}}`))
}
