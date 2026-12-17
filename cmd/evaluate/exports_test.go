package main

import (
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestExportReplayRejectsUnboundInputs checks the command before any model, store or output is opened.
func TestExportReplayRejectsUnboundInputs(t *testing.T) {
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	input := filepath.Join(t.TempDir(), "request.json")
	testcheck.NoError(t, os.WriteFile(input, []byte("{}"), 0600))
	for _, check := range []struct {
		extra []string
		want  string
	}{
		{nil, "manifest digests"},
		{[]string{"-suite-out", input}, "usage: evaluate -replay-exports"},
	} {
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = append([]string{"evaluate", "-replay-exports", input}, check.extra...)
		if err := run(); err == nil || !strings.Contains(err.Error(), check.want) {
			t.Fatalf("export replay returned %v, want %q", err, check.want)
		}
	}
	if got := testcheck.Must(os.ReadFile(input))(t); string(got) != "{}" {
		t.Fatal("replay replaced its input")
	}
}
