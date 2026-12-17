package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestExportReplayRejectsUnboundInputs checks the command before any model, store or output is opened.
func TestExportReplayRejectsUnboundInputs(t *testing.T) {
	input := filepath.Join(t.TempDir(), "request.json")
	testcheck.NoError(t, os.WriteFile(input, []byte("{}"), 0600))
	for _, check := range []struct {
		extra []string
		want  string
	}{
		{nil, "manifest digests"},
		{[]string{"-suite-out", input}, "usage: evaluate -replay-exports"},
	} {
		args := append([]string{"-replay-exports", input}, check.extra...)
		if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), check.want) {
			t.Fatalf("export replay returned %v, want %q", err, check.want)
		}
	}
	if got := testcheck.Must(os.ReadFile(input))(t); string(got) != "{}" {
		t.Fatal("replay replaced its input")
	}
}
