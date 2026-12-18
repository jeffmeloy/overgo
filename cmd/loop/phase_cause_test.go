package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
)

// TestAFailedPhaseKeepsItsCause runs a failing validate through the measurement's real error channel.
// A successful prior phase and the command's ordinary output must not enter the recorded refusal.
func TestAFailedPhaseKeepsItsCause(t *testing.T) {
	const refused = "validate: validate -run -cells: model.safetensors training-proof: no route grounds it"
	const payload = `{"data":"iVBORw0KGgo=","media_type":"image/png"}`
	if os.Getenv(standInExit) != "" {
		_, _ = os.Stdout.WriteString(payload + "\n")
		if err := os.WriteFile(os.Getenv(clioptions.ErrorFileEnvironment), []byte(refused), clioptions.PrivateFileMode); err != nil {
			panic(err)
		}
		os.Exit(1)
	}
	t.Parallel()
	root := t.TempDir()
	run := &runRecorder{trunk: trunkAt(t, root)}
	run.begin("0123456789abcdef0123456789abcdef01234567")
	var stream bytes.Buffer
	err := measurePhases(filepath.Join(t.TempDir(), "cycle.json"), "key", io.Discard, func() error { return nil }, run, func(environment []string, arguments ...string) error {
		if !strings.HasPrefix(strings.Join(arguments, " "), "-run -cells") {
			return nil
		}
		env := append(os.Environ(), environment...)
		return runValidate(t.Context(), processcontrol.Command{Path: os.Args[0], Args: []string{"-test.run=^" + t.Name() + "$"}, Env: append(env, standInExit+"=1"), Stdout: &stream, Stderr: io.Discard})
	})
	if err == nil || !strings.Contains(stream.String(), payload) {
		t.Fatal("measurement did not run the failing validate", err, stream.String())
	}
	kept, read, err := plan.ReadMeasurementRun(trunkAt(t, root))
	if err != nil || !read || len(kept.Phases) < 3 || !kept.Phases[0].Passed || kept.Phases[0].Cause != "" || kept.Phases[2].Passed {
		t.Fatalf("measurement record %+v, %v", kept.Phases, err)
	}
	cause := kept.Phases[2].Cause
	if strings.Count(cause, refused) != 1 || !strings.Contains(cause, "exit status 1") || strings.ContainsAny(cause, "\r\n") || strings.Contains(cause, "image/png") {
		t.Fatalf("want a single concise cause, got %q", cause)
	}
}
