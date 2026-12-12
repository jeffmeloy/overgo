package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

const gatePreflightHolderHelperEnv = "OVERGO_GATE_PREFLIGHT_HOLDER_HELPER"

// TestGatePreflightHolderHelper runs as a child process holding a synthetic
// card turn and shared quiet-machine side so cmd/gate -preflight observes a
// cross-process holder deterministically.
func TestGatePreflightHolderHelper(t *testing.T) {
	purpose := os.Getenv(gatePreflightHolderHelperEnv)
	if purpose == "" {
		return
	}
	releaseCard := testcheck.Must(processcontrol.TakeTurn(processcontrol.CardTurnPrefix+testcheck.MachineName("gate-preflight"), purpose, io.Discard))(t)
	defer func() { _ = releaseCard() }()
	if quietmachine.Status(quietmachine.Name) == "" {
		releaseQuiet, _, qErr := quietmachine.Await(t.Context(), quietmachine.Name, false, func() {})
		if qErr == nil {
			defer func() { _ = releaseQuiet() }()
		}
	}
	fmt.Fprintln(os.Stdout, "READY")
	_, _ = io.ReadAll(os.Stdin)
}

func startGatePreflightHolderHelper(t *testing.T, purpose string) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestGatePreflightHolderHelper$")
	cmd.Env = append(os.Environ(), gatePreflightHolderHelperEnv+"="+purpose)
	stdin := testcheck.Must(cmd.StdinPipe())(t)
	stdout := testcheck.Must(cmd.StdoutPipe())(t)
	testcheck.NoError(t, cmd.Start())
	t.Cleanup(func() {
		_ = stdin.Close()
		_ = cmd.Wait()
	})
	scanner := bufio.NewScanner(stdout)
	for scanner.Scan() {
		if strings.TrimSpace(scanner.Text()) == "READY" {
			return
		}
	}
	t.Fatalf("gate preflight holder helper exited before READY: %v", scanner.Err())
}

// TestPreflightNamesTheHoldersOfTheCardAndTheQuietMachine verifies that
// `cmd/gate -plan <item>/<step> -preflight` reports any active measurement run,
// card turn, quiet-machine hold, and what lanes the full landing will wait on.
func TestPreflightNamesTheHoldersOfTheCardAndTheQuietMachine(t *testing.T) {
	// Serial: t.Chdir and os.Stderr capture are process-wide.
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, "a.txt", "base\n")
	testcheck.WriteTextFile(t, repo, "p/p.go", "// Package p is a fixture.\npackage p\n")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "docs"), 0o755))
	testcheck.NoError(t, plan.Save(filepath.Join(repo, filepath.FromSlash(plan.Path)), plan.Plan{
		Campaign: "fixture",
		Items: []plan.Item{{
			ID: "row", Title: "row",
			Steps: []plan.Step{{ID: "do", Title: "row", Verify: "true", Files: []string{"a.txt", "p"}}},
		}},
	}))
	git := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git("init", "-q")
	git("config", "user.name", "Fixture")
	git("config", "user.email", "fixture@example.invalid")
	git("add", "-A")
	git("commit", "-q", "-m", "base")

	testcheck.WriteTextFile(t, repo, "a.txt", "changed\n")
	runPath := processlock.MeasurementRun.Path(testcheck.Must(processlock.TrunkOf(t.Context(), repo))(t))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(runPath), 0o755))
	testcheck.NoError(t, jsonfile.Write(runPath, plan.MeasurementRun{
		Commit:  "def456789012",
		Process: os.Getpid(),
		Started: time.Now(),
		Phases:  []plan.MeasurementPhase{{Name: "validate", Started: time.Now()}},
	}, 0o600))

	cardPurpose := "gate-preflight-test card holder"
	startGatePreflightHolderHelper(t, cardPurpose)

	stderrFile := testcheck.Must(os.CreateTemp(t.TempDir(), "stderr-*"))(t)
	savedStderr := os.Stderr
	os.Stderr = stderrFile
	t.Cleanup(func() {
		os.Stderr = savedStderr
		_ = stderrFile.Close()
	})

	t.Chdir(repo)
	err := land("row/do", "", "", true)
	os.Stderr = savedStderr
	testcheck.NoError(t, err)

	_ = testcheck.Must(stderrFile.Seek(0, io.SeekStart))(t)
	raw := testcheck.Must(io.ReadAll(stderrFile))(t)
	output := string(raw)
	for _, want := range []string{
		"OVERGO MEASUREMENT RUN:",
		"card held by:",
		cardPurpose,
		"quiet machine:",
		"landing lanes:",
	} {
		if !strings.Contains(output, want) {
			t.Errorf("gate preflight stderr missing %q:\n%s", want, output)
		}
	}
}
