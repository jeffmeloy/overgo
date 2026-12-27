package landing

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
	"overgo/internal/testcheck"
)

const preflightHolderHelperEnv = "OVERGO_PREFLIGHT_HOLDER_HELPER"

// TestPreflightHolderHelper is invoked as a child process by
// TestPreflightNamesTheHoldersOfTheCardAndTheQuietMachine so that
// processcontrol.TurnsHeld (which excludes the caller's own PID) observes a
// real cross-process holder deterministically.
func TestPreflightHolderHelper(t *testing.T) {
	// Serial: the holder process uses its standard streams to coordinate with its parent.
	purpose := os.Getenv(preflightHolderHelperEnv)
	if purpose == "" {
		return
	}
	releaseCard := testcheck.Must(processcontrol.TakeTurn(processcontrol.CardTurnPrefix+testcheck.MachineName("preflight-holders"), purpose, io.Discard))(t)
	defer func() { _ = releaseCard() }()
	releaseQuiet := testcheck.Must(processcontrol.ShareResource(testcheck.MachineName("preflight-quiet")))(t)
	defer func() { _ = releaseQuiet() }()
	fmt.Fprintln(os.Stdout, "READY")
	_, _ = io.ReadAll(os.Stdin)
}

func startPreflightHolderHelper(t *testing.T, purpose string) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestPreflightHolderHelper$")
	cmd.Env = append(os.Environ(), preflightHolderHelperEnv+"="+purpose)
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
	t.Fatalf("preflight holder helper exited before READY: %v", scanner.Err())
}

// TestPreflightNamesTheHoldersOfTheCardAndTheQuietMachine verifies that
// preflight prints any active measurement run, live card turn and quiet-machine
// holders, and what lanes and resources a full landing will wait on. The
// preflight runs from a linked worktree and names the run the trunk's checkout
// keeps (SQA-795: it read the worktree's own, which kept none).
func TestPreflightNamesTheHoldersOfTheCardAndTheQuietMachine(t *testing.T) {
	t.Parallel()
	machine := testcheck.MachineName("preflight-quiet")
	fixture := newRowFixture(t, map[string]string{
		"a.txt":  "base\n",
		"p/p.go": "// Package p is a fixture.\npackage p\n",
	})
	linked := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "linked")}
	fixture.git("worktree", "add", "-q", "--detach", linked.repo, fixture.git("rev-parse", "HEAD"))
	linked.write("a.txt", "changed\n")

	runRecord := plan.MeasurementRun{
		Commit:  "abc123456789",
		Process: os.Getpid(),
		Started: time.Now(),
		Phases:  []plan.MeasurementPhase{{Name: "validate", Started: time.Now()}},
	}
	runPath := filepath.Join(fixture.repo, processlock.StateDirectory, processlock.MeasurementRun.Name())
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(runPath), 0o755))
	testcheck.NoError(t, jsonfile.Write(runPath, runRecord, 0o600))

	cardPurpose := "preflight-test card holder"
	startPreflightHolderHelper(t, cardPurpose)

	var log strings.Builder
	_ = testcheck.Must(Run(t.Context(), Options{
		Repo:      linked.repo,
		Ref:       "row/do",
		Preflight: true,
		Quiet:     machine,
		Log:       &log,
		Message:   []byte("row/do: preflight holder check\n"),
	}))(t)
	output := log.String()
	for _, want := range []string{
		"OVERGO MEASUREMENT RUN:",
		"card held by:",
		cardPurpose,
		"quiet machine:",
		"landing lanes:",
	} {
		if !strings.Contains(output, want) {
			t.Errorf("preflight log missing %q:\n%s", want, output)
		}
	}
}
