package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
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

// sessionEnvironment names the settings a calling session is known by: its lane role, its worker and its execution mode.
var sessionEnvironment = []string{plan.AutomationRoleEnvironment, plan.AutomationWorkerEnvironment, plan.AutomationModeEnvironment}

const nextHolderHelperEnv = "OVERGO_NEXT_HOLDER_HELPER"

// TestNextSaysWhatTheHooksSayHelper is the subprocess side of
// TestNextSaysWhatTheHooksSay: it holds a synthetic card turn and a shared
// quiet-machine hold until stdin closes, and is a no-op in any other test run.
func TestNextSaysWhatTheHooksSayHelper(t *testing.T) {
	t.Parallel()
	turnName := os.Getenv(nextHolderHelperEnv)
	if turnName == "" {
		return
	}
	releaseTurn := testcheck.Must(processcontrol.TakeTurn(turnName, "next-notice synthetic card hold", io.Discard))(t)
	defer func() { _ = releaseTurn() }()
	releaseQuiet := testcheck.Must(processcontrol.ShareResource(quietmachine.Current()))(t)
	defer func() { _ = releaseQuiet() }()
	fmt.Println("READY")
	_, _ = io.ReadAll(os.Stdin)
}

// TestNextSaysWhatTheHooksSay verifies that `plan -next` prints everything the
// session hooks report: the dispatched step with its land command, an active measurement run, live card and quiet-machine holders, and
// open decisions.
func TestNextSaysWhatTheHooksSay(t *testing.T) {
	// The fixture's dispatch is no session's: the calling session's lane role, worker and mode are not its own (SQA-923).
	for _, name := range sessionEnvironment {
		t.Setenv(name, "")
	}
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("next-notice"))
	document := plan.Plan{
		Campaign: "harness neutral notice test",
		Lane:     "master-lead",
		Items: []plan.Item{{
			ID:    "sample-row",
			Title: "Sample work item",
			Steps: []plan.Step{{
				ID:     "do",
				Title:  "Implement sample step",
				Verify: "go test ./cmd/plan -count=1 -run '^TestNextSaysWhatTheHooksSay$'",
			}},
		}},
		Decisions: []plan.Decision{{
			ID:             "open-policy",
			Question:       "Keep policy A or B?",
			Options:        []string{"A", "B"},
			Recommendation: "A",
			Asked:          "2026-11-29",
			Doctrine:       true,
		}},
	}
	root := initializePlanTestRepository(t, document)
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	began := time.Now().Add(-15 * time.Minute).UTC()
	testcheck.NoError(t, jsonfile.Write(processlock.MeasurementRun.Path(testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)), plan.MeasurementRun{
		Commit:  "abcdef0123456789",
		Process: os.Getpid(),
		Started: began,
		Phases:  []plan.MeasurementPhase{{Name: "lanes", Started: began}},
	}, 0o600))

	// Hold a synthetic card turn and shared quiet-machine side in a child process
	// so TurnsHeld and quiet-machine probing see real cross-process holders.
	turnName := processcontrol.CardTurnPrefix + testcheck.MachineName("next")
	child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestNextSaysWhatTheHooksSayHelper$")
	child.Env = append(os.Environ(), nextHolderHelperEnv+"="+turnName)
	stdin := testcheck.Must(child.StdinPipe())(t)
	stdout := testcheck.Must(child.StdoutPipe())(t)
	testcheck.NoError(t, child.Start())
	defer func() {
		_ = stdin.Close()
		_ = child.Wait()
	}()
	ready := testcheck.Must(bufio.NewReader(stdout).ReadString('\n'))(t)
	if strings.TrimSpace(ready) != "READY" {
		t.Fatalf("holder helper printed %q, want READY", ready)
	}

	t.Chdir(root)
	rendered := captureStdout(t, func() {
		testcheck.NoError(t, run(cli{next: true}, nil))
	})

	text := captureStdout(t, func() {
		testcheck.NoError(t, run(cli{next: true, json: true}, nil))
	})
	var next nextProjection
	testcheck.NoError(t, json.Unmarshal([]byte(text), &next))
	if !strings.Contains(next.MeasurementRun, "lanes running since") || !strings.Contains(strings.Join(next.Holders.CardHolders, " "), "next-notice synthetic card hold") ||
		next.Holders.QuietMachine == "" || len(next.Decisions) != 1 || !strings.Contains(rendered, strings.Join(next.Land, " ")) {
		t.Fatalf("notice and next -json disagree: %s vs %s", rendered, text)
	}
	for _, want := range []string{
		"sample-row / do:",
		"land: go run ./cmd/loop -land sample-row/do -message-file -",
		"OVERGO MEASUREMENT RUN:",
		"lanes running since",
		"card held by:",
		"next-notice synthetic card hold",
		"quiet machine:",
		"open decisions (1): open-policy (doctrine)",
	} {
		if !strings.Contains(rendered, want) {
			t.Errorf("plan -next output lacks %q:\n%s", want, rendered)
		}
	}
}
