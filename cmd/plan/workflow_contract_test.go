package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
	"overgo/internal/worklease"
)

// TestScratchModuleWorkflow checks the real module's package selection with conflicting probes (SQA-886).
func TestScratchModuleWorkflow(t *testing.T) {
	t.Parallel()
	parent := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, parent, name, content) }
	const marker = "scratch-linked-internal"
	write("go.mod", string(testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "go.mod")))(t)))
	write("internal/probe/probe.go", "package probe\n\n// Marker proves the scratch file linked the parent's internal package.\nconst Marker = \""+marker+"\"\n")
	write("tmp/work/scratch.go", "package main\n\nimport (\n\t\"fmt\"\n\n\t\"overgo/internal/probe\"\n)\n\nfunc main() { fmt.Print(probe.Marker) }\n")
	write("tmp/work/other.go", "package other\n")
	write("tmp/alone/probe.go", "package alone\n")

	for _, invocation := range []struct{ dir, file string }{
		{parent, "./tmp/work/scratch.go"},
		{filepath.Join(parent, "tmp"), "./work/scratch.go"},
	} {
		out, err := commandInput(invocation.dir, nil, "go", "run", invocation.file)
		if err != nil || !strings.Contains(string(out), marker) {
			t.Fatalf("scratch run in %s: %v\n%s", invocation.dir, err, out)
		}
	}

	listed, err := commandInput(parent, nil, "go", "list", "./...")
	if err != nil {
		t.Fatalf("go list ./...: %v\n%s", err, listed)
	}
	if strings.TrimSpace(string(listed)) != "overgo/internal/probe" {
		t.Fatalf("want only the tracked package in ./..., got:\n%s", listed)
	}
}

// TestPromptContractProjection holds that the prompt renders the bounded
// actionable contract -- title, verifier, prerequisites, commit scope, the
// row's scratch folder and a usable self-describing cmd/finding invocation --
// while the rationale history and rule text stay out of the task prompt, the
// rules being skill.md's.
func TestPromptContractProjection(t *testing.T) {
	t.Parallel()
	item := plan.Item{ID: "work", Title: "Work item"}
	step := plan.Step{
		ID: "do", Title: "Bounded change", Verify: "go test ./x -run '^TestX$'",
		DependsOn: []string{"base/do"}, Rationale: strings.Repeat("buried history prose ", 20),
	}
	var out bytes.Buffer
	printPromptStep(item, step, nil, &out)
	text := out.String()
	for _, want := range []string{"TASK work/do", "VERIFY go run ./cmd/plan -verify work/do\n", "PREREQUISITES base/do", "COMMIT go run ./cmd/loop -land work/do ", "SCRATCH tmp/work/ ", "go run ./cmd/finding -h"} {
		if !strings.Contains(text, want) {
			t.Fatalf("contract prompt missing %q:\n%s", want, text)
		}
	}
	if strings.Contains(text, "buried history prose") || strings.Contains(text, "RULES ") || strings.Contains(text, "STOP ") {
		t.Fatalf("rationale history or rule text leaked into the task prompt:\n%s", text)
	}
}

// TestPromptReadsWithoutWriting drives the real prompt path: it projects the
// dispatched task, and neither the store nor the plan changes, however many
// workers ask.
func TestPromptReadsWithoutWriting(t *testing.T) {
	t.Setenv(plan.AutomationRoleEnvironment, worklease.UnassignedRole)
	t.Setenv(plan.AutomationWorkerEnvironment, "")
	root := initializePlanTestRepository(t, mutationPlan(t, "Prompt task"))
	t.Chdir(root)
	store := testcheck.Must(overgodb.Create(filepath.Join(root, "overgodb-store")))(t)
	head, sequence := store.Head()
	testcheck.NoError(t, store.Close())
	before := testcheck.Must(os.ReadFile(filepath.Join(root, plan.Path)))(t)
	for _, worker := range []string{"session-one", "session-two"} {
		out := captureStdout(t, func() {
			testcheck.NoError(t, run(cli{prompt: true, worker: worker}, nil))
		})
		if !strings.Contains(out, "TASK row/do") {
			t.Fatalf("prompt for %s did not project the task:\n%s", worker, out)
		}
	}
	store = overgodbtest.OpenReadOnly(t, filepath.Join(root, "overgodb-store"))
	if after, count := store.Head(); after != head || count != sequence {
		t.Fatal("prompt wrote to the store")
	}
	if after, err := os.ReadFile(filepath.Join(root, plan.Path)); err != nil || !bytes.Equal(before, after) {
		t.Fatalf("prompt changed the plan: %v", err)
	}
}

func TestExplicitStopAndResume(t *testing.T) {
	t.Setenv(plan.AutomationRoleEnvironment, worklease.UnassignedRole)
	t.Setenv(plan.AutomationWorkerEnvironment, "stop-command-worker")
	t.Setenv(plan.AutomationModeEnvironment, plan.ExecutionInteractive)
	root := initializePlanTestRepository(t, mutationPlan(t, "stop projection"))
	t.Chdir(root)
	if _, err := plan.ResolveDispatch(t.Context(), root, plan.DispatchRequest{}, landing.FailingTests); err != nil {
		t.Fatal(err)
	}
	stopCLI := cli{stop: true, worker: "stop-command-worker"}
	var output bytes.Buffer
	// A worker cannot declare a requested pause on its own.
	if err := recordStopControlCommand(root, stopCLI, []string{"requested: operator paused"}, &output); err == nil {
		t.Fatal("an automated worker recorded an operator pause")
	}
	t.Setenv(plan.AutomationWorkerEnvironment, "")
	testcheck.NoError(t, recordStopControlCommand(root, stopCLI, []string{"requested: operator paused"}, &output))
	if _, err := commandInput(root, nil, "git", "-c", "core.hooksPath=", "commit", "--allow-empty", "-m", "another worker committed"); err != nil {
		t.Fatal(err)
	}
	var status nextProjection
	rendered := captureStdout(t, func() {
		testcheck.NoError(t, run(cli{next: true, json: true}, nil))
	})
	testcheck.NoError(t, json.Unmarshal([]byte(rendered), &status))
	if len(status.Land)+len(status.Check) != 0 || status.Stop == nil || !status.Stop.Blocked || status.Stop.Event.CodeCommit == status.Stop.CurrentHead || status.Complete || status.Item != "" {
		t.Fatalf("stop projection=%+v", status)
	}
	prompt := captureStdout(t, func() {
		testcheck.NoError(t, run(cli{prompt: true, worker: stopCLI.worker}, nil))
	})
	if !strings.Contains(prompt, "stop=active") || strings.Contains(prompt, "TASK ") {
		t.Fatalf("stopped executable prompt: %s", prompt)
	}
	raw := testcheck.Must(os.ReadFile(plan.Path))(t)
	testcheck.NoError(t, os.WriteFile(plan.Path, []byte("{broken"), 0600))
	captureStdout(t, func() {
		if err := run(cli{next: true}, nil); err != nil {
			t.Fatalf("stop status depended on live plan: %v", err)
		}
	})
	resume := cli{resumeStop: status.Stop.ID.String(), worker: stopCLI.worker}
	testcheck.NoError(t, recordStopControlCommand(root, resume, []string{"operator explicitly continued"}, &output))
	testcheck.NoError(t, os.WriteFile(plan.Path, raw, 0600))
	resumed, err := plan.ResolveDispatch(t.Context(), root, plan.DispatchRequest{}, landing.FailingTests)
	if err != nil || resumed.Stop == nil || resumed.Stop.State != "resumed" || resumed.Waiting != "" {
		t.Fatalf("resumed dispatch=%+v %v", resumed, err)
	}
}
