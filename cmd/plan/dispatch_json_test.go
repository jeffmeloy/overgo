package main

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
	"overgo/internal/worklease"
)

// TestDispatchJSONMatchesProse pins the dispatch as data: the JSON the plan
// tool prints for -next -json names the row the prose line names, carries
// the step's verify, and a complete plan is one field, not a sentence to
// parse.
func TestDispatchJSONMatchesProse(t *testing.T) {
	t.Parallel()
	document := plan.Plan{Items: []plan.Item{{
		ID: "item", Title: "item title", Steps: []plan.Step{{
			ID: "do", Title: "make the bounded change", Verify: "go test ./x -run '^TestX$'",
		}},
	}}}
	dispatch := plan.DispatchOf(document)
	encoded := testcheck.Must(json.Marshal(dispatch))(t)
	var decoded plan.Dispatch
	testcheck.NoError(t, json.Unmarshal(encoded, &decoded))
	prose, open := nextAction(document, worklease.UnassignedRole)
	if !open || decoded.Complete || decoded.Line != prose || decoded.Item != "item" || decoded.Step != "do" || decoded.Verify != "go test ./x -run '^TestX$'" {
		t.Fatalf("dispatch %s does not match the prose %q", encoded, prose)
	}
	done := plan.DispatchOf(plan.Plan{})
	if !done.Complete || done.Item != "" || done.Line != "live queue empty" {
		t.Fatalf("complete dispatch = %+v", done)
	}
}

// nextProjection decodes the public response independently of its producer.
type nextProjection struct {
	plan.Dispatch
	Holders                               plan.ResourceHolders
	MeasurementRun                        string   `json:"measurement_run"`
	Decisions                             []string `json:"open_decisions"`
	Files, Status, Leftovers, Check, Land []string
	CardWork                              bool   `json:"card_work"`
	RequiresWin                           bool   `json:"requires_win"`
	TrialResult                           string `json:"trial_result"`
	FileGuidance                          string `json:"file_guidance"`
	Rationale                             string
	Run, Record                           string
}

// TestTheNextResponseNamesEverythingAnAgentActsOn checks that the
// worktree and the clean candidate each get their own executable commands.
// A stopped or complete dispatch must offer no way to advance a row.
func TestTheNextResponseNamesEverythingAnAgentActsOn(t *testing.T) {
	step := plan.Step{
		ID: "do", Title: "Compare one replay", Files: []string{"internal/inference"},
		Verify: "go test ./internal/inference -run '^TestReplay$'", CardWork: true,
		Rationale: "The host checks a recording made on the device.",
	}
	document := plan.Plan{Campaign: "Dispatch test", Items: []plan.Item{{ID: "replay", Title: "Replay", Steps: []plan.Step{step}}}}
	root := initializePlanTestRepository(t, document)
	t.Chdir(root)
	var out bytes.Buffer
	project := func(from string) nextProjection {
		t.Helper()
		out.Reset()
		testcheck.NoError(t, printDispatch(cli{next: true, json: true, from: from}, nil, &out))
		var response nextProjection
		testcheck.NoError(t, json.Unmarshal(out.Bytes(), &response))
		return response
	}
	here := project("")
	const result = "Trial-Result: replay/do positive|negative|stop"
	if here.RequiresWin || !strings.Contains(here.TrialResult, result) || !strings.Contains(here.FileGuidance, step.Files[0]) {
		t.Fatalf("ordinary experiment guidance = %+v", here)
	}
	if here.Verify != step.Verify || here.Rationale != step.Rationale || !here.CardWork || !slices.Equal(here.Files, step.Files) ||
		!slices.Equal(here.Check, []string{"go", "run", "./cmd/plan", "-verify", "replay/do"}) ||
		!slices.Equal(here.Land, []string{"go", "run", "./cmd/loop", "-land", "replay/do", "-message-file", "-"}) {
		t.Fatalf("local dispatch = %+v", here)
	}
	// The prompt names the rules that refuse now with the edit each asks for, and one that refused once is not one.
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	for _, refused := range []string{
		"gate: land: rules: internal/inference/a.go:3: unanswered error branch, edit: return, wrap, test or report each error",
		"gate: land: rules: internal/inference/b.go:9: unanswered error branch, edit: return, wrap, test or report each error",
		"gate: land: rules: internal/inference/a.go:5: new sort.Slice",
	} {
		testcheck.Must(landing.RecordRefusal(t.Context(), trunk, landing.Classify("replay/do", refused)))(t)
	}
	out.Reset()
	testcheck.NoError(t, printDispatch(cli{prompt: true}, nil, &out))
	if said := out.String(); !strings.Contains(said, "\nREFUSED 2 since the first record BY error-branch: return, wrap, test or report each error\n") || strings.Contains(said, "legacy-forms") {
		t.Fatalf("the prompt does not forewarn of the rule that refused twice, and of it alone:\n%s", said)
	}
	const from = "/tmp/a clone:feature"
	candidate := project(from)
	if !slices.Equal(candidate.Check, []string{"go", "run", "./cmd/gate", "-plan", "replay/do", "-from", from, "-preflight"}) ||
		!slices.Equal(candidate.Land, []string{"go", "run", "./cmd/loop", "-land", "replay/do", "-from", from, "-message-file", "-"}) {
		t.Fatalf("candidate dispatch = %+v", candidate)
	}
	if err := printDispatch(cli{verify: true, from: from}, nil, &out); err == nil {
		t.Fatal("verification ignored its candidate and checked the wrong checkout")
	}
	document.Items[0].Steps[0].RequiresWin = true
	document.Items[0].Steps[0].Files = nil
	testcheck.NoError(t, plan.Save(plan.Path, document))
	required := project(from)
	if !required.RequiresWin || !strings.Contains(required.TrialResult, result) || !strings.Contains(required.FileGuidance, "-setfiles") ||
		!slices.Equal(required.Check, append(candidate.Check, "-message-file", "-")) {
		t.Fatalf("qualification guidance = %+v", required)
	}
	for _, projection := range []cli{{next: true}, {prompt: true}} {
		out.Reset()
		testcheck.NoError(t, printDispatch(projection, nil, &out))
		if !strings.Contains(out.String(), required.FileGuidance) || !strings.Contains(out.String(), required.TrialResult) {
			t.Fatalf("qualification guidance missing from %s", out.String())
		}
	}
	const run, record = "go test -tags modeltest ./internal/inference -run '^TestCapture$'", "result.json"
	if output, err := planCommand(t, root, "-addstep", "-before", "do", "-title", "Capture", "-reason", "Record the device run.",
		"-run", run, "-record", record, "-vcmd", "go test ./internal/inference -run '^TestReceipt$'", "replay/capture"); err != nil {
		t.Fatalf("add run step: %v\n%s", err, output)
	}
	if capture := project(""); capture.Step != "capture" || capture.Run != run || capture.Record != record ||
		!capture.CardWork || plan.OnTheCard(capture.Verify) {
		t.Fatalf("dispatch lost the device command, its record or its host check: %+v", capture)
	}
	if err := printDispatch(cli{next: true, json: true, from: from}, nil, &out); err == nil {
		t.Fatal("run step accepted a candidate in place of its record")
	}
	document.Items = nil
	testcheck.NoError(t, plan.Save(plan.Path, document))
	done := project(from)
	if !done.Complete || len(done.Land)+len(done.Check) != 0 || len(done.Status) == 0 || len(done.Leftovers) == 0 {
		t.Fatalf("complete dispatch = %+v", done)
	}
}

func TestTheNextResponseNamesAPendingPush(t *testing.T) {
	t.Setenv(plan.AutomationWorkerEnvironment, "")
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("next-checkpoint"))
	document := plan.Plan{Campaign: "Publish only on request", Items: []plan.Item{{ID: "item", Title: "Replay", Steps: []plan.Step{{
		ID: "do", Title: "Replay", Verify: "go test ./x -run '^TestX$'",
	}}}}}
	root := initializePlanTestRepository(t, document)
	t.Chdir(root)
	git := func(args ...string) string {
		t.Helper()
		return strings.TrimSpace(string(testcheck.Must(commandInput(root, nil, "git", args...))(t)))
	}
	git("update-ref", "refs/remotes/origin/main", "HEAD")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, ".gitignore", "/.overgo-runtime/\n/overgodb-store/\n")
	testcheck.WriteTextFile(t, root, "internal/sample/sample_test.go", "//go:build cudatest\n\npackage sample\nimport \"testing\"\nfunc TestX(t *testing.T){}\n")
	git("add", "go.mod", ".gitignore", "internal")
	git("commit", "-qm", "sample")
	head := git("rev-parse", "HEAD")
	project := func(c cli) []string {
		t.Helper()
		var out bytes.Buffer
		c.next, c.json = true, true
		testcheck.NoError(t, printDispatch(c, nil, &out))
		var answer struct {
			Pending []string `json:"pending_push"`
			Error   string   `json:"checkpoint_error"`
		}
		testcheck.NoError(t, json.Unmarshal(out.Bytes(), &answer))
		if answer.Error != "" {
			t.Fatal(answer.Error)
		}
		return answer.Pending
	}
	if got := project(cli{}); len(got) != 0 {
		t.Fatalf("offered a push without results: %q", got)
	}
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	key := plan.PassedTest("overgo/internal/sample", "TestX")
	pass := plan.TestResult{Commit: head, Ended: time.Now(), Lane: "cuda", Reads: map[string]string{}}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: pass}, "cuda"))
	reach := plan.ExecutedReach{Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"internal/sample/sample_test.go TestX"}}
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
	if got := project(cli{}); !slices.Equal(got, []string{"go", "run", "./cmd/loop", "-push", head, "-confirm-push"}) {
		t.Fatalf("missing covered checkpoint: %q", got)
	}
	for _, c := range []cli{{worker: "test-worker"}, {from: "feature"}} {
		if got := project(c); len(got) != 0 {
			t.Fatalf("offered a push to a worker or candidate: %q", got)
		}
	}
	// Finishing the next individual test and yielding a lane does not
	// unpublish the preceding complete milestone from dispatch.
	t.Setenv("OVERGO_DATA_ROOT", root)
	names := landing.RetestLaneNames(t.Context())
	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	whole := map[string]plan.TestResult{}
	for _, name := range names {
		lane := plan.TestResult{Commit: head, Ended: time.Now(), DataDigest: digest}
		if name == "cuda" {
			lane.Reads = map[string]string{}
			lane.DataDigest = ""
		}
		whole[plan.LaneTest(name)] = lane
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, whole, names...))
	testcheck.WriteTextFile(t, root, "internal/sample/new_test.go", "//go:build cudatest\n\npackage sample\nimport \"testing\"\nfunc TestNew(t *testing.T){}\n")
	git("add", "internal")
	git("commit", "-qm", "partial")
	tip := git("rev-parse", "HEAD")
	testcheck.NoError(t, plan.RecordResults(trunk, map[string]plan.TestResult{
		key:                   {Lane: "cuda", Commit: tip, Reads: map[string]string{}, Ended: time.Now()},
		plan.LaneTest("cuda"): {Commit: tip, Yielded: true, Ended: time.Now()},
	}, map[string]plan.LaneOwed{"cuda": {Commit: tip, Read: time.Now(), Tests: 2, Owed: 1}}, names...))
	if got := project(cli{}); !slices.Equal(got, []string{"go", "run", "./cmd/loop", "-push", head, "-confirm-push"}) {
		t.Fatalf("partial run hid the older milestone: %q", got)
	}
	if git("rev-parse", "origin/main") == head {
		t.Fatal("dispatch moved the tracking ref")
	}
	git("update-ref", "refs/remotes/origin/main", head)
	if got := project(cli{}); len(got) != 0 {
		t.Fatalf("offered a published checkpoint: %q", got)
	}
}
