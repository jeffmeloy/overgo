package main

import (
	"bytes"
	"encoding/json"
	"slices"
	"testing"

	"overgo/internal/plan"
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
	if !done.Complete || done.Item != "" || done.Line != "plan complete: every item is done" {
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
	CardWork                              bool `json:"card_work"`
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
	if here.Verify != step.Verify || here.Rationale != step.Rationale || !here.CardWork || !slices.Equal(here.Files, step.Files) ||
		!slices.Equal(here.Check, []string{"go", "run", "./cmd/plan", "-verify", "replay/do"}) ||
		!slices.Equal(here.Land, []string{"go", "run", "./cmd/loop", "-land", "replay/do", "-message-file", "-"}) {
		t.Fatalf("local dispatch = %+v", here)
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
