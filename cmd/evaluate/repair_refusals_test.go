package main

import (
	"encoding/json"
	"maps"
	"os"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

func TestRepairEditRefusalsByCause(t *testing.T) {
	type editCount struct{ Turns, OutputTokens int }
	type editReport struct {
		Receipt                     artifact.ID
		Attempts, Submitted, Tested int
		Exposures                   map[string]searchCount
		Outcomes                    map[string]int
		ByCause                     map[string]map[string]editCount
	}
	run := testcheck.Must(heldSearch())(t).Run
	var r editReport
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_refusals.json", &r))
	if run == nil || r.Receipt != run.Receipt || r.Attempts != run.Attempts || !maps.Equal(r.Exposures, run.Exposures) || r.Submitted != run.Stages.Submitted || r.Tested != run.Stages.Tested {
		t.Fatal("edit report is not the frozen first-wave search")
	}
	total := map[string]editCount{}
	var turns, tokens, attempts int
	for _, n := range r.Outcomes {
		attempts += n
	}
	for cause, rows := range r.ByCause {
		var sum editCount
		for outcome, n := range rows {
			if r.Outcomes[outcome] <= 0 || n.Turns <= 0 || n.OutputTokens < 0 {
				t.Fatalf("invalid %q/%q count %+v", cause, outcome, n)
			}
			sum.Turns += n.Turns
			sum.OutputTokens += n.OutputTokens
		}
		total[cause] = sum
		turns += sum.Turns
		tokens += sum.OutputTokens
	}
	if attempts != run.Attempts || r.Outcomes["verified"] != run.Solved || turns != 1732 || tokens != 524082 || total["assertion failed"].Turns != run.Stages.AssertionFailed || total["build or incomplete"].Turns != run.Stages.BuildOrIncomplete || total["verified"].Turns != run.Stages.Verified {
		t.Fatalf("unreconciled attempts, turns or tokens: %d %d %d, %+v", attempts, turns, tokens, total)
	}
	untested := 0
	for cause, want := range map[string]editCount{"old not found": {25, 29669}, "unchanged replacement": {23, 23559}, "already tested": {5, 6663}, "missing old": {1, 5956}} {
		if total[cause] != want {
			t.Errorf("%s: got %+v, want %+v", cause, total[cause], want)
		}
		untested += total[cause].Turns
	}
	if untested != r.Submitted-r.Tested || total["malformed below output limit"] != (editCount{18, 14429}) || total["malformed at output limit"].Turns != 0 || total["no recorded call or result"].Turns != 22 {
		t.Fatalf("missing refusal, generation or incomplete turn: %+v", total)
	}

	// Separate the context-limited malformed turn from an edit. A refused
	// call and a failed test both cost tokens, only the latter reached a judge.
	fixture := searchBaseline{Protocol: presenceProtocol{Rule: searchRule, Tools: run.Protocol.Tools, Output: 10, Context: 20, Turns: 2, Wall: time.Second}, Attempts: 2, Stages: repairStages{Submitted: 2, Tested: 1}}
	patch := modelapi.ChatMessage{ToolCalls: []modelapi.ChatToolCall{{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.patch", Arguments: "{}"}}}}
	input := []presenceAttempt{
		{Outcome: "turn limit", Turns: []repairTurn{
			{PromptTokens: 13, OutputTokens: 7, Result: "malformed tool call"},
			{Reply: patch, OutputTokens: 6, Result: `refused: agent tool: "repair.patch" failed: old not found in current source`},
		}},
		{Outcome: "wall limit", Turns: []repairTurn{
			{PromptTokens: 10, OutputTokens: 7, Result: "malformed tool call"},
			{Reply: patch, OutputTokens: 9, Streams: []string{"judge"}, Result: "failed TestA"},
		}},
	}
	reading := presenceReading{Started: time.Now(), CardWall: time.Second, Verdict: fixture.Protocol.zeroVerdict(), Attempts: input}
	for i := range input {
		a := &input[i]
		a.Base, a.PredictedFailure, a.PredictedWall = a.Outcome, "TestA", time.Second
		a.Undo, a.UndoStreams, a.Wall, a.CPU = []string{"TestA"}, []string{"failed"}, time.Second, time.Second
		for j := range a.Turns {
			a.Turns[j].Generation = time.Millisecond
		}
		a.Turns[1].PromptTokens = 1
		reading.Cases = append(reading.Cases, presenceCase{Base: a.Base, Checks: []string{"go test ./cmd/evaluate -run ^TestA$"}})
	}
	fixture.Protocol.Selection = testcheck.Must(artifact.JSONID(artifact.KindEvidence, reading.Cases))(t).String()
	reading.Protocol = fixture.Protocol
	fixture.Series = testcheck.Must(artifact.JSONID(artifact.KindProfile, reading.Protocol))(t)
	testcheck.NoError(t, reading.verify(reading.Protocol))
	content := testcheck.Must(artifact.JSONContent(presenceEvidence, reading))(t)
	roots, db := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	testcheck.Must(artifact.CommitBatch(t.Context(), db, artifact.Batch{Key: "refusals", Contents: []artifact.Content{content}}))(t)
	fixture.Receipt = content.Descriptor.ID
	saved, stdout := searchHeld, os.Stdout
	defer func() { searchHeld, os.Stdout = saved, stdout }()
	report := func() error {
		searchHeld = testcheck.Must(json.Marshal(searchTable{Rule: searchRule, Run: &fixture}))(t)
		return runEvaluationCommand("-worker-presence", "-budget", "3m", "edit-refusals")
	}
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "report"))(t)
	os.Stdout = out
	err := report()
	os.Stdout = stdout
	testcheck.NoError(t, out.Close())
	testcheck.NoError(t, err)
	var got editReport
	testcheck.NoError(t, jsonfile.DecodeStrict(out.Name(), &got))
	if got.ByCause["old not found"]["turn limit"] != (editCount{1, 6}) || got.ByCause["malformed at output limit"]["turn limit"] != (editCount{1, 7}) || got.ByCause["malformed below output limit"]["wall limit"] != (editCount{1, 7}) || got.ByCause["assertion failed"]["wall limit"] != (editCount{1, 9}) {
		t.Fatalf("causes crossed outcomes: %+v", got)
	}
	fixture.Stages.Tested++
	if err := report(); err == nil {
		t.Fatal("counted a patch with no test receipt as tested")
	}
}
