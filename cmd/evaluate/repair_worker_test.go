package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestRepairWorkerOnlySeesAssignedSource(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	id := agentloop.Identity{Model: testutil.ArtifactID(t, artifact.KindModel, "model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "recipe"), Node: "forward"}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "identity", Artifacts: []artifact.Descriptor{{ID: id.Recipe}}}))(t)
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	tools := testcheck.Must(repairTools(manuals))(t)
	if len(tools) != 4 {
		t.Fatal(tools)
	}
	testcheck.Must(agenttool.PublishManualCatalog(ctx, store, manuals))(t)
	view := map[string]string{"x.go": "package x\nfunc Example() {}\n"}
	judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}, solution: "forbidden", Neighbor: "forbidden", tests: []string{"forbidden"}}}
	a := presenceAttempt{Base: "forbidden", Undo: []string{"TestExample"}}
	calls := [][3]string{
		{"repair.file", `{"path":"../docs/plan.json"}`, "refused"},
		{"repair.file", `{"path":"x.go"}`, "package x"},
		{"repair.symbol", `{"path":"x.go","symbol":"Example"}`, "2 func Example"},
		{"repair.patch", `{"path":"x_test.go","old":"a","new":"b"}`, "refused"},
		{"repair.check", `{}`, "failed TestExample"},
	}
	n := 0
	testcheck.NoError(t, a.solve(ctx, judge, view, store, id, repairTurns, func(_ context.Context, history []modelapi.ChatMessage) (repairTurn, error) {
		if strings.Contains(string(testcheck.Must(json.Marshal(history))(t)), "forbidden") {
			t.Fatal("leaked answer")
		}
		if n > 0 && !strings.Contains(history[len(history)-1].Content, calls[n-1][2]) {
			t.Fatalf("call %d: %+v", n, history)
		}
		if n == len(calls) {
			return repairTurn{}, nil
		}
		c := calls[n]
		n++
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: c[0], Arguments: c[1]}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	}))
	if n != len(calls) || a.Outcome != "no single tool call" {
		t.Fatal(a)
	}
}
