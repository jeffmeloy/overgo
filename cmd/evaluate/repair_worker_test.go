package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func repairWorkerFixture(t *testing.T) (artifact.Repository, agentloop.Identity, presenceProtocol, []modelapi.ChatTool) {
	t.Helper()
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
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	return store, id, protocol, tools
}

func TestRepairWorkerOnlySeesAssignedSource(t *testing.T) {
	ctx := t.Context()
	store, id, protocol, tools := repairWorkerFixture(t)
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
	testcheck.NoError(t, a.solve(ctx, judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, history []modelapi.ChatMessage) (repairTurn, error) {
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

func TestRepairWorkerReservesAPatchAndRevision(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	const source = "func count() int { return 0 }"
	view := map[string]string{"x.go": "package x\n" + source + "\n"}
	judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}}}
	a := presenceAttempt{Base: "base", Undo: []string{"TestCountIncludesFirst"}}
	testcheck.NoError(t, a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, offered []modelapi.ChatTool, history []modelapi.ChatMessage) (repairTurn, error) {
		n := len(a.Turns) + 1
		name, args := "repair.file", `{"path":"x.go"}`
		if n == 1 {
			name, args = "repair.check", `{}`
		}
		if n < 7 {
			if len(offered) != 4 {
				t.Fatalf("turn %d has %d tools", n, len(offered))
			}
		} else {
			if len(offered) != 1 || offered[0].Function.Name != "repair.patch" {
				t.Fatalf("turn %d offered %v", n, offered)
			}
			// Context trimming can drop the first check. The retained user message
			// must still name the failure when the worker has to propose an edit.
			if !strings.Contains(history[0].Content, a.Undo[0]) {
				t.Fatalf("lost failing check at turn %d: %q", n, history[0].Content)
			}
			if n == 7 && !strings.Contains(history[len(history)-1].Content, "\n2 "+source+"\n") {
				t.Fatal("worker cannot copy literal source from the last page")
			}
			if n == 8 && !strings.HasPrefix(history[len(history)-1].Content, "refused:") {
				t.Fatal("missing feedback on the rejected patch")
			}
			name, args = "repair.patch", `{"path":"x.go","old":"missing","new":"return 1"}`
		}
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: name, Arguments: args}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	}))
	if len(a.Turns) != 8 || a.Outcome != "turn limit" || tools[0].Function.Name != "repair.file" {
		t.Fatal(a)
	}
}
