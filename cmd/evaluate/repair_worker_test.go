package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
	"overgo/internal/testutil"
	"overgo/internal/verifycmd"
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
	protocol, _, err := freezeSourcePresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	return store, id, protocol, tools
}

func TestRepairWorkerOnlySeesAssignedSource(t *testing.T) {
	ctx := t.Context()
	store, id, protocol, tools := repairWorkerFixture(t)
	view := map[string]string{"x.go": "package x\nfunc Example() {}\n"}
	judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}, solution: "forbidden", Neighbor: "forbidden", tests: []string{"forbidden"}}}
	a := presenceAttempt{Base: "forbidden", Undo: []string{"TestExample"}, PositiveStreams: []string{"forbidden"}}
	calls := [][3]string{
		{"repair.file", `{"path":"../docs/plan.json"}`, "refused"},
		{"repair.file", `{"path":"x.go"}`, "package x"},
		{"repair.symbol", `{"path":"x.go","symbol":"Example"}`, "2 func Example"},
		{"repair.patch", `{"path":"x_test.go","old":"a","new":"b"}`, "refused"},
		{"repair.check", `{}`, "failed TestExample"},
	}
	protocol.Turns = len(calls) + 1
	n := 0
	testcheck.NoError(t, a.solve(ctx, judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		history := q.messages()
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

func TestRepairWorkerKeepsSourceAndToolsThroughRevision(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	const source = "func count() int { return 0 }"
	view := map[string]string{"x.go": "package x\n" + source + "\n" + strings.Repeat("// other helper\n", repairContext)}
	judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}}}
	a := presenceAttempt{Base: "base", Undo: []string{"TestCountIncludesFirst"}}
	testcheck.NoError(t, a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		n := len(a.Turns) + 1
		history := q.messages()
		if len(offered) != 4 || !reflect.DeepEqual(offered, tools) {
			t.Fatalf("turn %d changed the catalog", n)
		}
		if !strings.Contains(history[0].Content, a.Undo[0]) || !strings.Contains(history[0].Content, "\n"+source+"\n") || !strings.Contains(history[0].Content, "repair.patch") {
			t.Fatalf("no copyable edit on turn %d: %q", n, history[0].Content)
		}
		if n == 1 && (!strings.Contains(q.instruction, "repair.file") || strings.Contains(q.instruction, "patch now") || len(strings.Join(q.pages, "")) <= 2*repairContext) {
			t.Fatal("first turn forced an edit or restricted source to the historical window", q.instruction)
		}
		if n == 7 && !strings.Contains(history[0].Content, "repair.file") {
			t.Fatal("lost earlier read after invalid reply")
		}
		if n == 8 && !strings.Contains(history[len(history)-1].Content, "not found") {
			t.Fatal("missing stale edit feedback")
		}
		name, args := "repair.file", `{"path":"x.go"}`
		switch n {
		case 2:
			name, args = "repair.check", `{}`
		case 4:
			name, args = "repair.symbol", `{"path":"x.go","symbol":"count"}`
		case 6:
			return repairTurn{Result: "malformed tool call"}, nil
		case 7, 8:
			if n == 7 && len(history) != 1 || n == 8 && !strings.HasPrefix(history[len(history)-1].Content, "refused:") {
				t.Fatal("replayed malformed call or lost rejection", history)
			}
			name, args = "repair.patch", `{"path":"x.go","old":"missing","new":"return 1"}`
		}
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: name, Arguments: args}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	}))
	if len(a.Turns) != 8 || a.Outcome != "no progress" || a.Turns[5].Result != "malformed tool call" {
		t.Fatal(a)
	}
}

func TestRepairWorkerRanksCurrentCodeAndOffersAnExactEdit(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	const target = "func expireHTTPLeases() bool {\n\treturn now > deadline\n}\n"
	const old = "now > deadline"
	paths := []string{"first.go", "last.go"}
	noise := strings.Repeat("// HTTP requests\n", repairContext)
	files := map[string]string{"first.go": noise, "last.go": noise + target, "hidden.go": "forbidden expireHTTPLeases"}
	var q repairRequest
	a := presenceAttempt{Base: "source", Undo: []string{"TestHTTPLeaseExpiresAtDeadline"}}
	protocol.Turns = 1
	testcheck.NoError(t, a.solve(t.Context(), repairJudge{task: presenceCase{Paths: paths}}, files, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, req repairRequest) (repairTurn, error) {
		q = req
		return repairTurn{}, nil
	}))
	pages := q.pages
	if len(pages) == 0 || !strings.HasSuffix(pages[0], "\n"+target) || strings.Contains(strings.Join(pages, ""), "forbidden") {
		t.Fatal("lost late matching code or exposed unassigned contents")
	}
	// Admission is exercised through solve in TestRepairWorkerReadsThroughPatch.
	call := modelapi.ChatToolFunction{Name: "repair.patch", Arguments: `{"path":"last.go","old":"now > deadline","new":"now >= deadline"}`}
	testcheck.NoError(t, q.focus(call, files))
	files["last.go"] = strings.Replace(files["last.go"], old, "now >= deadline", 1)
	q.failure = "failed TestRequests"
	current := q.excerpts(files)
	if !strings.Contains(current[0], "now >= deadline") || strings.Contains(strings.Join(current, ""), old) {
		t.Fatal("revision lost current edit")
	}
}

func TestRepairFailureSeparatesMixedBuilds(t *testing.T) {
	const assertions = `{"Package":"a","Action":"start"}
{"Package":"a","Action":"run","Test":"TestZ"}
{"Package":"a","Action":"fail","Test":"TestZ"}
{"Package":"a","Action":"run","Test":"TestA"}
{"Package":"a","Action":"fail","Test":"TestA"}
{"Package":"a","Action":"fail"}
`
	const broken = `{"Package":"b","Action":"start"}
{"Package":"b","Action":"output","Output":"hidden.go: private diagnostic"}
{"Package":"b","Action":"fail"}
`
	for _, tc := range []struct{ stream, want string }{
		{assertions, "TestA, TestZ"}, {broken, "build or incomplete test"}, {assertions + broken, "build or incomplete test, TestA, TestZ"},
	} {
		report := testcheck.Must(testevidence.GoTestJSONReport(tc.stream))(t)
		got := repairFailure(report, []string{"TestZ", "TestA"}, false)
		if got != tc.want {
			t.Fatalf("feedback %q, want %q", got, tc.want)
		}
		if strings.Contains(tc.stream, "hidden.go") && repairFailure(report, []string{"TestZ", "TestA"}, true) != "" {
			t.Fatal("broken package certified an undo")
		}
	}
}

func TestRepairIndependentUndo(t *testing.T) {
	// A complete-looking panel with unrelated positive streams must
	// not qualify as a measured worker ceiling.
	_, _, protocol, _ := repairWorkerFixture(t)
	p := presenceReading{Started: time.Now(), CardWall: time.Minute, Verdict: "worker ceiling"}
	for _, pin := range presencePins {
		p.Cases = append(p.Cases, presenceCase{Base: pin.Neighbor, Checks: []string{"go test ./cmd/evaluate -run ^TestExample$"}})
		p.Attempts = append(p.Attempts, presenceAttempt{
			Base: pin.Neighbor, PredictedFailure: "TestExample", PredictedWall: protocol.Wall,
			Undo: []string{"TestExample"}, UndoStreams: []string{"failed"}, PositiveStreams: []string{"passed", "neighbor"},
			Turns: []repairTurn{{Generation: time.Second, PromptTokens: 1}}, Outcome: "no single tool call", Wall: time.Second, CPU: time.Second,
		})
	}
	protocol.Selection = testcheck.Must(artifact.JSONID(artifact.KindEvidence, p.Cases))(t).String()
	p.Protocol = protocol
	if err := p.verify(protocol); err == nil || !strings.Contains(err.Error(), "positive controls") {
		t.Fatalf("wrong verdict on substituted positive controls: %v", err)
	}

	const original = "go test ./cmd/validate ./cmd/loop -count=1 -run '^(TestARerunMeasuresOnlyWhatFailedOrChanged|TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds)$'"
	c := presenceCase{Base: cellCreditBase, Checks: []string{original}}
	subset := testcheck.Must(verifycmd.ParseVerify(c.undoCheck(c.Checks[0])))(t).Segments[0]
	if !reflect.DeepEqual(subset.Packages, []string{"./cmd/loop"}) || !reflect.DeepEqual(subset.Target.Names, []string{"TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds"}) || c.Checks[0] != original {
		t.Fatal("wrong independent check or changed candidate", subset, c.Checks)
	}
	c.Base = "another base"
	if c.undoCheck(original) != original {
		t.Fatal("narrowed an unrelated undo")
	}
	const start = `{"Package":"loop","Action":"start"}
{"Package":"loop","Action":"run","Test":"TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds","Time":"2026-01-01T00:00:00Z"}
`
	const fail = `{"Package":"loop","Action":"fail","Test":"TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds","Time":"2026-01-01T00:00:01Z","Elapsed":1}
`
	const end = `{"Package":"loop","Action":"fail"}
`
	const build = `{"Package":"validate","Action":"start"}
{"Package":"validate","Action":"fail","FailedBuild":"validate"}
`
	for stream, want := range map[string]string{
		start + fail + end:         cellCreditUndo,
		build:                      "",
		start + fail + end + build: "",
		fail + end:                 "",
		start + fail:               "",
		strings.ReplaceAll(start+fail+end, cellCreditUndo, "TestUnrelated"): "",
	} {
		report := testcheck.Must(testevidence.GoTestJSONReport(stream))(t)
		if got := repairFailure(report, subset.Target.Names, true); got != want {
			t.Fatalf("undo %q, want %q for %s", got, want, stream)
		}
	}
}

func TestRepairRequiresBothPackagesForTheSameName(t *testing.T) {
	const command = "go test ./internal/scorecard ./cmd/validate -count=1 -run '^TestAReadingIsItsOwnRunsMedian$'"
	seg := testcheck.Must(verifycmd.ParseVerify(command))(t).Segments[0]
	const pass = `{"Package":"overgo/internal/scorecard","Action":"start"}
{"Package":"overgo/internal/scorecard","Action":"run","Test":"TestAReadingIsItsOwnRunsMedian"}
{"Package":"overgo/internal/scorecard","Action":"pass","Test":"TestAReadingIsItsOwnRunsMedian"}
{"Package":"overgo/internal/scorecard","Action":"pass"}
`
	const empty = `{"Package":"overgo/cmd/validate","Action":"start"}
{"Package":"overgo/cmd/validate","Action":"pass"}
`
	both := pass + strings.ReplaceAll(pass, "internal/scorecard", "cmd/validate")
	for _, stream := range []string{pass, pass + empty, both} {
		report := testcheck.Must(testevidence.GoTestJSONReport(stream))(t)
		if err := repairPass(report, seg); (err == nil) != (stream == both) {
			t.Fatalf("verdict %v for %s", err, stream)
		}
	}
}

func TestFreshSearchStopsUnproductiveCycles(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}}}
	view := map[string]string{"x.go": "package x\nfunc Example() {}\n"}
	a := presenceAttempt{Base: "base", Undo: []string{"TestExample"}}
	testcheck.NoError(t, a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		name, args := "repair.check", "{}"
		if q.turn%2 == 0 {
			name, args = "repair.file", `{"path":"x.go"}`
		}
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: name, Arguments: args}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	}))
	if len(a.Turns) != 6 || a.Outcome != "no progress" {
		t.Fatalf("three redundant inspections took %d turns and ended with %q", len(a.Turns), a.Outcome)
	}
}

func TestRepairTrialResume(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	const alias = "evaluation.test-trial"
	panel := testcheck.Must(artifact.ParseID(presencePanel))(t)
	store := overgodbtest.Open(t, dir)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "test-panel", Artifacts: []artifact.Descriptor{{ID: panel}}}))(t)
	testcheck.NoError(t, store.Close())
	_, _, protocol, _ := repairWorkerFixture(t)
	p := presenceReading{Started: time.Now(), CardWall: time.Minute, Verdict: "in flight"}
	var controls [][]string
	for _, pin := range presencePins {
		p.Cases = append(p.Cases, presenceCase{Base: pin.Neighbor, Checks: []string{"go test ./cmd/evaluate -run ^TestExample$"}})
		p.Attempts = append(p.Attempts, presenceAttempt{Base: pin.Neighbor, PredictedFailure: "TestExample", PredictedWall: protocol.Wall, Undo: []string{"TestExample"}, UndoStreams: []string{"failed"}, PositiveStreams: []string{"passed", "neighbor"}, Wall: time.Second, CPU: time.Second})
		controls = append(controls, []string{pin.Neighbor, "passed", "neighbor"})
	}
	protocol.Selection = testcheck.Must(artifact.JSONID(artifact.KindEvidence, p.Cases))(t).String()
	protocol.Controls = testcheck.Must(artifact.JSONID(artifact.KindEvidence, []any{controls, nil}))(t).DigestHex()
	p.Protocol = protocol
	claim := testcheck.Must(p.publish(ctx, dir, alias, artifact.ID{}))(t)
	if _, err := p.publish(ctx, dir, alias, artifact.ID{}); err == nil {
		t.Fatal("two workers admitted to the same attempt")
	}
	p.Attempts[0].Turns = []repairTurn{{Generation: time.Second, PromptTokens: 1}}
	p.Attempts[0].Outcome = "no single tool call"
	p.Verdict = "checkpoint"
	held := testcheck.Must(p.publish(ctx, dir, alias, claim))(t)
	db := overgodbtest.OpenReadOnly(t, dir)
	restored := testcheck.Must(artifact.RequireJSON[presenceReading](ctx, db, presenceEvidence, held))(t)
	if err := restored.verify(protocol); err == nil {
		t.Fatal("partial trial earned a verdict")
	}
	if !reflect.DeepEqual(restored.Attempts, p.Attempts) || restored.CardWall != p.CardWall {
		t.Fatal("lost prior results or charges")
	}
	restored.Attempts[2].Turns = restored.Attempts[0].Turns
	if _, err := restored.publish(ctx, dir, alias, held); err == nil {
		t.Fatal("accepted a generation after a gap")
	}
	restored.Attempts[2].Turns = nil
	restored.Verdict = "in flight"
	testcheck.Must(restored.publish(ctx, dir, alias, held))(t)
	if _, err := restored.publish(ctx, dir, alias, held); err == nil {
		t.Fatal("checkpoint admitted twice")
	}
}

func TestRepairWorkerJudgesCoupledEditsTogether(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	judge := repairJudge{tree: t.TempDir(), task: presenceCase{Paths: []string{"x.go", "y.go"}, Checks: []string{"invalid"}}}
	view := map[string]string{"x.go": "old", "y.go": ""}
	x := filepath.Join(judge.tree, "x.go")
	testcheck.NoError(t, os.WriteFile(x, []byte("old"), 0600))
	const first = `{"edits":[{"path":"x.go","old":"old","new":"next"},`
	calls := []string{
		first + `{"path":"hidden.go","old":"","new":"leak"}]}`,
		first + `{"path":"x.go","old":"next","new":"old"}]}`,
		first + `{"path":"x.go","old":"next","new":"done"},{"path":"y.go","old":"","new":"new"}]}`,
	}
	protocol.Turns = len(calls)
	a := presenceAttempt{Base: "coupled", Undo: []string{"TestExample"}}
	err := a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.patch", Arguments: calls[q.turn-1]}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	})
	if len(a.Turns) != 3 || !strings.HasPrefix(a.Turns[0].Result, "refused:") || !strings.Contains(a.Turns[1].Result, "already tested") || len(a.Turns[1].Streams) != 0 || err == nil || !strings.Contains(err.Error(), "unsupported repair oracle") || !strings.HasSuffix(a.Turns[2].Result, "(rolled back)") {
		t.Fatalf("only the complete scoped batch should reach the unavailable judge: %+v, %v", a.Turns, err)
	}
	if _, err := os.Stat(filepath.Join(judge.tree, "y.go")); !os.IsNotExist(err) || string(testcheck.Must(os.ReadFile(x))(t)) != "old" || view["x.go"] != "old" || view["y.go"] != "" {
		t.Fatal("incomplete revision changed the next turn")
	}
}

// Exercise the same calls and prompt as the scripted panel reader. Stop at
// the oracle boundary here so the fast check needs no private build cache.
func TestRepairWorkerReadsThroughPatch(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	view := map[string]string{
		"a.go": "package a\n" + strings.Repeat("// context\n", 250) + "func count() int { return 0 }\n",
		"b.go": "package a\nconst one = 1\n",
	}
	judge := repairJudge{tree: t.TempDir(), task: presenceCase{Paths: []string{"a.go", "b.go"}, Checks: []string{"invalid"}}}
	a := presenceAttempt{Base: "reader", Undo: []string{"TestCount"}}
	call := func(id, name, args string) modelapi.ChatToolCall {
		return modelapi.ChatToolCall{ID: id, Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair." + name, Arguments: args}}
	}
	read := call("a", "file", `{"path":"a.go"}`)
	fix := call("fix", "patch", `{"edits":[{"path":"a.go","old":"return 0","new":"return one"}]}`)
	err := a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		var calls []modelapi.ChatToolCall
		h := q.messages()
		switch q.turn {
		case 1:
			calls = []modelapi.ChatToolCall{read, call("b", "file", `{"path":"b.go"}`)}
		case 2:
			if len(h) != 4 || h[2].ToolCallID != "a" || !strings.Contains(h[2].Content, "252 func count") || h[3].ToolCallID != "b" || !strings.Contains(h[3].Content, "2 const one") {
				t.Fatal("lost a batched read or truncated the page at the historical limit")
			}
			calls = []modelapi.ChatToolCall{read}
		case 3:
			if !strings.Contains(h[len(h)-1].Content, "Already read, unchanged") {
				t.Fatal("no repeat warning")
			}
			calls = []modelapi.ChatToolCall{call("miss", "symbol", `{"path":"b.go","symbol":"missing"}`)}
		case 4:
			if !strings.Contains(h[len(h)-1].Content, "No matching lines") {
				t.Fatal("silent search miss")
			}
			calls = []modelapi.ChatToolCall{read, fix}
		case 5:
			if len(h) != 1 || !strings.Contains(h[0].Content, "252 func count") || !strings.Contains(h[0].Content, "2 const one") {
				t.Fatal("mixed call executed or earlier numbered pages disappeared")
			}
			calls = []modelapi.ChatToolCall{fix}
		default:
			t.Fatal("patch never reached the judge")
		}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: calls}}, nil
	})
	if len(a.Turns) != 5 || err == nil || !strings.Contains(err.Error(), "unsupported repair oracle") || !strings.HasSuffix(a.Turns[4].Result, "(rolled back)") {
		t.Fatalf("expected only the final patch to reach the judge, got %d turns, %v", len(a.Turns), err)
	}
}

func TestRepairWorkerCanPatchAfterRepeatedReads(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	judge := repairJudge{tree: t.TempDir(), task: presenceCase{Paths: []string{"x.go"}, Checks: []string{"invalid"}}}
	view := map[string]string{"x.go": "package x\nconst size = 0\n"}
	a := presenceAttempt{Base: "base", Undo: []string{"TestSize"}}
	err := a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		name, args := "repair.file", `{"path":"x.go"}`
		if q.turn <= 4 {
			if len(offered) != 4 {
				t.Fatal("lost inspection tools before the third repeat")
			}
		} else {
			if q.turn != 5 || len(offered) != 1 || offered[0].Function.Name != "repair.patch" || !strings.Contains(q.messages()[0].Content, "2 const size") {
				t.Fatal("missing last patch opportunity or its retained source")
			}
			name, args = "repair.patch", `{"edits":[{"path":"x.go","old":"size = 0","new":"size = 1"}]}`
		}
		call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: name, Arguments: args}}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
	})
	if len(a.Turns) != 5 || err == nil || !strings.Contains(err.Error(), "unsupported repair oracle") || !strings.HasSuffix(a.Turns[4].Result, "(rolled back)") {
		t.Fatalf("stalled before proposing or bypassed the judge after %d turns: %v", len(a.Turns), err)
	}
}

func TestRepairInspectionReusesPrompt(t *testing.T) {
	store, id, protocol, tools := repairWorkerFixture(t)
	var judge repairJudge
	view := map[string]string{}
	var calls []modelapi.ChatToolCall
	for _, letter := range "abcdefghijklmno" {
		path := string(letter) + ".go"
		judge.task.Paths = append(judge.task.Paths, path)
		view[path] = "package x\n" + strings.Repeat("// helper\n", 250) + "// tail of " + path + "\n"
		calls = append(calls, modelapi.ChatToolCall{ID: path, Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.file", Arguments: `{"path":"` + path + `"}`}})
	}
	a := presenceAttempt{Base: "prefix", Undo: []string{"TestHelpers"}}
	protocol.Turns = 3
	var prior []modelapi.ChatMessage
	testcheck.NoError(t, a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		h := q.messages()
		if q.turn > 1 && (len(h) <= len(prior) || !reflect.DeepEqual(h[:len(prior)], prior)) {
			t.Fatal("reformatted a completed inspection prefix")
		}
		prior = h
		if q.turn == 2 {
			for i, c := range calls {
				if h[i+2].ToolCallID != c.ID || !strings.Contains(h[i+2].Content, "tail of "+c.ID) {
					t.Fatal("narrow batch lost end of", c.ID)
				}
			}
		}
		next := calls
		if q.turn != 1 {
			next = []modelapi.ChatToolCall{{ID: "stale", Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.patch", Arguments: `{"path":"a.go","old":"absent","new":"changed"}`}}}
		}
		return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: next}}, nil
	}))
	if len(prior) != 19 {
		t.Fatal("missing completed calls", len(prior))
	}
}

// The ladder's wider levels add what a refused landing prints and the tests it keeps. Names alone add neither,
// and no level lets a patch reach a test.
func TestRepairJudgeShowsOnlyWhatItsLevelAllows(t *testing.T) {
	report := testevidence.GoTestReport{Diagnostics: []string{
		"a [a.test]:\n./x.go:3:9: undefined: missing\n./x_test.go:9:2: too many arguments", "a:\n" + strings.Repeat("noise\n", repairContext), "a: TestSize:\n    x_test.go:3: size 0, want 1",
	}}
	if said := (repairJudge{}).said(report, "TestSize"); said != "" {
		t.Fatalf("names alone carried output %q", said)
	}
	for _, shows := range []string{showOutput, showTests} {
		said := repairJudge{shows: shows}.said(report, "TestOther, TestSize")
		if !strings.HasPrefix(said, "\na: TestSize:\n") || !strings.Contains(said, "size 0, want 1") || !strings.Contains(said, "./x.go:3:9: undefined: missing") || !strings.Contains(said, "too many arguments") || len(said) > repairContext+1 {
			t.Fatalf("level %q lost a diagnostic, its order or its bound in %d bytes", shows, len(said))
		}
		if strings.Contains(said, "x_test.go") != (shows == showTests) || strings.Contains(said, "\n    hidden test: size 0, want 1") == (shows == showTests) || strings.Contains(said, "\nhidden test: too many arguments") == (shows == showTests) {
			t.Fatalf("level %q and the location of a test: %.200q", shows, said)
		}
	}

	store, id, protocol, tools := repairWorkerFixture(t)
	const test = "package x\nfunc TestSize(t *testing.T) { want(t, size, 1) }\n"
	for _, shows := range []string{"", showOutput, showTests} {
		judge := repairJudge{tree: t.TempDir(), shows: shows, task: presenceCase{Paths: []string{"x.go"}, tests: []string{"x_test.go", "gone_test.go"}, Checks: []string{"invalid"}}}
		view := map[string]string{"x.go": "package x\nconst size = 0\n"}
		a := presenceAttempt{Base: "level " + shows, Undo: []string{"TestSize"}}
		if shows != "" {
			a.UndoOutput = "\na: TestSize:\n    size 0, want 1"
		}
		if shows == showTests {
			view["x_test.go"] = test
		}
		calls := [][2]string{
			{"repair.file", `{"path":"x_test.go"}`},
			{"repair.patch", `{"edits":[{"path":"x_test.go","old":"1","new":"0"}]}`},
			{"repair.check", `{}`},
			{"repair.patch", `{"edits":[{"path":"x.go","old":"size = 0","new":"size = 1"}]}`},
		}
		var seen []string
		err := a.solve(t.Context(), judge, view, store, id, protocol, tools, func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			h := q.messages()
			seen = append(seen, h[0].Content, h[len(h)-1].Content)
			if q.turn > len(calls) {
				return repairTurn{}, nil
			}
			c := calls[q.turn-1]
			call := modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: c[0], Arguments: c[1]}}
			return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{call}}}, nil
		})
		if len(a.Turns) != len(calls) || err == nil || !strings.Contains(err.Error(), "unsupported repair oracle") || len(a.Turns[1].Streams) != 0 || !strings.HasPrefix(a.Turns[1].Result, "refused:") {
			t.Fatalf("level %q: a test patch reached the judge or the repair did not: %d turns, %v", shows, len(a.Turns), err)
		}
		all := strings.Join(seen, "\n")
		readable := strings.Contains(all, "Read-only tests\nx_test.go") && strings.Contains(a.Turns[0].Result, "func TestSize") && strings.Contains(a.Turns[1].Result, "read-only")
		if strings.Contains(seen[0], "x_test.go (line 1)\n"+test) != (shows == showTests) {
			t.Fatalf("level %q: the first prompt and the failing test", shows)
		}
		output := strings.Contains(seen[0], "size 0, want 1") && strings.Contains(a.Turns[2].Result, "size 0, want 1")
		if readable != (shows == showTests) || output != (shows != "") || strings.Contains(all, "gone_test.go") {
			t.Fatalf("level %q showed tests %v and output %v", shows, readable, output)
		}
		if strings.Contains(all, "func TestSize") != (shows == showTests) || shows == "" && strings.Contains(all, "want 1") {
			t.Fatalf("level %q leaked beyond itself", shows)
		}
	}
	for shows, level := range presenceInformation {
		wider, series, err := protocol.informed(shows)
		testcheck.NoError(t, err)
		if wider.Information != shows || !strings.Contains(wider.Prompt, level.says) || strings.Contains(wider.Prompt, "hidden") != (shows == showOutput) || series.DigestHex() != level.series {
			t.Fatalf("level %q is not told what it sees", shows)
		}
	}
	if _, _, err := protocol.informed("answers"); err == nil {
		t.Fatal("admitted an undeclared level")
	}
}
