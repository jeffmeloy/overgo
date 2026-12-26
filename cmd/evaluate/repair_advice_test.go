package main

import (
	"context"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// Keep the assertions executable when the landing restores production.
type adviceWorker interface {
	solverReply(int, string, repairReply) repairReply
}

func TestRepairAdviceIntervention(t *testing.T) {
	run, ok := scopedRunOf("advice")
	if !ok || !editorRule(run.rule) {
		t.Fatal("missing advice candidate")
	}
	const instruction = "Submit the smallest exact replacement justified by the failing assertion and current source."
	call := func(name, args string) modelapi.ChatToolCall {
		return modelapi.ChatToolCall{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: name, Arguments: args}}
	}
	file := call("repair.file", `{"path":"x.go"}`)
	other := call("repair.file", `{"path":"x.go","line":2}`)
	symbol := call("repair.symbol", `{"path":"x.go","symbol":"count"}`)
	check := call("repair.check", "{}")
	refused := call("repair.patch", `{"path":"x.go","old":"missing","new":"1"}`)
	for _, tc := range []struct {
		name  string
		turns [][]modelapi.ChatToolCall
		offer int
	}{
		{"cross-turn batch", [][]modelapi.ChatToolCall{{file}, {check}, {file, other}, {refused}, {file}, {file}}, 4},
		{"same refusal twice", [][]modelapi.ChatToolCall{{refused}, {refused}, {refused}, {file}, {file}}, 3},
		{"unoffered tool", [][]modelapi.ChatToolCall{{file}, {file}, {check}, {other}}, 3},
		{"same batch only", [][]modelapi.ChatToolCall{{file, file}, {other}, {check}}, 0},
		{"symbols and checks", [][]modelapi.ChatToolCall{{symbol}, {symbol}, {check}, {check}}, 0},
		{"refusal resets reads", [][]modelapi.ChatToolCall{{file}, {refused}, {file}, {refused}, {other}}, 0},
		{"last turn", [][]modelapi.ChatToolCall{{file}, {file}}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store, id, protocol, tools := repairWorkerFixture(t)
			protocol.Rule, protocol.Turns = run.rule, len(tc.turns)
			p := presenceReading{Protocol: protocol, CardWall: 1, Attempts: []presenceAttempt{{Base: "test", Undo: []string{"TestCount"}}},
				Editor: &editorReply{Wall: 1, Turn: repairTurn{Generation: 1, PromptTokens: 1, OutputTokens: 1, Reply: modelapi.ChatMessage{Content: instruction}}}}
			worker, ok := any(p).(adviceWorker)
			if !ok {
				t.Fatal("missing advice dispatch")
			}
			generate := func(_ context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
				messages := q.messages()
				if q.turn == tc.offer {
					if len(offered) != 1 || offered[0].Function.Name != "repair.patch" || strings.Count(messages[0].Content, instruction) != 1 ||
						!strings.Contains(messages[0].Content, "TestCount") || !strings.Contains(messages[0].Content, "return 0") {
						t.Fatalf("turn %d missing patch-only instruction or evidence: %v %v", q.turn, offered, messages)
					}
				} else if len(offered) != len(tools) || slices.ContainsFunc(messages, func(m modelapi.ChatMessage) bool { return strings.Contains(m.Content, instruction) }) {
					t.Fatalf("advice changed ordinary search at turn %d", q.turn)
				}
				return repairTurn{Reply: modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, ToolCalls: tc.turns[q.turn-1]}}, nil
			}
			a := &p.Attempts[0]
			view := map[string]string{"x.go": "package x\nfunc count() int { return 0 }\n"}
			judge := repairJudge{task: presenceCase{Paths: []string{"x.go"}}}
			testcheck.NoError(t, a.solve(t.Context(), judge, view, store, id, protocol, tools, worker.solverReply(0, "", generate)))
			if len(a.Turns) != len(tc.turns) || a.Outcome != "turn limit" {
				t.Fatalf("search stopped after %d turns: %s", len(a.Turns), a.Outcome)
			}
			screen := adviceScreen{WorkLimit: scopedCardWall}
			testcheck.NoError(t, screen.validate(p))
			if tc.offer > 0 {
				if tc.name == "unoffered tool" && a.Turns[tc.offer-1].Result != "malformed tool call" {
					t.Fatal("executed an unoffered inspection")
				}
				p.Editor.Turn.Reply.Content = "Use a different fix."
				if screen.validate(p) == nil {
					t.Fatal("accepted changed editor text")
				}
				p.Editor.Turn.Reply.Content = instruction
				a.Turns[tc.offer-1] = repairTurn{}
				if screen.validate(p) == nil {
					t.Fatal("accepted missing intervention")
				}
			}
		})
	}
}

// Price scripted turns through the same audit and pairing path used at export.
// A sixth unexposed gain cannot substitute for a sixth gain after advice.
func TestRepairAdvicePairedGains(t *testing.T) {
	run, ok := scopedRunOf("advice")
	if !ok {
		t.Fatal("missing advice candidate")
	}
	_, _, protocol, tools := repairWorkerFixture(t)
	protocol.Rule = run.rule
	p := presenceReading{Protocol: protocol, CardWall: 1, Reused: make([]artifact.ID, 6), Attempts: make([]presenceAttempt, 41),
		Editor: &editorReply{Wall: 1, Turn: repairTurn{Generation: 1, PromptTokens: 1, OutputTokens: 1, Reply: modelapi.ChatMessage{Content: "Patch the exact assertion."}}}}
	worker := any(p).(adviceWorker)
	patch := modelapi.ChatMessage{ToolCalls: []modelapi.ChatToolCall{{Function: modelapi.ChatToolFunction{Name: "repair.patch"}}}}
	verified := repairTurn{Reply: patch, Result: "verified"}
	control := &searchBaseline{Attempts: 41}
	revision := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t).Run.Receipt
	for i := range p.Reused {
		p.Reused[i] = revision
	}
	for i := range p.Attempts {
		a := &p.Attempts[i]
		a.Base, a.Outcome = strconv.Itoa(i), "turn limit"
		if i < 14 || i >= 30 {
			continue
		}
		solve := auditedSolve{Base: a.Base, Wall: 1, Held: 1, Streams: []string{"audit"}, Revision: revision}
		p.Screened = append(p.Screened, solve)
		p.Solved++
		a.Outcome = "verified"
		if i >= 20 {
			control.Audited = append(control.Audited, solve)
			a.Turns = []repairTurn{verified}
			continue
		}
		a.Turns = []repairTurn{{Reply: patch, Result: "refused: missing"}, {Reply: patch, Result: "failed build (rolled back)\noutput"}}
		reply := worker.solverReply(i, "", func(_ context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			if len(offered) != 1 || offered[0].Function.Name != "repair.patch" {
				t.Fatal("rollback after refusal did not trigger")
			}
			return verified, nil
		})
		turn := testcheck.Must(reply(t.Context(), tools, repairRequest{turn: 3}))(t)
		a.Turns = append(a.Turns, turn)
	}
	screen := adviceScreen{Target: 16, WorkLimit: scopedCardWall}
	s := searchPlan{screen: &screen}
	price := func() presenceExport {
		t.Helper()
		e := presenceExport{Reading: p, Receipt: testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t)}
		e.Audit = &solveAudit{Rule: auditRule, Reading: e.Receipt, Reviews: artifact.SHA256Hex(reviewsHeld), Solves: p.Screened}
		e.AuditReceipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, e.Audit))(t)
		e.Price = testcheck.Must(s.price(e, control))(t)
		return e
	}
	testcheck.NoError(t, screen.validate(p))
	e := price()
	if got := e.Price; !got.Qualifies || got.Recovered != 6 || got.Gained != 6 || got.Lost != 0 {
		t.Fatalf("wrong audited advice result %+v", got)
	}
	report := testcheck.Must(screen.score(run.name, e).transfer(p.Editor.instruction(protocol)))(t)
	if report.ScreenP != 0.03125 || report.JointLower <= 0 || report.JointUpper != report.ProjectedPower {
		t.Fatalf("wrong uncertainty or power %+v", report)
	}
	p.Attempts[40].Outcome = interrupted
	if price().Price.Qualifies {
		t.Fatal("accepted an interrupted pair")
	}
	p.Attempts[40].Outcome = "turn limit"
	p.Screened[6].Broke = []string{"protected"}
	if price().Price.Qualifies || p.strategyStop(21) != "lost protected repair" {
		t.Fatal("lost a protected repair")
	}
	p.Screened[6].Broke = nil
	p.Attempts[14].Turns = []repairTurn{verified}
	if got := price().Price; got.Recovered != 5 || got.Qualifies {
		t.Fatalf("credited an unexposed gain %+v", got)
	}
	p.Attempts[15].Turns = []repairTurn{verified}
	if p.strategyStop(39) != "" || p.strategyStop(40) == "" {
		t.Fatal("futility must stop exactly when six exposed gains become unreachable")
	}
}
