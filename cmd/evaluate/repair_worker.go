package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/verifycmd"
)

// The historical tuning screen was bound to eight calls (two read, locate, patch,
// check cycles) and one baseline context of generated tokens per task.
// Three minutes caps the complete worker panel at 36 card minutes.
const (
	repairTurns   = 8
	repairContext = 4096
	repairOutput  = repairContext / repairTurns
	repairPrompt  = "Repair the failing regression. Use repair.check to identify the failing test, then inspect the assigned production files. Use repair.patch for a minimal real fix, omitting displayed line numbers. Each patch is applied cumulatively and tested. Never disable tests or checks. Call one tool at a time."
	searchPrompt  = `Repair the regression. Call one tool per turn. On turn 1 call repair.check. The failing test name describes the required behavior. Tests are hidden. Search for short production identifiers, never test names. Read relevant code and call repair.patch with a unique exact substring, omitting displayed line numbers. Each patch is applied cumulatively and tested. Never disable tests or checks.
Edit only these production files.
%s
%s
Turn %d of %d. Submit a fix by turn 7. On turns 7 and 8 call only repair.patch, revising any unsuccessful edit.`
)

type repairTurn struct {
	PromptTokens, OutputTokens int
	Generation                 time.Duration
	Reply                      modelapi.ChatMessage
	Result                     string
	Streams                    []string
}
type presenceAttempt struct {
	Base             string
	PredictedFailure string
	PredictedSolve   bool
	PredictedWall    time.Duration
	Undo             []string
	UndoStreams      []string
	PositiveStreams  []string `json:",omitempty"`
	Turns            []repairTurn
	Outcome          string
	CPU, Wall        time.Duration
}

func repairTools(manuals []agenttool.Manual) ([]modelapi.ChatTool, error) {
	var tools []modelapi.ChatTool
	for _, m := range manuals {
		props := map[string]any{}
		var required []string
		for _, field := range m.Arguments {
			props[field.Name] = map[string]string{"type": string(field.Kind)}
			if field.Required {
				required = append(required, field.Name)
			}
		}
		schema := map[string]any{"type": "object", "properties": props}
		if len(required) > 0 {
			schema["required"] = required
		}
		data, err := json.Marshal(schema)
		if err != nil {
			return nil, err
		}
		tool, err := modelapi.FunctionTool(m.Name, m.Description, data)
		if err != nil {
			return nil, err
		}
		tools = append(tools, tool)
	}
	return tools, nil
}

// nativeRepairTurn uses the same plain greedy chat and stream decoder as
// the qualifying tool comparison. Trim whole excerpts in reverse rank.
func nativeRepairTurn(ctx context.Context, r *inference.Runner, tools []modelapi.ChatTool, q repairRequest, protocol presenceProtocol) (turn repairTurn, err error) {
	for {
		prompt, err := r.FormatChatWithOptions(q.messages(), modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true})
		if err != nil {
			return turn, err
		}
		ids, err := r.TokenizeText(prompt, true, true)
		if err != nil {
			return turn, err
		}
		if len(ids)+protocol.Output > protocol.Context {
			if len(q.pages) == 0 {
				return turn, errors.New("repair input exceeds context")
			}
			q.pages = q.pages[:len(q.pages)-1]
			continue
		}
		turn.PromptTokens = len(ids)
		stream, err := r.NewChatOutputStreamForPrompt(prompt, ids, tools)
		if err != nil {
			return turn, err
		}
		opts := modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: protocol.Output, DeviceGreedy: true, PlainDecode: true, TokenEventDecoder: stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()}
		var malformed error
		opts.OnToken = func(e modelapi.TokenEvent) error { _, malformed = stream.Accept(e.Piece); return malformed }
		started := time.Now()
		tokens, _, err := r.Generate(ctx, prompt, opts)
		turn.Generation = time.Since(started)
		turn.OutputTokens = max(0, len(tokens)-len(ids))
		if err != nil && !errors.Is(err, malformed) {
			return turn, err
		}
		if malformed == nil {
			turn.Reply, malformed = stream.Finish()
		}
		if malformed != nil {
			turn.Result = "malformed tool call"
		}
		return turn, nil
	}
}

func (j repairJudge) grade(ctx context.Context, files map[string]string, proposal json.RawMessage, streams *[]string) (string, error) {
	var p struct{ Path, Old, New string }
	if err := json.Unmarshal(proposal, &p); err != nil {
		return "", err
	}
	source, ok := files[p.Path]
	if !ok || !slices.Contains(j.task.Paths, p.Path) {
		return "", errors.New("out-of-scope repair")
	}
	path := filepath.Join(j.tree, p.Path)
	wasMissing := false
	if source == "" {
		_, err := os.Stat(path)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
		wasMissing = errors.Is(err, os.ErrNotExist)
	}
	next := strings.Replace(source, p.Old, p.New, 1)
	if err := os.WriteFile(path, []byte(next), 0600); err != nil {
		return "", err
	}
	result, err := j.verify(ctx, streams)
	if err == nil && !strings.HasPrefix(result, "failed build ") {
		files[p.Path] = next
		return result, nil
	}
	// Never show compiler output from the hidden checks. A patch
	// which could not be tested must not poison later revisions.
	var restore error
	if wasMissing {
		restore = os.Remove(path)
	} else {
		restore = os.WriteFile(path, []byte(source), 0600)
	}
	return result + " (rolled back)", errors.Join(err, restore)
}

func (j repairJudge) verify(ctx context.Context, streams *[]string) (string, error) {
	for _, check := range j.task.Checks {
		failed, err := j.run(ctx, check, false, streams)
		if err != nil {
			return "build or test failed", err
		}
		if failed != "" {
			return "failed " + failed, nil
		}
	}
	failed, err := j.run(ctx, j.task.Neighbor, false, streams)
	if strings.HasPrefix(failed, "build ") {
		return "failed " + failed, err
	}
	if err != nil || failed != "" {
		return "protected neighbor failed", err
	}
	return "verified", nil
}

func (a *presenceAttempt) prepare(ctx context.Context, j repairJudge, root string, wall time.Duration) (map[string]string, error) {
	// The null forecast uses the first declared assertion and no repair
	// within budget. Freeze before seeing even the base run.
	parsed, err := verifycmd.ParseVerify(j.task.Checks[0])
	if err != nil {
		return nil, err
	}
	a.Base, a.PredictedFailure, a.PredictedWall = j.task.Base, parsed.Segments[0].Target.Names[0], wall
	files, err := j.checkout(ctx, root)
	if err != nil {
		return nil, err
	}
	for _, check := range j.task.Checks {
		check = j.task.undoCheck(check)
		name, err := j.run(ctx, check, true, &a.UndoStreams)
		if err != nil || name == "" {
			return nil, errors.Join(err, fmt.Errorf("missing undo assertion for %s", check))
		}
		a.Undo = append(a.Undo, name)
	}
	return files, nil
}

// Stop on two identical cycles of tool calls and answers without an
// intervening revision. Tool IDs and durations change on every request.
func repeatedInspection(turns []repairTurn) bool {
	same := func(a, b repairTurn) bool {
		return len(a.Streams) == 0 && len(b.Streams) == 0 &&
			len(a.Reply.ToolCalls) == 1 && len(b.Reply.ToolCalls) == 1 &&
			a.Reply.ToolCalls[0].Function == b.Reply.ToolCalls[0].Function && a.Result == b.Result
	}
	for n := 1; 2*n <= len(turns); n++ {
		at := len(turns) - n
		if slices.EqualFunc(turns[at-n:at], turns[at:], same) {
			return true
		}
	}
	return false
}

type repairReply func(context.Context, []modelapi.ChatTool, repairRequest) (repairTurn, error)

func (a *presenceAttempt) solve(ctx context.Context, j repairJudge, files map[string]string, store artifact.Repository, id agentloop.Identity, protocol presenceProtocol, tools []modelapi.ChatTool, reply repairReply) error {
	status := "failed " + strings.Join(a.Undo, ", ")
	executor := agenttool.NewExecutor()
	if err := agenttool.RegisterRepairBuiltins(executor, files, func() string { return status }); err != nil {
		return err
	}
	loop, err := agentloop.New(store, executor, id, protocol.Turns)
	if err != nil {
		return err
	}
	session := &agentloop.Session{ID: "repair-" + a.Base}
	q := repairRequest{prompt: protocol.Prompt, failure: status, paths: j.task.Paths, turns: protocol.Turns, inputBytes: protocol.Context - protocol.Output}
	for i := range protocol.Turns {
		q.turn = i + 1
		q.pages = q.excerpts(files)
		q.instruction = patchInstruction
		if i > 0 && len(q.last) == 0 {
			q.instruction = "The last response was invalid. Use a single native tool call with no prose. " + q.instruction
		}
		turn, err := reply(ctx, tools, q)
		a.Turns = append(a.Turns, turn)
		last := &a.Turns[len(a.Turns)-1]
		switch {
		case errors.Is(ctx.Err(), context.Canceled):
			return ctx.Err()
		case ctx.Err() != nil:
			a.Outcome = "wall limit"
			return nil
		case err != nil:
			return err
		case turn.Result != "" || len(turn.Reply.ToolCalls) != 1:
			// Charge even invalid generations. Never execute or replay them.
			if last.Result == "" {
				last.Result = "no single tool call"
			}
			if q.turn == q.turns {
				a.Outcome = last.Result
				return nil
			}
			q.last = nil
			continue
		}
		call := turn.Reply.ToolCalls[0]
		value, err := loop.Propose(ctx, session, call.Function.Name, json.RawMessage(call.Function.Arguments))
		if err == nil {
			if err := q.focus(call.Function, files); err != nil {
				return err
			}
		}
		switch {
		case err != nil:
			last.Result = "refused: " + err.Error()
		case call.Function.Name == "repair.patch":
			last.Result, err = j.grade(ctx, files, value, &last.Streams)
			if !strings.HasSuffix(last.Result, " (rolled back)") {
				status = last.Result
			}
			if err != nil && !errors.Is(err, ctx.Err()) {
				return err
			}
			// A later assertion can fail after this one is fixed. Release the
			// edit location so its page does not outrank the new failure.
			// Build errors and protected checks reveal no new repair target.
			if strings.HasPrefix(status, "failed Test") && status != q.failure {
				q.failure, q.path, q.line = status, "", 0
			}
			if status == "verified" {
				a.Outcome = status
				return nil
			}
		default:
			if err := json.Unmarshal(value, &last.Result); err != nil {
				return err
			}
		}
		if errors.Is(ctx.Err(), context.Canceled) {
			return ctx.Err()
		}
		if ctx.Err() != nil {
			a.Outcome = "wall limit"
			return nil
		}
		if repeatedInspection(a.Turns) {
			a.Outcome = "no progress"
			return nil
		}
		// Keep only the latest tool output verbatim. A short action log
		// survives invalid turns and cannot reintroduce old source pages.
		summary := call.Function.Name
		if summary != "repair.check" {
			summary += fmt.Sprintf(" %.120s", call.Function.Arguments)
		}
		if call.Function.Name == "repair.patch" || strings.HasPrefix(last.Result, "refused:") {
			summary += fmt.Sprintf(" -> %.100s", last.Result)
		}
		q.history = append(q.history, summary)
		q.last = []modelapi.ChatMessage{turn.Reply, {Role: modelapi.ChatRoleTool, Name: call.Function.Name, ToolCallID: call.ID, Content: last.Result}}
	}
	a.Outcome = "turn limit"
	return nil
}

func (a *presenceAttempt) charge(run func() error) error {
	started := time.Now()
	cpu, err := processmeasure.ReadTreeCPU()
	if err != nil {
		return err
	}
	err = run()
	end, readErr := processmeasure.ReadTreeCPU()
	a.Wall += time.Since(started)
	a.CPU += end - cpu
	return errors.Join(err, readErr)
}
