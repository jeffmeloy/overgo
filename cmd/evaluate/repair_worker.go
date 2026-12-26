package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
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
	"overgo/internal/strictjson"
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
	CachedTokens               int           `json:",omitempty"`
	Prefill                    time.Duration `json:",omitempty"`
	window                     []modelapi.ChatMessage
	Reply                      modelapi.ChatMessage
	Result                     string
	Streams                    []string
	Results                    []string `json:",omitempty"`
	Advice                     string   `json:",omitempty"`
}
type presenceAttempt struct {
	Base             string
	PredictedFailure string
	PredictedSolve   bool
	PredictedWall    time.Duration
	Undo             []string
	UndoStreams      []string
	Hints            []string `json:",omitempty"`
	UndoOutput       string   `json:",omitempty"`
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
		if m.Name == "repair.patch" {
			m.Description = "Apply an ordered array of exact replacements across assigned files. Each old must be unique in the current revision or empty for an empty file. The judge tests the complete batch once."
			schema = map[string]any{"type": "object", "required": []string{"edits"}, "properties": map[string]any{"edits": map[string]any{"type": "array", "minItems": 1, "items": schema}}}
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

// The longest verified coupled edit took 12,629 tokens. The next
// power of two leaves room for tool framing and a longer solution.
func (p presenceProtocol) inputLimit() int {
	return p.Context - min(p.Output, 1<<14)
}

// nativeRepairTurn uses the same plain greedy chat and stream decoder as
// the qualifying tool comparison. Trim whole excerpts in reverse rank.
func nativeRepairTurn(ctx context.Context, r *inference.Runner, tools []modelapi.ChatTool, q repairRequest, protocol presenceProtocol) (turn repairTurn, err error) {
	limit := protocol.inputLimit()
	for {
		messages := q.messages()
		prompt, err := r.FormatChatWithOptions(messages, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true})
		if err != nil {
			return turn, err
		}
		ids, err := r.TokenizeText(prompt, true, true)
		if err != nil {
			return turn, err
		}
		if len(ids) > limit {
			// On overflow reserve another edit-sized exchange. Filling the
			// new snapshot to the brim discards its prefix on the next read.
			// Always keep the latest exchange if it fits the hard limit.
			limit = max(protocol.inputLimit()/2, protocol.inputLimit()-(protocol.Context-protocol.inputLimit()))
			switch {
			case len(q.prior) != 0:
				q.prior = nil
			case len(q.pages) > 0:
				q.pages = q.pages[:len(q.pages)-1]
			case len(q.reads) > 0:
				q.reads = q.reads[:len(q.reads)-1]
			case len(q.history) > 1:
				q.history = q.history[len(q.history)/2:]
			case len(ids) <= protocol.inputLimit():
				limit = protocol.inputLimit()
			case len(q.last) > 0:
				// An oversized refused patch can itself fill the input.
				q.last = nil
			default:
				return turn, errors.New("repair input exceeds context")
			}
			continue
		}
		turn.PromptTokens = len(ids)
		turn.window = messages
		stream, err := r.NewChatOutputStreamForPrompt(prompt, ids, tools)
		if err != nil {
			return turn, err
		}
		opts := modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: min(protocol.Output, protocol.Context-len(ids)), CachePrompt: true, DeviceGreedy: true, PlainDecode: true, TokenEventDecoder: stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()}
		opts.OnPromptEvaluated = func(e modelapi.PromptEvaluation) {
			turn.CachedTokens, turn.Prefill = e.Cached, e.Duration
		}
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

// Preserve the original single-edit format for recorded turns. Each edit
// still goes through the path-scoped manual, in order, before any write.
func repairCalls(call modelapi.ChatToolFunction) ([]json.RawMessage, error) {
	raw := json.RawMessage(call.Arguments)
	if call.Name == "repair.patch" {
		var args map[string]json.RawMessage
		if err := strictjson.DecodeBytes(raw, &args); err != nil {
			return nil, err
		}
		if list, ok := args["edits"]; ok {
			var edits []json.RawMessage
			if len(args) != 1 || json.Unmarshal(list, &edits) != nil || len(edits) == 0 {
				return nil, errors.New("expected a nonempty edits array only")
			}
			return edits, nil
		}
	}
	return []json.RawMessage{raw}, nil
}

func (j repairJudge) grade(ctx context.Context, files, staged map[string]string, streams *[]string) (result, said string, err error) {
	var restore []func() error
	defer func() {
		if err == nil && !strings.HasPrefix(result, "failed build ") {
			maps.Copy(files, staged)
			return
		}
		for _, undo := range restore {
			err = errors.Join(err, undo())
		}
		result += " (rolled back)"
	}()
	for name, next := range staged {
		source, ok := files[name]
		if ok && source == next {
			continue
		}
		if !ok || !slices.Contains(j.task.Paths, name) {
			return "", "", errors.New("out-of-scope repair")
		}
		path := filepath.Join(j.tree, name)
		_, statErr := os.Stat(path)
		if errors.Is(statErr, os.ErrNotExist) {
			restore = append(restore, func() error { return os.Remove(path) })
		} else if statErr != nil {
			return "", "", statErr
		} else {
			restore = append(restore, func() error { return os.WriteFile(path, []byte(source), 0600) })
		}
		if err := os.WriteFile(path, []byte(next), 0600); err != nil {
			return "", "", err
		}
	}
	return j.verify(ctx, streams)
}

func (j repairJudge) verify(ctx context.Context, streams *[]string) (verdict, said string, err error) {
	for _, check := range j.task.Checks {
		failed, said, err := j.run(ctx, check, nil, streams)
		if err != nil {
			return "build or test failed", "", err
		}
		if failed != "" {
			return "failed " + failed, said, nil
		}
	}
	failed, said, err := j.run(ctx, j.task.Neighbor, nil, streams)
	if strings.HasPrefix(failed, "build ") {
		return "failed " + failed, said, err
	}
	if err != nil || failed != "" {
		return "protected neighbor failed", said, err
	}
	return "verified", "", nil
}

// verdict is the judge's own line of a result. Any output it showed follows on later lines.
func (t repairTurn) verdict() string {
	verdict, _, _ := strings.Cut(t.Result, "\n")
	return verdict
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
	var assertions []string
	a.UndoOutput = ""
	for _, check := range j.task.Checks {
		check = j.task.undoCheck(check)
		var assertion string
		name, said, err := j.run(ctx, check, &assertion, &a.UndoStreams)
		if err != nil || name == "" {
			return nil, errors.Join(err, fmt.Errorf("missing undo assertion for %s", check))
		}
		a.Undo = append(a.Undo, name)
		a.UndoOutput += said
		assertions = append(assertions, assertion)
	}
	a.Hints = repairHints(strings.Join(assertions, " "), j.task.Paths, files)
	return files, nil
}

// Historical receipts used two identical cycles as a stop condition.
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

const repeatNotice = "Already read, unchanged. Use the retained result, inspect different code or submit a patch."

func (t repairTurn) resultAt(i int) string {
	if len(t.Results) == len(t.Reply.ToolCalls) {
		return t.Results[i]
	}
	return t.Result
}

func stalled(turns []repairTurn) bool {
	last := turns[len(turns)-1]
	if len(last.Reply.ToolCalls) == 1 && last.Reply.ToolCalls[0].Function.Name == "repair.patch" {
		return repeatedInspection(turns)
	}
	// A new read, a mixed batch containing new information, or a revision
	// breaks the streak. Give the reader two chances to heed the warning.
	const repeats = 3
	if len(turns) < repeats {
		return false
	}
	for _, t := range turns[len(turns)-repeats:] {
		if len(t.Reply.ToolCalls) == 0 {
			return false
		}
		for i := range t.Reply.ToolCalls {
			if t.resultAt(i) != repeatNotice {
				return false
			}
		}
	}
	return true
}

func validRepairCalls(calls []modelapi.ChatToolCall) bool {
	if len(calls) <= 1 {
		return len(calls) == 1
	}
	for _, c := range calls {
		switch c.Function.Name {
		case "repair.file", "repair.symbol", "repair.check":
		default:
			return false
		}
	}
	return true
}

type repairReply func(context.Context, []modelapi.ChatTool, repairRequest) (repairTurn, error)

func (a *presenceAttempt) solve(ctx context.Context, j repairJudge, files map[string]string, store artifact.Repository, id agentloop.Identity, protocol presenceProtocol, tools []modelapi.ChatTool, reply repairReply) error {
	status, shown := "failed "+strings.Join(a.Undo, ", "), a.UndoOutput
	executor := agenttool.NewExecutor()
	staged := maps.Clone(files)
	var pageBytes int
	if err := agenttool.RegisterRepairBuiltins(executor, staged, func() string { return status + shown }, func() int { return pageBytes }); err != nil {
		return err
	}
	// One generation may contain many scoped inspections. Their number
	// is bounded by output tokens. Only generations consume turns.
	loop, err := agentloop.New(store, executor, id, protocol.Turns*protocol.Output)
	if err != nil {
		return err
	}
	session := &agentloop.Session{ID: "repair-" + a.Base}
	q := repairRequest{prompt: protocol.Prompt, failure: status, output: shown, paths: j.task.Paths, turns: protocol.Turns, inputBytes: protocol.inputLimit()}
	for _, path := range j.task.tests {
		if _, readable := files[path]; readable {
			q.tests = append(q.tests, path)
		}
	}
	if len(a.Hints) > 0 {
		q.failure += "\nTerms from the base failure also found in assigned source: " + strings.Join(a.Hints, ", ")
	}
	seen := map[modelapi.ChatToolFunction]string{}
	// The undo check already judged the starting tree. Compare the whole
	// proposed revision, since an edit may work after a companion change.
	tested := []map[string]string{maps.Clone(files)}
	patchOnly := false
	for i := range protocol.Turns {
		q.turn = i + 1
		q.pages = q.excerpts(files)
		q.instruction = patchInstruction
		if i > 0 && len(q.last) == 0 {
			q.instruction = "The last response was invalid. Call only inspection tools together or repair.patch alone. " + q.instruction
		}
		offered := tools
		if patchOnly {
			q.prior = nil
			q.instruction = "Repeated reads have returned no new information. Propose the smallest supported fix now using repair.patch alone, or stop if you have no fix. To propose a fix, " + patchFormat
			offered = slices.DeleteFunc(slices.Clone(tools), func(t modelapi.ChatTool) bool { return t.Function.Name != "repair.patch" })
		}
		turn, err := reply(ctx, offered, q)
		// Retain the actual fitted window only for the next turn, never in
		// the receipt. Scripted readers consume the untrimmed messages.
		if turn.window == nil {
			turn.window = q.messages()
		}
		q.prior, turn.window = turn.window, nil
		// Move the previous inspection into source memory even if the
		// new response is invalid. Keep tool-call IDs paired in the transcript.
		for i := 1; i < len(q.last); i++ {
			msg := q.last[i]
			if (msg.Name == "repair.file" || msg.Name == "repair.symbol") && msg.Content != repeatNotice && !strings.HasPrefix(msg.Content, "refused:") {
				header := q.last[0].ToolCalls[i-1].Function
				q.reads = append([]string{header.Name + " " + header.Arguments + "\n" + msg.Content}, q.reads...)
			}
		}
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
		case patchOnly && (turn.Result != "" || len(turn.Reply.ToolCalls) != 1 || turn.Reply.ToolCalls[0].Function.Name != "repair.patch"):
			a.Outcome = "no progress"
			return nil
		case turn.Result != "" || !validRepairCalls(turn.Reply.ToolCalls):
			// Charge even invalid generations. Never execute or replay them.
			if last.Result == "" {
				last.Result = "no single tool call"
			}
			if q.turn == q.turns {
				a.Outcome = last.Result
				return nil
			}
			q.last, q.prior = nil, nil
			continue
		}
		calls := turn.Reply.ToolCalls
		q.last = []modelapi.ChatMessage{turn.Reply}
		// Divide half the input window across this batch. The tokenizer
		// trims lower-ranked excerpts before evicting explicit reads.
		pageBytes = max(min(repairContext, q.inputBytes), q.inputBytes/(2*len(calls)))
		maps.Copy(staged, files)
		for _, call := range calls {
			last.Result = ""
			edits, proposalErr := repairCalls(call.Function)
			var value json.RawMessage
			// What the judge showed follows its verdict, after the summary is kept.
			var said string
			focus := q
			for _, raw := range edits {
				value, proposalErr = loop.Propose(ctx, session, call.Function.Name, raw)
				if proposalErr != nil {
					break
				}
				part := call.Function
				part.Arguments = string(raw)
				if err := focus.focus(part, staged); err != nil {
					return err
				}
				if part.Name == "repair.patch" {
					var edit struct{ Path, Old, New string }
					if err := json.Unmarshal(value, &edit); err != nil {
						return err
					}
					if slices.Contains(q.tests, edit.Path) {
						proposalErr = errors.New("tests are read-only, repair the production code")
						break
					}
					staged[edit.Path] = strings.Replace(staged[edit.Path], edit.Old, edit.New, 1)
				}
			}
			if proposalErr == nil && call.Function.Name == "repair.patch" {
				if slices.ContainsFunc(tested, func(prev map[string]string) bool { return maps.Equal(prev, staged) }) {
					proposalErr = errors.New("already tested this revision and it failed. Source unchanged. Try a different fix")
				} else {
					tested = append(tested, maps.Clone(staged))
				}
			}
			if proposalErr == nil {
				q = focus
			}
			switch {
			case proposalErr != nil:
				last.Result = "refused: " + proposalErr.Error()
			case call.Function.Name == "repair.patch":
				last.Result, said, err = j.grade(ctx, files, staged, &last.Streams)
				if !strings.HasSuffix(last.Result, " (rolled back)") {
					status, shown, q.output = last.Result, said, said
					clear(seen)
					q.reads, q.prior = nil, nil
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
				if prev, ok := seen[call.Function]; ok && prev == last.Result {
					// A repeated page may have fallen outside the native token
					// window. Bring its contents back beside the warning.
					page := call.Function.Name + " " + call.Function.Arguments + "\n" + prev
					if n := slices.Index(q.reads, page); n > 0 {
						copy(q.reads[1:n+1], q.reads[:n])
						q.reads[0] = page
					}
					last.Result = repeatNotice
				} else {
					seen[call.Function] = last.Result
				}
			}
			if errors.Is(ctx.Err(), context.Canceled) {
				return ctx.Err()
			}
			if ctx.Err() != nil {
				a.Outcome = "wall limit"
				return nil
			}
			summary := call.Function.Name
			if summary != "repair.check" {
				summary += fmt.Sprintf(" %.120s", call.Function.Arguments)
			}
			if call.Function.Name == "repair.patch" || strings.HasPrefix(last.Result, "refused:") {
				summary += fmt.Sprintf(" -> %.100s", last.Result)
			}
			q.history = append(q.history, summary)
			last.Result += said
			q.last = append(q.last, modelapi.ChatMessage{Role: modelapi.ChatRoleTool, Name: call.Function.Name, ToolCallID: call.ID, Content: last.Result})
			if len(calls) > 1 {
				last.Results = append(last.Results, last.Result)
			}
		}
		if patchOnly && len(last.Streams) == 0 {
			a.Outcome = "no progress"
			return nil
		}
		patchOnly = false
		if stalled(a.Turns) && !(protocol.Rule == interventionRule && a.allowAdvice(protocol.Turns)) {
			if q.turn < q.turns && calls[0].Function.Name != "repair.patch" && !slices.ContainsFunc(a.Turns, func(t repairTurn) bool { return len(t.Streams) != 0 }) {
				patchOnly = true
				continue
			}
			a.Outcome = "no progress"
			return nil
		}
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
