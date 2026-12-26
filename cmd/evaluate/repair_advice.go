package main

import (
	"context"
	_ "embed"
	"errors"
	"slices"
	"strings"

	"overgo/internal/modelapi"
)

const interventionRule = strategyRule + "; scoped search until a repair.file repeat from an earlier turn since the last patch attempt, or two consecutive refused or rolled-back patches; on the next turn only, offer repair.patch with the frozen instruction, then resume search even after refusal; require six audited gains after intervention and no loss on all 35 nonhistory pairs within scoped card and work limits"

const interventionPrompt = "After a repeated file inspection or consecutive rejected patches the worker will have one turn with only repair.patch. Tell it to submit the smallest exact replacement justified by the failing assertion and current source. "

// Bind the executable trigger, tool restriction and prompt to this arm alone.
//
//go:embed repair_advice.go
var interventionPolicy string

// Return the one-based turn due advice, possibly beyond the attempt. The
// worker's repeat cache survives a refusal, but this observation resets on
// every patch attempt. Calls in one batch cannot corroborate each other.
func (a presenceAttempt) adviceTurn() int {
	seen := map[string]int{}
	rejected := false
	for i, turn := range a.Turns {
		calls := turn.Reply.ToolCalls
		if len(calls) == 1 && calls[0].Function.Name == "repair.patch" {
			clear(seen)
			verdict := turn.verdict()
			failed := strings.HasPrefix(verdict, "refused:") || strings.HasSuffix(verdict, " (rolled back)")
			if rejected && failed {
				return i + 2
			}
			rejected = failed
			continue
		}
		rejected = false
		if !validRepairCalls(calls) || len(calls) > 1 && len(turn.Results) != len(calls) {
			continue
		}
		for j, c := range calls {
			if c.Function.Name != "repair.file" {
				continue
			}
			args := c.Function.Arguments
			if prev, ok := seen[args]; ok && prev < i && turn.resultAt(j) == repeatNotice {
				return i + 2
			}
			seen[args] = i
		}
	}
	return 0
}

// Give the advised generation and the following ordinary generation their
// full turn budgets even when identical refusals would end scoped search.
func (a presenceAttempt) allowAdvice(turns int) bool {
	due := a.adviceTurn()
	return due != 0 && due <= turns && (due == len(a.Turns)+1 || due == len(a.Turns))
}

func (a presenceAttempt) advised() bool {
	due := a.adviceTurn()
	return due > 0 && due <= len(a.Turns) && a.Turns[due-1].Advice != ""
}

func (a presenceAttempt) checkAdviceTurn(instruction string) error {
	due := a.adviceTurn()
	for i, t := range a.Turns {
		if i+1 != due {
			if t.Advice != "" {
				return errors.New("unscheduled repair advice")
			}
			continue
		}
		if instruction == "" || t.Advice != instruction {
			return errors.New("missing or changed repair advice")
		}
		calls := t.Reply.ToolCalls
		if (len(calls) != 1 || calls[0].Function.Name != "repair.patch") && (t.Result != "malformed tool call" || len(t.Streams) != 0) {
			return errors.New("non-patch tool executed on advice turn")
		}
	}
	return nil
}

func (p presenceReading) solverReply(i int, text string, reply repairReply) repairReply {
	rule := p.Protocol.Rule
	if rule == fixedRule {
		text = fixedAdvice
	}
	if editorRule(rule) {
		text = p.Editor.instruction(p.Protocol)
	}
	switch rule {
	case recoveryRule:
		return recoveryReply(reply, text)
	case interventionRule:
		return func(ctx context.Context, tools []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			if p.Attempts[i].adviceTurn() != q.turn {
				return reply(ctx, tools, q)
			}
			at := slices.IndexFunc(tools, func(t modelapi.ChatTool) bool { return t.Function.Name == "repair.patch" })
			if at < 0 || text == "" {
				return repairTurn{}, errors.New("missing patch tool or frozen advice")
			}
			// Rebuild from current source so the instruction survives overflow.
			// Discard this window afterwards, even if the patch was refused.
			q.prior = nil
			q.instruction = text + " To submit the fix, " + patchFormat
			turn, err := reply(ctx, tools[at:at+1], q)
			turn.Advice, turn.window = text, []modelapi.ChatMessage{}
			if len(turn.Reply.ToolCalls) != 1 || turn.Reply.ToolCalls[0].Function.Name != "repair.patch" {
				turn.Result = "malformed tool call"
			}
			return turn, err
		}
	default:
		return cited(reply, text)
	}
}
