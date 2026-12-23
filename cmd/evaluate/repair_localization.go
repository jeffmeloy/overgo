package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/modelapi"
)

// Score only explicit tool reads and materialized patches. Assigned paths
// and automatic excerpts do not show what the worker chose to inspect.
// Keep the reference entirely outside generation and the stored trial.
func (s *repairScore) localize(ctx context.Context, c presenceCase, a presenceAttempt) error {
	if !gitauthority.ValidObjectID(c.solution) {
		return errors.New("missing independent repair commit")
	}
	var actions []repairTurn
	for _, turn := range a.Turns {
		if len(turn.Reply.ToolCalls) == 1 {
			actions = append(actions, turn)
		} else if len(turn.Results) == len(turn.Reply.ToolCalls) && validRepairCalls(turn.Reply.ToolCalls) {
			for i, call := range turn.Reply.ToolCalls {
				actions = append(actions, repairTurn{Reply: modelapi.ChatMessage{ToolCalls: []modelapi.ChatToolCall{call}}, Result: turn.Results[i]})
			}
		}
	}
	for _, path := range c.Paths {
		source, _, err := gitauthority.Blob(ctx, ".", c.Base+":"+path)
		if err != nil {
			return err
		}
		text := string(source)
		changed, err := repairLines(ctx, c, path, strings.Count(text, "\n")+1)
		if err != nil {
			return err
		}
		for _, turn := range actions {
			if strings.HasPrefix(turn.Result, "refused:") {
				continue
			}
			call := turn.Reply.ToolCalls[0].Function
			if call.Name == "repair.patch" && len(turn.Streams) == 0 {
				continue
			}
			edits, err := repairCalls(call)
			if err != nil {
				return fmt.Errorf("replay admitted %s: %w", call.Name, err)
			}
			original, marksBefore := text, changed
			rollback := strings.HasSuffix(turn.verdict(), " (rolled back)")
			if rollback {
				changed = slices.Clone(changed)
			}
			for _, raw := range edits {
				var q struct{ Path, Old, New string }
				if err := json.Unmarshal(raw, &q); err != nil {
					return err
				}
				if q.Path != path {
					continue
				}
				switch call.Name {
				case "repair.file", "repair.symbol":
					for row := range strings.Lines(turn.Result) {
						number, _, ok := strings.Cut(row, " ")
						n, err := strconv.Atoi(number)
						if err != nil || !ok || n < 1 || n > len(changed) {
							continue
						}
						s.ReadFile = true
						s.ReadLine = s.ReadLine || changed[n-1]
					}
				case "repair.patch":
					before, after, ok := strings.Cut(text, q.Old)
					if !ok {
						return fmt.Errorf("cannot replay patch to %s", path)
					}
					first := strings.Count(before, "\n")
					last := first + strings.Count(q.Old, "\n") + 1
					end := last
					if strings.HasSuffix(q.Old, "\n") {
						end--
					}
					hit := slices.Contains(changed[first:end], true)
					s.EditedFile = true
					s.EditedLine = s.EditedLine || hit

					// Preserve alignment for later reads after multiline edits.
					text = before + q.New + after
					marks := slices.Repeat([]bool{hit}, 1+strings.Count(q.New, "\n"))
					if end != last {
						marks[len(marks)-1] = changed[last-1] || hit && !strings.HasSuffix(q.New, "\n")
					}
					changed = slices.Replace(changed, first, last, marks...)
				}
			}
			if rollback {
				text, changed = original, marksBefore
			}
		}
	}
	return nil
}

// Use the old side of zero-context Git hunks. An insertion is anchored
// at the following line, including the empty line at EOF.
func repairLines(ctx context.Context, c presenceCase, path string, count int) ([]bool, error) {
	raw, err := gitauthority.Query(ctx, ".", "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--unified=0", c.Base, c.solution, "--", path)
	if err != nil {
		return nil, err
	}
	hits := make([]bool, count)
	for row := range strings.Lines(string(raw)) {
		header, ok := strings.CutPrefix(row, "@@ -")
		if !ok {
			continue
		}
		span, _, _ := strings.Cut(header, " ")
		left, right, multiple := strings.Cut(span, ",")
		start, err := strconv.Atoi(left)
		if err != nil {
			return nil, err
		}
		size := 1
		if multiple {
			size, err = strconv.Atoi(right)
			if err != nil {
				return nil, err
			}
		}
		if size == 0 {
			start = min(start+1, count)
			size = 1
		}
		if start < 1 || size < 1 || start-1+size > count {
			return nil, fmt.Errorf("invalid repair hunk %s in %s", span, path)
		}
		for i := range size {
			hits[start-1+i] = true
		}
	}
	return hits, nil
}
