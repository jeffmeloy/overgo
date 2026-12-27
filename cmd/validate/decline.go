package main

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/discovery"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/scorecard"
)

// declineLines adds diagnostics to a publication without changing what the
// loop files. Only the commands that took fresh serving readings are bound.
func declineLines(ctx context.Context, root, storeRoot string, store *overgodb.Store, history scorecard.History) []string {
	declines := history.ServingDeclines()
	if len(declines) == 0 {
		return nil
	}
	var lines []string
	memo := discovery.LoadMemo(ctx, store)
	var registered []ModelValidation
	readErr := memo.Unread()
	if readErr == nil {
		registered, readErr = registeredOver(ctx, store, memo)
	}
	code := runReach(ctx, root)
	for _, answer := range declines {
		cells := takenBy(registered, answer)
		why := "cause unknown (no unique command for this request)"
		if readErr != nil {
			why = "cause unknown (" + readErr.Error() + ")"
		} else if len(cells) == 1 && captured(cells[0]) && cells[0].Recipe == answer.Cell.Contract.Scope {
			if err := bindOver(ctx, root, store, cells, memo); err != nil {
				why = "cause unknown (" + err.Error() + ")"
			} else {
				why = explainDecline(history, answer, cells[0], storeRoot, code)
			}
		}
		lines = append(lines, fmt.Sprintf("- %s %s %s (%s): %s", answer.Row.Name, answer.Row.Task, answer.Column, answer.Cell.Contract.Metric, why))
	}
	return lines
}

// explainDecline binds the same command and non-code inputs as captureCell.
func explainDecline(history scorecard.History, answer scorecard.Answer, cell ModelValidation, store string, read func() (*codeReach, error)) string {
	args, command, err := boundCommand(cell, store)
	if err != nil {
		return "cause unknown (" + err.Error() + ")"
	}
	return history.ExplainDecline(answer, cellKey(cell), command, func(good, bad string) ([]string, bool, error) {
		code, err := read()
		if err != nil {
			return nil, false, err
		}
		cells, err := code.cellReaches()
		if err != nil {
			return nil, false, err
		}
		reaches := cells[cellIdentity(cell)]
		current, _ := history.Newest()
		if len(reaches) != 2 || reaches[0].Commit != good || reaches[1].Commit != bad ||
			reaches[0].Machine != current.MachineIdentity || reaches[0].Build != strings.Join(commandBuild(args), " ") {
			return nil, false, errors.New("no coverage pair for these revisions")
		}
		inputs, err := reachInputs(code.root, cell, args, command, map[string]string{})
		if err != nil {
			return nil, false, err
		}
		if !matchingCaptures(reaches[0], reaches[1]) || reaches[0].Inputs != inputs {
			return nil, false, errors.New("incomplete or unmatched coverage")
		}
		return reachedCommits(code.ctx, code.root, reaches[0], reaches[1])
	})
}

// reachedCommits follows first parents, checking each individual edit against
// both observed executions. Intermediate commits have no measured verdict.
// Keep parsed trees for only one edit, even across a long measurement gap.
func reachedCommits(ctx context.Context, root string, before, after plan.TestReach) ([]string, bool, error) {
	if !gitauthority.ValidObjectID(before.Commit) || !gitauthority.ValidObjectID(after.Commit) || before.Commit == after.Commit {
		return nil, false, errors.New("no distinct measured revisions")
	}
	list, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", "--parents", "--reverse", before.Commit+".."+after.Commit)
	if err != nil {
		return nil, false, err
	}
	parent := before.Commit
	var hits []string
	isolated := false
	for line := range strings.Lines(string(list)) {
		ids := strings.Fields(line)
		if len(ids) < 2 || ids[1] != parent {
			return nil, false, errors.New("measurements are not on one first-parent line")
		}
		isolated = len(ids) == 2 && parent == before.Commit && ids[0] == after.Commit
		holds := landing.ExecutionHolds(ctx, root)
		for _, capture := range []plan.TestReach{before, after} {
			unchanged, _, err := holds(ids[0], parent, capture)
			if err != nil {
				return nil, false, err
			}
			if !unchanged {
				hits = append(hits, ids[0])
				break
			}
		}
		parent = ids[0]
	}
	if parent != after.Commit {
		return nil, false, errors.New("measured range is incomplete")
	}
	return hits, isolated, nil
}
