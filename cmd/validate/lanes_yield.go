package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
)

// runnerYield is the yield of a run a runner starts to the commit its due file names (lanes-first/yield): the run's own
// commit, the due file, and the reading of the run's own commit. A yield loses nothing: each test the run ran kept its
// result as it ended, and the run at the newer commit takes what has none current (lanes-record).
type runnerYield struct {
	own, due string
	headErr  error
}

// yieldTo is the yield of a run at root to the commit the due file at due names.
func yieldTo(ctx context.Context, root, due string) runnerYield {
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	return runnerYield{own: strings.TrimSpace(string(head)), due: due, headErr: err}
}

// yields is the commit the due file names, where it is another than the run's own, which the runner names due as a
// newer close lands: none while no due file is written, and why where the run's own commit or the file cannot be read,
// the file being written whole (jsonfile.Write).
func (y runnerYield) yields() (string, bool, error) {
	if y.headErr != nil {
		return "", false, fmt.Errorf("the run's own commit: %w", y.headErr)
	}
	var named struct {
		Commit string `json:"commit"`
	}
	err := jsonfile.Decode(y.due, &named)
	if errors.Is(err, fs.ErrNotExist) {
		return "", false, nil
	}
	if err != nil {
		return "", false, fmt.Errorf("the commit due: %w", err)
	}
	if y.own == "" || named.Commit == "" || named.Commit == y.own {
		return "", false, nil
	}
	return named.Commit, true, nil
}

// lanesYield is the yield of the run a runner started, which names its due file in plan.LanesDueEnvironment
// (yieldTo); a run no runner started runs to its end, given none.
func lanesYield(ctx context.Context, root string) func() (string, bool, error) {
	due := os.Getenv(plan.LanesDueEnvironment)
	if due == "" {
		return nil
	}
	return yieldTo(ctx, root, due).yields
}

// newerDue returns the superseding commit, if this run was started by the runner and another commit is due, and why
// whether one is cannot be read.
func (plan Plan) newerDue() (string, error) {
	if plan.Yields == nil {
		return "", nil
	}
	to, due, err := plan.Yields()
	if err != nil {
		return "", fmt.Errorf("validate -run: whether a newer commit is due: %w", err)
	}
	if due {
		return to, nil
	}
	return "", nil
}

// beforePlanning ends a stale run before it reads reach or plans another lane. It has no results to write yet.
func (plan Plan) beforePlanning() error {
	to, err := plan.newerDue()
	if err != nil {
		return err
	}
	if to != "" {
		return fmt.Errorf("validate -run: %w: %w %.12s", processcontrol.ErrIncompleteRun, errYielded, to)
	}
	return nil
}
