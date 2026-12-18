package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strings"
	"sync"

	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/lanerunner"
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

// lanesYield watches the runner's due file across both ordinary and pinned sweeps.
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

// beforePlanning ends a run before it reads reach or plans another lane where a newer commit is due whose changes since
// the run's own commit cannot be read (dueReach): no test is planned yet, so none can be told unreached, and one whose
// changes can be read is judged test by test as the run comes to each (SQA-824: a run that yielded here to every newer
// close ran no test in 11 of 62 runs). It has no results to write yet.
func (plan Plan) beforePlanning(reach *dueReach) error {
	to, err := plan.newerDue()
	if err != nil || to == "" {
		return err
	}
	if yields, why := reach.yieldsBefore(to, "", nil); yields {
		return fmt.Errorf("validate -run: %w: %w %.12s: %s", processcontrol.ErrIncompleteRun, errYielded, to, why)
	}
	return nil
}

// dueReach is what each newer commit due reaches of the tests of a run at its own commit (landing.DueReaches), read once
// a due commit across the run's planning, its tests and its turns of the card and the machine, the reach its tests'
// last runs kept loaded once with the run's own (keep). A run yields only before a test the commit reaches, or where what
// the commit changed cannot be read; it runs on through the rest, whose passes the run at the newer commit keeps as
// current (SQA-824: 62 of 67 runs yielded to every newer close, 11 before their first test).
type dueReach struct {
	mu      sync.Mutex
	pinned  func(string) (bool, error)
	read    func() (func(due string) (func(lane, pkg, key string) bool, error), error)
	known   map[string]plan.TestReach
	running map[string]bool
}

// dueReachKey is the key a run's context keeps its dueReach under, so the planning before the run and the run read each
// due commit once.
type dueReachKey struct{}

// dueReachOf is the dueReach ctx keeps, or one of the checkout at root, its own commit read when a commit is first due.
func dueReachOf(ctx context.Context, root string) *dueReach {
	if reach, kept := ctx.Value(dueReachKey{}).(*dueReach); kept {
		return reach
	}
	reach := &dueReach{running: map[string]bool{}}
	if os.Getenv(plan.LanesDueEnvironment) != "" && os.Getenv(plan.LanesPinnedEnvironment) == "true" {
		code := commandReach(ctx, root)
		runner := sync.OnceValues(func() (func(string) bool, error) { return lanerunner.Changed(ctx, root) })
		reach.pinned = func(due string) (bool, error) {
			changed, err := code.changed(due)
			if err != nil || len(changed) == 0 {
				return false, err
			}
			moves, err := runner()
			return err == nil && slices.ContainsFunc(changed, moves), err
		}
		return reach
	}
	reach.read = sync.OnceValues(func() (func(due string) (func(lane, pkg, key string) bool, error), error) {
		head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
		if err != nil {
			return nil, fmt.Errorf("the run's own commit: %w", err)
		}
		return landing.DueReaches(ctx, root, strings.TrimSpace(string(head)), func() map[string]plan.TestReach { return reach.known }), nil
	})
	return reach
}

// keep keeps the reach the run's tests' last runs kept, which judges what a commit due reaches of each.
func (reach *dueReach) keep(known map[string]plan.TestReach) {
	reach.mu.Lock()
	defer reach.mu.Unlock()
	reach.known = known
}

// yieldsBefore says whether a run yields to the commit due before the step of lane, and why: where due reaches the step's
// test, or where what due changed since the run's own commit cannot be read; asked before any step (step nil), only
// where the changes cannot be read. A pinned sweep checks the runner's
// own build instead, including its transitive imports, before any work.
func (reach *dueReach) yieldsBefore(due, lane string, step *laneStep) (bool, string) {
	reach.mu.Lock()
	defer reach.mu.Unlock()
	if reach.pinned != nil {
		if reach.running[due] {
			return false, ""
		}
		moved, err := reach.pinned(due)
		if err != nil {
			return true, "cannot verify the pinned runner: " + err.Error()
		}
		if moved {
			return true, "it changes the verification runner"
		}
		return false, ""
	}
	reaches, err := reach.read()
	var reached func(lane, pkg, key string) bool
	if err == nil {
		reached, err = reaches(due)
	}
	switch {
	case err != nil:
		return true, "what it changed cannot be read, so it reaches every test: " + err.Error()
	case step == nil:
		return false, ""
	case reached(lane, step.path, testKey(step.path, step.test)):
		return true, "it reaches " + strings.TrimSpace(step.path+" "+step.test)
	}
	return false, ""
}

// runsOn says, once for each commit due, that the run runs on past it: it reaches none of the tests asked of it yet.
func (reach *dueReach) runsOn(due string) bool {
	reach.mu.Lock()
	defer reach.mu.Unlock()
	first := !reach.running[due]
	reach.running[due] = true
	return first
}
