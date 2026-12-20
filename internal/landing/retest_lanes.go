package landing

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"overgo/internal/gomodule"
	"overgo/internal/plan"
)

// RetestLanes are the lanes the re-test runs at a commit, each package alone and test by test, and each test the one
// rule finds current there left: every lane of the run's table but the gate's alone (gateOnly), as the checkout at root
// holds them (lanesOf), each by the re-test's command (retestRun); a lane whose packages cannot be found fails the
// listing, where the lane had been left out of the re-test unsaid. A landing that
// puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(ctx context.Context, root string) ([]CycleLane, error) {
	found, err := lanesOf(ctx, root)
	if err != nil {
		return nil, err
	}
	return retestCycles(found), nil
}

func retestCycles(found []lane) []CycleLane {
	var listed []CycleLane
	for _, candidate := range found {
		if !candidate.gateOnly {
			listed = append(listed, candidate.cycle(retestRun))
		}
	}
	return listed
}

// retestLanes are the lanes of the table of the run under ctx (lanesIn) the re-test runs: every one but the gate's
// alone (gateOnly).
func retestLanes(ctx context.Context) []lane {
	return slices.DeleteFunc(lanesIn(ctx), func(candidate lane) bool { return candidate.gateOnly })
}

// RetestLaneNames are the names of the lanes the re-test runs (RetestLanes), read from the table without finding their
// packages: the records keep a run of each whole under its name (plan.LaneTest), and a lane kept whole under another
// name is retired, which recording results drops (plan.RecordEachTestResult, SQA-749).
func RetestLaneNames(ctx context.Context) []string {
	var names []string
	for _, candidate := range retestLanes(ctx) {
		names = append(names, candidate.name)
	}
	return names
}

var errStaleLanes = errors.New("lanes hold results that are not passes current there")

// LanesPassedAt answers, from the results the lanes keep (plan.RecordEachTestResult), whether the slow tests passed at commit
// (slow-whole): each lane's tests, as the lane lists each of its packages' in the checkout of the commit at tree, passed
// and current there. It says each lane's answer on output, and is an error naming every lane that does not pass.
func LanesPassedAt(output io.Writer, tree string, lanes []CycleLane, commit string, current func(lane, pkg, key string) bool) error {
	module := gomodule.Declared(tree) + "/"
	var other []string
	for _, lane := range lanes {
		if len(lane.Packages) == 0 {
			fmt.Fprintf(output, "%s: nothing to run at %.12s\n", lane.Name, commit)
			continue
		}
		passed, not := 0, 0
		for _, pkg := range lane.Packages {
			names, err := lane.Tests(tree, pkg)
			if err != nil {
				fmt.Fprintf(output, "%s %s: its tests cannot be listed: %v\n", lane.Name, pkg, err)
				not++
			}
			for _, name := range names {
				if current(lane.Name, pkg, plan.PassedTest(module+strings.TrimPrefix(pkg, "./"), name)) {
					passed++
				} else {
					not++
				}
			}
		}
		fmt.Fprintf(output, "%s: %d listed tests passed and current at %.12s, %d not\n", lane.Name, passed, commit, not)
		if not > 0 || passed == 0 {
			other = append(other, lane.Name)
		}
	}
	if len(other) > 0 {
		return fmt.Errorf("-lanes-passed-at %.12s: %d %w: %s", commit, len(other), errStaleLanes, strings.Join(other, ", "))
	}
	return nil
}
