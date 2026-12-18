package landing

import (
	"context"
	"slices"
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
