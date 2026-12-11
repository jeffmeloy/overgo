package landing

import (
	"context"
	"fmt"
	"slices"
)

// RetestLanes are the lanes the re-test runs at a commit, each package alone and test by test, and each test the one
// rule finds current there left: every lane of the run's table (lanesIn) but the gate's alone (gateOnly), each with the packages it finds in the
// checkout at root, each by the re-test's command (retestRun); a lane whose packages cannot be found fails the listing,
// where the lane had been left out of the re-test unsaid. A landing that
// puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(ctx context.Context, root string) ([]CycleLane, error) {
	var listed []CycleLane
	for _, candidate := range retestLanes(ctx) {
		if candidate.find != nil {
			packages, err := candidate.find(root)
			if err != nil {
				return nil, fmt.Errorf("the %s lane's packages cannot be found: %w", candidate.name, err)
			}
			candidate.packages = packages
		}
		listed = append(listed, candidate.cycle(retestRun))
	}
	return listed, nil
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
