package landing

import (
	"maps"
	"slices"

	"overgo/internal/plan"
)

// LanePackageKey is how the run of a lane run package by package keeps, beside each test's result, that it finished a
// package without a failure or a yield (plan.RecordTestResults).
func LanePackageKey(lane, pkg string) string { return plan.LaneTest(lane) + " " + pkg }

// RetestLanes are the lanes the re-test runs at a commit, each package alone and test by test, and each test the one
// rule finds current there left: every lane of the table but the gate's alone (gateOnly), each with the packages it finds in the
// checkout at root and a gate lane by the re-test's command (retestRun), and the real-data lane over the packages whose
// tests the record kept at kept names reading the real data, on the host. A landing that puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(root, kept string) []CycleLane {
	var candidates []lane
	for _, candidate := range lanes {
		if candidate.gateOnly {
			continue
		}
		if candidate.find != nil {
			packages, err := candidate.find(root)
			if err != nil {
				continue
			}
			candidate.packages = packages
		}
		candidate.command = candidate.retestCommand()
		candidates = append(candidates, candidate)
	}
	if record, err := RealDataReaders(kept); err == nil && len(record) > 0 {
		host := lane{name: RealDataLane, command: retestRun, packages: slices.Sorted(maps.Keys(record))}
		host.find = func(string) ([]string, error) { return host.packages, nil }
		candidates = append(candidates, host)
	}
	return cycleLanesFrom(candidates)
}
