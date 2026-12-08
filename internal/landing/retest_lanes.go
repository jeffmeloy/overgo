package landing

import (
	"maps"
	"slices"

	"overgo/internal/plan"
)

// LanePackageKey is how the run of a lane run package by package keeps, beside each test's result, that it finished a
// package without a failure or a yield (plan.RecordTestResults).
func LanePackageKey(lane, pkg string) string { return plan.LaneTest(lane) + " " + pkg }

// RetestLanes are the lanes the re-test runs at a commit, each test by test as the cycle's models lane runs its
// packages, and each test the one rule finds current there left: the cycle's lanes, the cuda lane's packages found in
// the checkout at root, and the real-data lane over the packages whose tests the record kept at kept names reading the
// real data, on the host. A landing that puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(root, kept string) []CycleLane {
	candidates, err := cycleLanesOf(root)
	if err != nil {
		candidates = slices.Clone(cycleLanes)
	}
	byPackage := cycleLanes[slices.IndexFunc(cycleLanes, func(cycle lane) bool { return cycle.name == "models" })]
	for _, gate := range lanes {
		if gate.name != "cuda" {
			continue
		}
		if packages, err := gate.find(root); err == nil && len(packages) > 0 {
			gate.packages, gate.command = packages, byPackage.command
			candidates = append(candidates, gate)
		}
	}
	if record, err := RealDataReaders(kept); err == nil && len(record) > 0 {
		host := lane{name: RealDataLane, command: byPackage.command, packages: slices.Sorted(maps.Keys(record))}
		host.find = func(string) ([]string, error) { return host.packages, nil }
		candidates = append(candidates, host)
	}
	return cycleLanesFrom(candidates)
}
