package landing

import (
	"maps"
	"slices"
)

// RetestLanes are the lanes the re-test runs at a commit, each package alone and test by test, and each test the one
// rule finds current there left: every lane of the table but the gate's alone (gateOnly), each with the packages it finds in the
// checkout at root and a gate lane by the re-test's command (retestRun), and the real-data lane over the packages whose
// tests the record kept at kept names reading the real data, on the host. A landing that puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(root, kept string) []CycleLane {
	var listed []CycleLane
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
		listed = append(listed, candidate.cycle(candidate.retestCommand()))
	}
	if record, err := RealDataReaders(kept); err == nil && len(record) > 0 {
		listed = append(listed, CycleLane{Name: RealDataLane, Command: retestRun, Packages: slices.Sorted(maps.Keys(record)), Named: record})
	}
	return listed
}
