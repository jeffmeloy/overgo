package landing

import (
	"fmt"
)

// RetestLanes are the lanes the re-test runs at a commit, each package alone and test by test, and each test the one
// rule finds current there left: every lane of the table but the gate's alone (gateOnly), each with the packages it finds in the
// checkout at root, each by the re-test's command (retestRun); a lane whose packages cannot be found fails the listing,
// where the lane had been left out of the re-test unsaid. A landing that
// puts tests off records nothing of them: they are owed because they are not
// current (retest-every-lane: the lanes put off had been kept in a landing's run record, moved to the due record, merged
// with what earlier commits owed and reread by the runner, and seven findings lived there).
func RetestLanes(root string) ([]CycleLane, error) {
	var listed []CycleLane
	for _, candidate := range lanes {
		if candidate.gateOnly {
			continue
		}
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
