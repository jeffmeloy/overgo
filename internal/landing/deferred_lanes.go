package landing

import (
	"encoding/json"
	"slices"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// DeferredLanes are the lanes, of those a landing puts off to its commit's re-test, that the cycle's own lanes do not
// run, each with the packages it was put off for. The re-test had run only the cycle's lanes, so a cuda lane a landing
// put off ran nowhere (SQA-643).
type DeferredLanes map[string][]string

// UnmarshalJSON reads a record's lanes put off, a retired device lane put off as the cuda packages it ran
// (retiredDevicePackages), so a record from before the device lane joined the cuda lane owes what the cuda lane runs
// and settles as the cuda lane finishes each (SQA-663). The device lane was put off with every path its landing
// changed, which name no package of it.
func (d *DeferredLanes) UnmarshalJSON(data []byte) error {
	var recorded map[string][]string
	if err := json.Unmarshal(data, &recorded); err != nil {
		return err
	}
	var owed []string
	if len(recorded[retiredDeviceLane]) > 0 {
		owed = retiredDevicePackages
	}
	delete(recorded, retiredDeviceLane)
	*d = DeferredLanes(recorded).Merge(DeferredLanes{"cuda": owed})
	return nil
}

// Merge returns the lanes of d and more together, each lane's entries sorted, each once; a lane with none is left out.
func (d DeferredLanes) Merge(more DeferredLanes) DeferredLanes {
	merged := DeferredLanes{}
	for _, from := range []DeferredLanes{d, more} {
		for name, entries := range from {
			if len(entries) > 0 {
				merged[name] = append(merged[name], entries...)
			}
		}
	}
	if len(merged) == 0 {
		return nil
	}
	for name, entries := range merged {
		slices.Sort(entries)
		merged[name] = slices.Compact(entries)
	}
	return merged
}

// LanePackageKey is how the run of a lane run package by package keeps, beside each test's result, that it finished a
// package without a failure or a yield (plan.RecordTestResults), which settles that package of the lane where it was
// put off (DeferredLanes.Owed).
func LanePackageKey(lane, pkg string) string { return plan.LaneTest(lane) + " " + pkg }

// Owed are the entries of d, put off at commit, that the re-test still owes once the run at commit ended as the results
// kept at root say: a package of a lane leaves once that run finished it at commit without a failure or a yield
// (LanePackageKey), as the run itself says, so neither a pass another run rewrote nor a test skipped as inapplicable
// keeps it owed (SQA-657); a package of the real-data lane leaves too once the real-data record names no test of it, a
// landing having run its other tests before its commit (SQA-651). Nothing else settles a lane (SQA-654).
func (d DeferredLanes) Owed(root, commit string) (DeferredLanes, error) {
	results := plan.ReadTestResults(root)
	record, err := RealDataReaders(root)
	if err != nil {
		return nil, err
	}
	passed := func(key string) bool {
		result, kept := results[key]
		return kept && result.Commit == commit && !result.Failed && !result.Yielded
	}
	owed := DeferredLanes{}
	for name, entries := range d {
		for _, entry := range entries {
			switch {
			case name == RealDataLane && len(record[entry]) == 0:
			case passed(LanePackageKey(name, entry)):
			default:
				owed[name] = append(owed[name], entry)
			}
		}
	}
	return owed, nil
}

// ReadDeferredLanes reads the lanes put off that the due record at path (the runner's lanes_due.json) keeps.
func ReadDeferredLanes(path string) (DeferredLanes, error) {
	var due struct {
		Deferred DeferredLanes `json:"deferred"`
	}
	if err := jsonfile.Decode(path, &due); err != nil {
		return nil, err
	}
	return due.Deferred, nil
}

// DeferredCycleLanes are deferred given as lanes a re-test runs, by the gate's own lane definitions: each lane runs the
// packages put off, each alone, with its tags and environment and as the cycle's models lane runs its packages, test by
// test.
func DeferredCycleLanes(deferred DeferredLanes) []CycleLane {
	byPackage := cycleLanes[slices.IndexFunc(cycleLanes, func(cycle lane) bool { return cycle.name == "models" })]
	var listed []CycleLane
	// The packages whose real-data tests the native test stage put off run whole, on the host, as the models lane runs
	// its packages (real-data-tests-after-commit).
	if packages := deferred[RealDataLane]; len(packages) > 0 {
		host := lane{name: RealDataLane, command: byPackage.command, packages: slices.Clone(packages)}
		host.find = func(string) ([]string, error) { return host.packages, nil }
		listed = append(listed, cycleLanesFrom([]lane{host})...)
	}
	for _, candidate := range lanes {
		if entries := deferred[candidate.name]; len(entries) > 0 {
			candidate.packages, candidate.command = slices.Clone(entries), byPackage.command
			listed = append(listed, cycleLanesFrom([]lane{candidate})...)
		}
	}
	return listed
}

// LandedDeferred are the lanes the landing that landed as commit put off that the cycle's lanes do not run, as its run
// record in the checkout at root keeps them; none where no record names that commit.
func LandedDeferred(root, commit string) (DeferredLanes, error) {
	_, runs, err := stateRecords[spent](root, processlock.LandingWaits)
	if err != nil {
		return nil, err
	}
	for _, run := range slices.Backward(runs) {
		if run.Commit != "" && run.Commit == commit {
			return run.Deferred, nil
		}
	}
	return nil, nil
}

// putOff records, of candidate, a lane the landing puts off, what the re-test must run for it: entries, unless the
// cycle's own lanes run it already.
func (l *landing) putOff(candidate lane, entries []string) {
	if len(entries) == 0 || slices.ContainsFunc(cycleLanes, func(cycle lane) bool { return cycle.name == candidate.name }) {
		return
	}
	l.deferredRuns = l.deferredRuns.Merge(DeferredLanes{candidate.name: entries})
}

// retiredDeviceLane names the lane that ran the device packages' cudatest tests until it joined the cuda lane.
const retiredDeviceLane = "device"

// retiredDevicePackages are the packages of the retired device lane's scopes that hold cudatest tests, as it ran them
// when it was retired (internal/devicescope at 3e9ccc07f): a record that put it off owes them to the cuda lane.
var retiredDevicePackages = []string{
	"./internal/cuda/cublas", "./internal/cuda/cudnn", "./internal/cuda/device", "./internal/cuda/driver",
	"./internal/cuda/executor", "./internal/cuda/kernel", "./internal/devicemath", "./internal/inference",
	"./internal/model", "./internal/optimizer", "./internal/projector", "./internal/speechrecognition",
}
