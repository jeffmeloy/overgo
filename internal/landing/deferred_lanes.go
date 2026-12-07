package landing

import (
	"os"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
)

// DeferredLanes are the lanes, of those a landing puts off to its commit's re-test, that the cycle's own lanes do not
// run, each with what it was put off for: a lane run package by package (cuda) its packages, the device lane the paths
// the change changed. The re-test had run only the cycle's lanes, so a cuda or device lane a landing put off ran
// nowhere (SQA-643).
type DeferredLanes map[string][]string

// Merge returns the lanes of d and more together, each lane's entries sorted, each once.
func (d DeferredLanes) Merge(more DeferredLanes) DeferredLanes {
	if len(d)+len(more) == 0 {
		return nil
	}
	merged := DeferredLanes{}
	for _, from := range []DeferredLanes{d, more} {
		for name, entries := range from {
			merged[name] = append(merged[name], entries...)
		}
	}
	for name, entries := range merged {
		slices.Sort(entries)
		merged[name] = slices.Compact(entries)
	}
	return merged
}

// Owed are the entries of d, put off at commit, that the re-test still owes once the run at commit ended as the results
// kept at root say: a lane run whole leaves once it passed there, and a package of a lane run package by package once
// every test that lane listed for it at commit (plan.ReadLaneInventory) passed there, the real-data lane owing only the
// tests the real-data record names, a landing having run the rest before its commit (SQA-651). A pass another lane made
// settles nothing, and with no list of the lane's at commit nothing of it settles (SQA-654: a cuda package left once
// the models lane had passed a test of it).
func (d DeferredLanes) Owed(root, commit string) (DeferredLanes, error) {
	results := plan.ReadTestResults(root)
	record, err := RealDataReaders(root)
	if err != nil {
		return nil, err
	}
	inventory, listed := plan.ReadLaneInventory(root, commit)
	module := ModulePath(root)
	passed := func(pkg, test string) bool {
		result, kept := results[plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test)]
		return kept && result.Commit == commit && !result.Failed && !result.Yielded
	}
	owed := DeferredLanes{}
	for name, entries := range d {
		if len(entries) == 0 {
			continue
		}
		if whole, kept := results[plan.LaneTest(name)]; !strings.HasPrefix(entries[0], "./") && kept && whole.Commit == commit && !whole.Failed && !whole.Yielded {
			continue
		}
		for _, entry := range entries {
			var tests []string
			for _, listedTest := range inventory[name] {
				if listedTest.Package == entry && (name != RealDataLane || slices.Contains(record[entry], listedTest.Name)) {
					tests = append(tests, listedTest.Name)
				}
			}
			switch {
			case name == RealDataLane && len(record[entry]) == 0:
			case strings.HasPrefix(entry, "./") && listed && len(tests) > 0 && !slices.ContainsFunc(tests, func(test string) bool { return !passed(entry, test) }):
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

// DeferredCycleLanes are deferred given as lanes a re-test runs, by the gate's own lane definitions: a lane run package
// by package runs the packages put off, each alone, with its tags and environment and as the cycle's models lane runs
// its packages, test by test; and the device lane runs its command over the paths put off, which it writes to
// changedFile.
func DeferredCycleLanes(deferred DeferredLanes, changedFile string) ([]CycleLane, error) {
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
		entries := deferred[candidate.name]
		if len(entries) == 0 {
			continue
		}
		if candidate.find != nil {
			candidate.packages, candidate.command = slices.Clone(entries), byPackage.command
			listed = append(listed, cycleLanesFrom([]lane{candidate})...)
			continue
		}
		if err := os.WriteFile(changedFile, []byte(strings.Join(entries, "\n")), clioptions.PrivateFileMode); err != nil {
			return nil, err
		}
		// The device lane's tests use the card, so the re-test holds the card's turn for it as a landing does
		// (OnCard), where it had run it holding none (SQA-650).
		environment := append(slices.Clone(candidate.environment), cudaTestEnvironment)
		listed = append(listed, CycleLane{Name: candidate.name, Arguments: candidate.arguments(changedFile), Environment: environment})
	}
	return listed, nil
}

// LandedDeferred are the lanes the landing that landed as commit put off that the cycle's lanes do not run, as its run
// record in the checkout at root keeps them; none where no record names that commit.
func LandedDeferred(root, commit string) (DeferredLanes, error) {
	_, runs, err := stateRecords[spent](root, spentRecord)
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
