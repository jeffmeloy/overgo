package plan

import (
	"context"
	"errors"
	"path/filepath"
	"slices"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// testReachFile keeps, beside each test's last result, what its last pass executed, which decides whether a change
// reruns it (retries-keep-passes): a test reruns when a function it executed changed, not when a file it merely
// imports did (owner, 2026-12-06: a touch is no reason to rerun a long model test).
const testReachFile = "test_reach.json"

// TestReach is what one pass of a test executed: the commit and machine it ran at, whether it started a process whose
// code its coverage cannot see (so it is judged by package reach as before), and the functions it executed, each an
// index into the record's table of function keys ("internal/x/file.go Name", "internal/x/file.go Recv.Name").
type TestReach struct {
	Commit   string `json:"commit"`
	Machine  string `json:"machine"`
	Spawns   bool   `json:"spawns,omitzero"`
	Executed []int  `json:"executed,omitempty"`
}

// testReaches is the record: the function keys once each, and each test's reach by PassedTest.
type testReaches struct {
	Functions []string             `json:"functions"`
	Tests     map[string]TestReach `json:"tests"`
}

// ReadTestReach reads the reach of each test kept at root, by PassedTest, with its executed functions' keys; none where
// nothing is kept or it cannot be read.
func ReadTestReach(root string) map[string]ExecutedReach {
	var kept testReaches
	if jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, testReachFile), &kept) != nil {
		return map[string]ExecutedReach{}
	}
	read := make(map[string]ExecutedReach, len(kept.Tests))
	for test, reach := range kept.Tests {
		functions := make([]string, 0, len(reach.Executed))
		for _, index := range reach.Executed {
			if index >= 0 && index < len(kept.Functions) {
				functions = append(functions, kept.Functions[index])
			}
		}
		read[test] = ExecutedReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, Functions: functions}
	}
	return read
}

// ExecutedReach is a test's reach as read: TestReach with its functions named.
type ExecutedReach struct {
	Commit, Machine string
	Spawns          bool
	Functions       []string
}

// RecordTestReach keeps reach as what test's last pass executed at root, under the state directory's lock as test
// results are kept (RecordTestResults), except over a reach kept at a commit reach's descends from, on the same
// machine (ancestorOf).
func RecordTestReach(root, test string, reach ExecutedReach) (err error) {
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	path := filepath.Join(root, processlock.StateDirectory, testReachFile)
	var kept testReaches
	if jsonfile.Decode(path, &kept) != nil || kept.Tests == nil {
		kept = testReaches{Tests: map[string]TestReach{}}
	}
	index := make(map[string]int, len(kept.Functions))
	for at, function := range kept.Functions {
		index[function] = at
	}
	executed := make([]int, 0, len(reach.Functions))
	for _, function := range reach.Functions {
		at, known := index[function]
		if !known {
			at = len(kept.Functions)
			kept.Functions = append(kept.Functions, function)
			index[function] = at
		}
		executed = append(executed, at)
	}
	slices.Sort(executed)
	if recorded, known := kept.Tests[test]; known && recorded.Machine == reach.Machine && ancestorOf(root)(reach.Commit, recorded.Commit) {
		return nil
	}
	kept.Tests[test] = TestReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, Executed: slices.Compact(executed)}
	return jsonfile.Write(path, kept, runRecordMode)
}
