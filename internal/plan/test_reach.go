package plan

import (
	"context"
	"errors"
	"maps"
	"slices"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// TestReach is what one pass of a test executed: the commit and machine it ran at, whether it started a process whose
// code its coverage cannot see (so it is judged by package reach as before), and the functions it executed, each an
// index into the record's table of function keys ("internal/x/file.go Name", "internal/x/file.go Recv.Name").
type TestReach struct {
	Commit  string `json:"commit"`
	Machine string `json:"machine"`
	Spawns  bool   `json:"spawns,omitzero"`
	// SpawnsRead is how Spawns was read: spawnsByModuleCode where it says a child ran the module's own code, none for a
	// record made when any process the test started counted, whose spawning is not known now.
	SpawnsRead int   `json:"spawns_read,omitzero"`
	Executed   []int `json:"executed,omitempty"`
}

// testReaches is the record: the function keys once each, and each test's reach by PassedTest.
type testReaches struct {
	Functions []string             `json:"functions"`
	Tests     map[string]TestReach `json:"tests"`
}

// ReadTestReach reads the reach of each test kept at root, by PassedTest, with its executed functions' keys; none where
// nothing is kept, and an error where the record cannot be read (jsonfile.DecodeKept). What a test's last run executed decides whether a change reruns it
// (retries-keep-passes): a test reruns when a function it executed changed, not when a file it merely imports did
// (owner, 2026-12-06: a touch is no reason to rerun a long model test).
func ReadTestReach(root string) (map[string]ExecutedReach, error) {
	var kept testReaches
	if _, err := jsonfile.DecodeKept(processlock.TestReach.Path(root), &kept); err != nil {
		return nil, err
	}
	read := make(map[string]ExecutedReach, len(kept.Tests))
	for test, reach := range kept.Tests {
		// A spawning read under the rule that counted any process is not known now: its test runs again and its coverage
		// is read (SQA-691: such records had kept 40 tests' reach discarded at every commit).
		if reach.Spawns && reach.SpawnsRead != spawnsByModuleCode {
			continue
		}
		functions := make([]string, 0, len(reach.Executed))
		for _, index := range reach.Executed {
			if index >= 0 && index < len(kept.Functions) {
				functions = append(functions, kept.Functions[index])
			}
		}
		read[test] = ExecutedReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, Functions: functions}
	}
	return read, nil
}

// spawnsByModuleCode marks a reach whose Spawns says a child ran the module's own Go code (spawnStarters, TestSpawns).
const spawnsByModuleCode = 1

// ExecutedReach is a test's reach as read: TestReach with its functions named.
type ExecutedReach struct {
	Commit, Machine string
	Spawns          bool
	Functions       []string
}

// RecordTestReaches keeps each reach as what its test's last pass executed at root, in one reading and one writing of
// the record under the state directory's lock, as test results are kept (RecordEachTestResult), except over a reach kept
// at a commit its reach's descends from, on the same machine (ancestorOf). A landing's lane tests had each read and
// written the whole record, about 50 ms a test on a 7.9 MB record (SQA-690). The record it writes holds no test the
// checkout at root no longer holds (pruneRecords), and no function no reach it holds executed (compactFunctions).
func RecordTestReaches(root string, reaches map[string]ExecutedReach) (err error) {
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	path, err := processlock.TestReach.Place(root)
	if err != nil {
		return err
	}
	var kept testReaches
	if _, err := jsonfile.DecodeKept(path, &kept); err != nil {
		return err
	}
	if kept.Tests == nil {
		kept.Tests = map[string]TestReach{}
	}
	index := make(map[string]int, len(kept.Functions))
	for at, function := range kept.Functions {
		index[function] = at
	}
	ancestor, changed := ancestorOf(root), false
	for _, test := range slices.Sorted(maps.Keys(reaches)) {
		reach := reaches[test]
		if recorded, known := kept.Tests[test]; known && recorded.SpawnsRead == spawnsByModuleCode && recorded.Machine == reach.Machine && ancestor(reach.Commit, recorded.Commit) {
			continue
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
		kept.Tests[test], changed = TestReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, SpawnsRead: spawnsByModuleCode, Executed: slices.Compact(executed)}, true
	}
	pruned := pruneRecords(root, nil, kept.Tests)
	if compacted := kept.compactFunctions(); !changed && !pruned && !compacted {
		return nil
	}
	return jsonfile.Write(path, kept, runRecordMode)
}

// compactFunctions drops from the record's table of function keys each that no reach it holds executed, keeping the
// rest in their order and each reach's indices into them; it says whether it dropped any. The table had kept the
// functions of every deleted test's reach and of none, 349 of the live 10,116 on 2026-12-10 (SQA-749).
func (kept *testReaches) compactFunctions() bool {
	used := make([]bool, len(kept.Functions))
	for _, reach := range kept.Tests {
		for _, index := range reach.Executed {
			if index >= 0 && index < len(used) {
				used[index] = true
			}
		}
	}
	if !slices.Contains(used, false) {
		return false
	}
	moved, functions := make([]int, len(kept.Functions)), make([]string, 0, len(kept.Functions))
	for index, function := range kept.Functions {
		if used[index] {
			moved[index] = len(functions)
			functions = append(functions, function)
		}
	}
	for test, reach := range kept.Tests {
		executed := make([]int, 0, len(reach.Executed))
		for _, index := range reach.Executed {
			if index >= 0 && index < len(used) {
				executed = append(executed, moved[index])
			}
		}
		reach.Executed = executed
		kept.Tests[test] = reach
	}
	kept.Functions = functions
	return true
}
