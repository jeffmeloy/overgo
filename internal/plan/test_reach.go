package plan

import (
	"context"
	"errors"
	"iter"
	"maps"
	"slices"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// TestReach is what one pass of a test executed: the commit and machine it ran at, whether it started a process whose
// code its coverage cannot see (so it is judged by package reach as before), and the functions it executed, each an
// index into the record's table of function keys ("internal/x/file.go Name", "internal/x/file.go Recv.Name"), which a
// reach read names through it (Functions).
type TestReach struct {
	Commit  string `json:"commit"`
	Machine string `json:"machine"`
	Spawns  bool   `json:"spawns,omitzero"`
	// SpawnsRead is how Spawns was read: spawnsByModuleCode where it says a child ran the module's own code, none for a
	// record made when any process the test started counted, whose spawning is not known now.
	SpawnsRead int   `json:"spawns_read,omitzero"`
	Executed   []int `json:"executed,omitempty"`
	// table is the record's function keys, which a reach read (ReadTestReach) shares with every other.
	table []string
}

// Functions are the keys of the functions the pass executed, each named from the record's table as it is asked for:
// reading the record had made every test's indices into strings of their own, 609,016 of them over 9,744 functions on
// 2026-12-10, 36 MB allocated a read, whichever tests its reader asked about (SQA-761).
func (reach TestReach) Functions() iter.Seq[string] {
	return func(yield func(string) bool) {
		for _, index := range reach.Executed {
			if index >= 0 && index < len(reach.table) && !yield(reach.table[index]) {
				return
			}
		}
	}
}

// testReaches is the record: the function keys once each, and each test's reach by PassedTest.
type testReaches struct {
	Functions []string             `json:"functions"`
	Tests     map[string]TestReach `json:"tests"`
}

// ReadTestReach reads the reach of each test kept at root, by PassedTest, naming its executed functions from the
// record's table (TestReach.Functions); none where nothing is kept, and an error where the record cannot be read
// (jsonfile.DecodeKept). What a test's last run executed decides whether a change reruns it (retries-keep-passes): a
// test reruns when a function it executed changed, not when a file it merely imports did (owner, 2026-12-06: a touch is
// no reason to rerun a long model test).
func ReadTestReach(root string) (map[string]TestReach, error) {
	var kept testReaches
	if _, err := jsonfile.DecodeKept(processlock.TestReach.Path(root), &kept); err != nil {
		return nil, err
	}
	for test, reach := range kept.Tests {
		// A spawning read under the rule that counted any process is not known now: its test runs again and its coverage
		// is read (SQA-691: such records had kept 40 tests' reach discarded at every commit).
		if reach.Spawns && reach.SpawnsRead != spawnsByModuleCode {
			delete(kept.Tests, test)
			continue
		}
		reach.table = kept.Functions
		kept.Tests[test] = reach
	}
	if kept.Tests == nil {
		return map[string]TestReach{}, nil
	}
	return kept.Tests, nil
}

// spawnsByModuleCode marks a reach whose Spawns says a child ran the module's own Go code (spawnStarters, TestSpawns).
const spawnsByModuleCode = 1

// ExecutedReach is a test's reach as its pass reports it, to be kept (RecordTestReaches): TestReach with its functions
// named, and how many processes of the module's code its run started under its coverage folder (CoveredRun), whose
// reads no test log holds; the record keeps no count of them.
type ExecutedReach struct {
	Commit, Machine string
	Spawns          bool
	Functions       []string
	Children        int
}

// RecordTestReaches keeps each reach as what its test's last pass executed at root, in one reading and one writing of
// the record under the state directory's lock, as test results are kept (RecordEachTestResult), except over a reach kept
// at a commit its reach's descends from, on the same machine (ancestorOf). A landing's lane tests had each read and
// written the whole record, about 50 ms a test on a 7.9 MB record (SQA-690). The record it writes holds no test the
// checkout at root no longer holds (pruneRecords), and no function no reach it holds executed (compactTable).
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
	ancestor, changed, function := ancestorOf(root), false, recordTable(&kept.Functions)
	for _, test := range slices.Sorted(maps.Keys(reaches)) {
		reach := reaches[test]
		if recorded, known := kept.Tests[test]; known && recorded.SpawnsRead == spawnsByModuleCode && recorded.Machine == reach.Machine && ancestor(reach.Commit, recorded.Commit) {
			continue
		}
		executed := make([]int, 0, len(reach.Functions))
		for _, name := range reach.Functions {
			executed = append(executed, function(name))
		}
		slices.Sort(executed)
		kept.Tests[test], changed = TestReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, SpawnsRead: spawnsByModuleCode, Executed: slices.Compact(executed)}, true
	}
	pruned := pruneRecords(root, nil, kept.Tests)
	functions, compacted := compactTable(kept.Functions, kept.Tests, func(reach *TestReach) *[]int { return &reach.Executed })
	if kept.Functions = functions; !changed && !pruned && !compacted {
		return nil
	}
	return jsonfile.WriteCompact(path, kept, runRecordMode)
}
