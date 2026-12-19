package plan

import (
	"context"
	"errors"
	"iter"
	"maps"
	"slices"
	"strings"
	"time"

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
	// SpawnsRead is the rule Spawns was read under (spawnsUncovered); a Spawns read under an earlier rule is not known now.
	SpawnsRead int `json:"spawns_read,omitzero"`
	// ProbedAt is, for a reach that Spawns, the commit of the probe that read the mark: the last run that read it itself,
	// covered or from its test's source. A run that let the mark stand (StillSpawns) keeps it and what the probe executed
	// (RecordTestReaches), so the mark is judged by the code it was read over, not by the commit it last ran at (SQA-814).
	ProbedAt string `json:"probed_at,omitempty"`
	Executed []int  `json:"executed,omitempty"`
	// Build, Measured and Capture are a cell's (CellReach): the go list words of the build its command runs, how long its
	// measurement took and how long the covered run its reach was read from took, which a replay sets against each other.
	Build    string        `json:"build,omitempty"`
	Measured time.Duration `json:"measured,omitzero"`
	Capture  time.Duration `json:"capture,omitzero"`
	// Inputs are a cell's too: what its command consumed beside its code as the covered run read it, so a run of other
	// inputs, which may execute other code, reads its reach again rather than keep this one.
	Inputs string `json:"inputs,omitempty"`
	// Skips, Loads and SparedBuild are a cell's too, the measurements its reach spared as each was seen
	// (RecordCellsSpared): how often its cycle left the cell unmeasured by the reach where its whole build had measured
	// it, how often a run credited the cell by the reach where its build had changed, and the build the last of them
	// would have run, at first the one its covered run read. A reach read before they were counted names no build: what
	// it spared is not known, and it is counted and judged by neither.
	Skips       int    `json:"skips,omitzero"`
	Loads       int    `json:"loads,omitzero"`
	SparedBuild string `json:"spared_build,omitempty"`
	// table is the record's function keys, which a reach read (ReadTestReach) shares with every other.
	table []string
}

// Spared is how long the measurements a cell's reach spared would have taken, each as long as the one it was read after.
func (reach TestReach) Spared() time.Duration {
	return time.Duration(reach.Skips+reach.Loads) * reach.Measured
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

// testReaches is the record: the function keys once each, each test's reach by PassedTest, and each cycle cell's last
// two reaches by its identity (CellReach).
type testReaches struct {
	Functions []string             `json:"functions"`
	Tests     map[string]TestReach `json:"tests"`
	Cells     map[string]TestReach `json:"cells,omitempty"`
}

// readReaches reads the record the trunk keeps, each reach naming its functions from the record's table
// (TestReach.Functions).
func readReaches(trunk processlock.Trunk) (testReaches, error) {
	var kept testReaches
	if _, err := jsonfile.DecodeKept(processlock.TestReach.Path(trunk), &kept); err != nil {
		return testReaches{}, err
	}
	for _, reaches := range []map[string]TestReach{kept.Tests, kept.Cells} {
		for key, reach := range reaches {
			reach.table = kept.Functions
			reaches[key] = reach
		}
	}
	return kept, nil
}

// ReadTestReach reads the reach of each test the trunk keeps, by PassedTest, naming its executed functions from the
// record's table (TestReach.Functions); none where nothing is kept, and an error where the record cannot be read
// (jsonfile.DecodeKept). What a test's last run executed decides whether a change reruns it (retries-keep-passes): a
// test reruns when a function it executed changed, not when a file it merely imports did (owner, 2026-12-06: a touch is
// no reason to rerun a long model test).
func ReadTestReach(trunk processlock.Trunk) (map[string]TestReach, error) {
	kept, err := readReaches(trunk)
	if err != nil {
		return nil, err
	}
	// A spawning read under an earlier rule is not known now: its test runs again with coverage, which reads it anew
	// (StillSpawns), and until then its lane's package reach judges it, as it judged the mark.
	maps.DeleteFunc(kept.Tests, func(_ string, reach TestReach) bool { return reach.Spawns && reach.SpawnsRead != spawnsUncovered })
	if kept.Tests == nil {
		return map[string]TestReach{}, nil
	}
	return kept.Tests, nil
}

// spawnsUncovered marks a reach whose Spawns says the run started a process of the module's own Go code whose coverage
// it could not read: by its test's own source (TestSpawns), through moduleChild (spawnStarters), or a child of its own
// binary that left no counters or none named (coveredChildren). The rules before it read Spawns of any process the test
// started (none: SQA-691, 40 tests that started only git or ffmpeg had lost their reach) and of any process of the
// module's code (1), its binary's own children among them, which a covered run reads since 33483b0e8; a mark read so
// stood while its package was unchanged (StillSpawns), so those tests ran without coverage at every rerun and kept their
// package reach: eight tests of internal/audioparity and cmd/longform, kept at d3ec7846e and 0d367fde9.
const spawnsUncovered = 2

// ExecutedReach is a test's reach as its pass reports it, to be kept (RecordTestReaches): TestReach with its functions
// named, and how many processes of the module's code its run started under its coverage folder (CoveredRun), whose
// reads no test log holds; the record keeps no count of them. A cell's (RecordCellReach) names its build and what its
// measurement and its covered run took, and the inputs it ran under, too.
type ExecutedReach struct {
	Commit, Machine string
	Spawns          bool
	// Standing says the run let the spawning mark its test's last probe kept stand (StillSpawns) and read nothing of what
	// it executed: the record keeps that probe in place of the run's (RecordTestReaches).
	Standing          bool
	Functions         []string
	Children          int
	Build, Inputs     string
	Measured, Capture time.Duration
	// SparedBuild is the build a cell's covered run read, from which what its reach spares is counted (TestReach).
	SparedBuild string
}

// RecordTestReaches keeps each reach as what its test's last pass executed in the trunk's record, in one writing of the record
// (keepReaches), except over a reach kept at a commit its reach's descends from, on the same machine (ancestorOf). A
// spawning reach its own run read is its probe (TestReach.ProbedAt); one whose run let the mark stand keeps the probe the
// record holds and what that probe executed, so a run that read nothing refreshes no evidence (StillSpawns).
func RecordTestReaches(trunk processlock.Trunk, reaches map[string]ExecutedReach) error {
	ancestor := ancestorOf(trunk.Checkout())
	return keepReaches(trunk, func(kept *testReaches, function func(string) int) (changed bool) {
		for _, test := range slices.Sorted(maps.Keys(reaches)) {
			reach := reaches[test]
			recorded, known := kept.Tests[test]
			if known && recorded.SpawnsRead == spawnsUncovered && recorded.Machine == reach.Machine && ancestor(reach.Commit, recorded.Commit) {
				continue
			}
			made := keptReach(reach, function)
			if reach.Standing && recorded.Spawns {
				made.ProbedAt, made.Executed = recorded.ProbedAt, recorded.Executed
			}
			kept.Tests[test], changed = made, true
		}
		return changed
	})
}

// keptReach is reach as the record keeps it, its functions by their indices into the record's table (function): a
// spawning one its run read is probed at its own commit, and one whose run let the mark stand at none of its own.
func keptReach(reach ExecutedReach, function func(string) int) TestReach {
	executed := make([]int, 0, len(reach.Functions))
	for _, name := range reach.Functions {
		executed = append(executed, function(name))
	}
	slices.Sort(executed)
	probed := ""
	if reach.Spawns && !reach.Standing {
		probed = reach.Commit
	}
	return TestReach{Commit: reach.Commit, Machine: reach.Machine, Spawns: reach.Spawns, SpawnsRead: spawnsUncovered, ProbedAt: probed,
		Executed: slices.Compact(executed), Build: reach.Build, Measured: reach.Measured, Capture: reach.Capture, Inputs: reach.Inputs,
		SparedBuild: reach.SparedBuild}
}

// SparedCell is one measurement a cell's newest reach spared: the cell by its identity, the build the measurement would
// have run, and whether a run credited the cell by the reach (Credited) or its cycle left it unmeasured by it.
type SparedCell struct {
	Identity, Build string
	Credited        bool
}

// RecordCellsSpared counts each measurement a cell's newest reach spared on that reach in the trunk's record, in one
// writing of it: once a build, so a phase run again over one build counts nothing more, and a cell measured without the
// reach would have been measured once under that build too. A reach that names no build its covered run read, as one
// read before these were counted, and a cell with no reach count nothing.
func RecordCellsSpared(trunk processlock.Trunk, spared []SparedCell) error {
	if len(spared) == 0 {
		return nil
	}
	return keepReaches(trunk, func(kept *testReaches, _ func(string) int) (changed bool) {
		for _, cell := range spared {
			reach, held := kept.Cells[cell.Identity]
			if !held || cell.Build == "" || reach.SparedBuild == "" || reach.SparedBuild == cell.Build {
				continue
			}
			if cell.Credited {
				reach.Loads++
			} else {
				reach.Skips++
			}
			reach.SparedBuild, changed = cell.Build, true
			kept.Cells[cell.Identity] = reach
		}
		return changed
	})
}

// keepReaches changes the record the trunk keeps as change says, in one reading and one writing of it under the state
// directory's lock, as test results are kept (RecordEachTestResult): a landing's lane tests had each read and written the
// whole record, about 50 ms a test on a 7.9 MB record (SQA-690). The record it writes holds no test the trunk's checkout
// no longer holds (pruneRecords), and no function no reach it holds executed (compactTable).
func keepReaches(trunk processlock.Trunk, change func(kept *testReaches, function func(string) int) bool) (err error) {
	path, err := processlock.TestReach.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := authoritylock.AcquireContext(context.Background(), trunk.Checkout())
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	var kept testReaches
	if _, err := jsonfile.DecodeKept(path, &kept); err != nil {
		return err
	}
	if kept.Tests == nil {
		kept.Tests = map[string]TestReach{}
	}
	changed := change(&kept, recordTable(&kept.Functions))
	pruned := pruneRecords(trunk.Checkout(), nil, kept.Tests)
	functions, compacted := compactTable(kept.Functions, func(reach *TestReach) *[]int { return &reach.Executed }, kept.Tests, kept.Cells)
	if kept.Functions = functions; !changed && !pruned && !compacted {
		return nil
	}
	return jsonfile.WriteCompact(path, kept, runRecordMode)
}

// CellReach is what the last two measurements of a cycle's cell executed, the newer last, by the cell's identity
// (cmd/validate's cellIdentity): each read from one covered run of its command after the measurement passed, at the
// commit and on the machine it was measured at, or, where that run did not say all it executed, a reach that Spawns
// and names no function, which no change is judged by. The newer decides the cell's credit and choice; the two together
// are what a replay judges, the newer saying what the code between them that the older let stand executed.
func CellReach(trunk processlock.Trunk) (map[string][]TestReach, error) {
	kept, err := readReaches(trunk)
	if err != nil {
		return nil, err
	}
	cells := map[string][]TestReach{}
	for key, reach := range kept.Cells {
		cell, earlier := strings.CutSuffix(key, earlierReach)
		if earlier {
			cells[cell] = append([]TestReach{reach}, cells[cell]...)
		} else {
			cells[cell] = append(cells[cell], reach)
		}
	}
	return cells, nil
}

// earlierReach ends the key the record keeps a cell's earlier reach under (CellReach).
const earlierReach = " earlier"

// RecordCellReach keeps reach as what the measurement of the cell named by identity executed, in the trunk's record, the
// reach it kept before as its earlier.
func RecordCellReach(trunk processlock.Trunk, identity string, reach ExecutedReach) error {
	return keepReaches(trunk, func(kept *testReaches, function func(string) int) bool {
		if kept.Cells == nil {
			kept.Cells = map[string]TestReach{}
		}
		if newest, held := kept.Cells[identity]; held {
			kept.Cells[identity+earlierReach] = newest
		}
		kept.Cells[identity] = keptReach(reach, function)
		return true
	})
}
