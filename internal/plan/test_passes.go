package plan

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strings"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
)

// BrowserTiming records the parts of one webui invocation outside Go's test
// clock. Process includes the test itself. Startup belongs only to the test
// that opened a shared browser. Concurrent processes overlap.
type BrowserTiming struct {
	Startup  time.Duration `json:"startup_ns,omitzero"`
	Setup    time.Duration `json:"setup_ns,omitzero"`
	Process  time.Duration `json:"process_ns,omitzero"`
	Coverage time.Duration `json:"coverage_ns,omitzero"`
}

// TestResult is a test's last result: the commit and external data identity
// the run that ran it read, whether it failed or yielded before finishing, or
// declared itself inapplicable where it ran, and when it ended. An inapplicable
// result neither failed nor passed: the rule over records keeps it current until
// what it reads changes, so the test is not rerun to skip again, and nothing that
// counts passes counts it (SQA-672).
type TestResult struct {
	Commit string `json:"commit"`
	// Lane is the lane the test ran in, whose reach of a change says whether it reaches the test; a result kept with
	// none, as the gate keeps its passes, is judged by the lane its reader names.
	Lane string `json:"lane,omitzero"`
	// Machine binds a whole lane at the time of its pass. Individual tests
	// carry their machine in their executed reach.
	Machine      string    `json:"machine,omitzero"`
	DataDigest   string    `json:"data_digest,omitzero"`
	Failed       bool      `json:"failed,omitzero"`
	Yielded      bool      `json:"yielded,omitzero"`
	Inapplicable bool      `json:"inapplicable,omitzero"`
	Ended        time.Time `json:"ended"`
	// Wall is how long the test ran as go test measured it, where it measured it: a read of the data that changed is
	// held to the test's start, its end less this (landing's matchingData).
	Wall    time.Duration `json:"wall_ns,omitzero"`
	Browser BrowserTiming `json:"browser,omitzero"`
	// Reads are the paths of the data root the test read, each by what its pass holds it by (DataReadDigest): where kept,
	// the pass holds while they do, and the digest of the whole data root (DataDigest) is not read; where not, it is.
	// One new checkpoint had owed every kept pass, 6,136 of 6,392 keyed on one digest (reads-key-real-data). A test built
	// without the cycle's tags keeps them empty, kept as an empty list of reads (DataHeld, keptResult).
	Reads map[string]string `json:"reads,omitzero"`
	// LastPass is the test's last pass where this result is none: a run that yielded or failed after it keeps it, as
	// RecordEachTestResult carries it, so a lane's last pass outlives the yields after it (LastPassed). Writing a lane's
	// yield had erased it, and status said the cuda and model-journey lanes had passed nothing (SQA-763).
	LastPass Pass `json:"last_pass,omitzero"`
	// Stood is where the one rule over records last found this result still holding (KeepStood).
	Stood StoodAt `json:"stood,omitzero"`
}

// StoodAt is the evidence a judgment of a kept result leaves for the next: the tree the result still held at, and the
// program that judged it. A later judgment by the same program reads the changes since that tree alone, where it had
// read every change since the result's commit again at each landing (SQA-975: six commits' changes, 21 s, to find 182
// browser passes current). Another program's judgment is no evidence to this one, so a corrected rule judges every
// result from its own commit again, and a result kept anew holds none.
type StoodAt struct {
	Tree  string `json:"tree"`
	Judge string `json:"judge"`
}

// JudgedFrom is the tree the program judge reads a result's changes from: the one it last found the result holding at,
// else the commit the result ran at.
func (result TestResult) JudgedFrom(judge string) string {
	if judge != "" && result.Stood.Judge == judge && result.Stood.Tree != "" {
		return result.Stood.Tree
	}
	return result.Commit
}

// Pass is a test's pass as a result keeps it: the commit it ran at and when it ended.
type Pass struct {
	Commit string    `json:"commit"`
	Ended  time.Time `json:"ended"`
}

// LastPassed is the last pass result keeps: its own where it is a pass, else the one carried (LastPass), none where the
// test never passed.
func (result TestResult) LastPassed() Pass {
	if result.Passed() {
		return Pass{Commit: result.Commit, Ended: result.Ended}
	}
	return result.LastPass
}

// BarredFromData says a test built with tags, go's -tags list, cannot open the live data root: one built without the
// cycle's tags (verifycmd.CycleTagged, dataroot.RealDataTests). It reads none of the data, whatever processes it starts,
// so its result keeps empty reads, which no write under the data root reaches (DataHeld, SQA-744).
func BarredFromData(tags string) bool { return !verifycmd.CycleTagged(tags) }

// DataHeld is what a run built with tags holds its tests' results to of the data root where it does not know what each
// read (SQA-744): a run of tests barred from the data (BarredFromData) keeps empty reads and no digest of the whole root,
// which is not read for it; one of tests that read the data keeps that digest, which digest reads. The gate's 5,730
// host passes and the web UI lane's 172 browser tests had been held to the whole root, and reference images written
// there ran all the browser tests again, 2 min 20 s of a 3 min 36 s gate.
func DataHeld(tags string, digest func() (string, error)) (reads map[string]string, dataDigest string, err error) {
	if BarredFromData(tags) {
		return map[string]string{}, "", nil
	}
	dataDigest, err = digest()
	return nil, dataDigest, err
}

// Passed says the result is a pass: it neither failed, yielded nor declared itself inapplicable.
func (result TestResult) Passed() bool {
	return !result.Failed && !result.Yielded && !result.Inapplicable
}

// PassedTest names a test as its result is kept: its package's import path, a space, and its name; a lane run whole
// is kept as LaneTest names it.
func PassedTest(pkg, test string) string { return pkg + " " + test }

// LaneTest names a cycle lane run whole as its result is kept, beside the tests of the lanes run test by test.
func LaneTest(lane string) string { return "cycle lane " + lane }

// ReadTestResults reads each test's last result the trunk keeps, by PassedTest; none where nothing is kept, and an error
// where the record cannot be read (jsonfile.DecodeKept). The trunk's checkout keeps them whichever checkout a landing,
// a run of the cycle's lanes or a reader stands in (processlock.TrunkEntry, SQA-796); it kept passes alone before,
// which read as results that did not fail.
func ReadTestResults(trunk processlock.Trunk) (map[string]TestResult, error) {
	results, _, _, err := ReadCoverage(trunk)
	return results, err
}

// ReadCoverage reads results, outstanding work and the last full run together.
func ReadCoverage(trunk processlock.Trunk) (map[string]TestResult, map[string]LaneOwed, LaneCheckpoint, error) {
	kept, err := readTestResults(trunk)
	if err != nil {
		return nil, nil, LaneCheckpoint{}, err
	}
	results := make(map[string]TestResult, len(kept.Tests))
	for test, entry := range kept.Tests {
		results[test] = kept.result(entry)
	}
	return results, kept.Lanes, kept.Checkpoint, nil
}

// LaneCheckpoint holds the last common revision of the required lanes.
// Data binds each lane to its original digest, empty only for a lane
// barred from the data root. A newer partial run cannot supply these inputs.
type LaneCheckpoint struct {
	Commit  string            `json:"commit"`
	Machine string            `json:"machine"`
	Data    map[string]string `json:"data"`
}

// checkpoint keeps a single completed set, even across later partial passes.
func (kept *testResults) checkpoint(lanes []string) {
	if len(lanes) == 0 {
		return
	}
	var complete LaneCheckpoint
	var digest string
	for _, name := range lanes {
		lane := kept.Tests[LaneTest(name)]
		if !lane.Passed() || lane.Commit == "" || lane.Machine == "" || lane.Ended.IsZero() || lane.DataDigest == "" && lane.Reads == nil {
			return
		}
		if len(lane.Reads) != 0 || lane.DataDigest != "" && digest != "" && lane.DataDigest != digest {
			return
		}
		if lane.DataDigest != "" {
			digest = lane.DataDigest
		}
		if complete.Commit == "" {
			complete = LaneCheckpoint{Commit: lane.Commit, Machine: lane.Machine, Data: map[string]string{}}
		}
		if complete.Commit != lane.Commit || complete.Machine != lane.Machine {
			return
		}
		complete.Data[name] = lane.DataDigest
	}
	kept.Checkpoint = complete
}

// testResults is the record of results as kept: each path of the data root a result read with what its pass holds it by
// (DataReadDigest), once each in one table, and each test's result by PassedTest naming its reads by their indices in
// it, as test_reach.json names the functions its tests executed (recordTable). The record had held each result's reads
// inline: 37,802 of them over 13,357 paths and digests, 5.8 of its 7.1 MB on 2026-12-10 (SQA-761).
type testResults struct {
	Checkpoint LaneCheckpoint        `json:"checkpoint,omitzero"`
	Reads      [][2]string           `json:"reads"`
	Tests      map[string]keptResult `json:"tests"`
	// Lanes are what each lane owed as the re-test last read it, by lane (LaneOwed).
	Lanes map[string]LaneOwed `json:"lanes,omitzero"`
}

// LaneOwed is what a run of the re-test found a lane owes, by the one rule it reads to leave out what holds (cmd/validate
// testSteps): the commit it ran at and when it read it, how many of the lane's tests it owed a run of all the lane holds,
// how many failures stood, how many of the tests it owed last failed or have no result, and the oldest pass a test it owed
// kept (TestResult.LastPassed). The run keeps it as it starts, for every lane, and again as each lane ends, for what
// that lane still owes. Status says it as kept, with its age, and reads no rule itself: 494 cuda tests had last passed
// before two commits that changed the CUDA driver, 421 models tests over 7 h before, and status said nothing of either
// (SQA-763).
type LaneOwed struct {
	// FirstDue names one remaining check and the selection rule it hit.
	// Older records without a reason leave the cause unknown.
	FirstDue string `json:"first_due,omitzero"`
	Unknown  int    `json:"unknown,omitzero"`
	// Skipped names still-due tests passed over for a newer commit.
	// This is scheduling state only. It never gives a test a result.
	Skipped    map[string]bool `json:"skipped,omitempty"`
	Commit     string          `json:"commit"`
	Read       time.Time       `json:"read"`
	Owed       int             `json:"owed"`
	Tests      int             `json:"tests"`
	Failing    int             `json:"failing,omitzero"`
	FailedDue  int             `json:"failed_due,omitzero"`
	NeverRun   int             `json:"never_run,omitzero"`
	OldestPass Pass            `json:"oldest_pass,omitzero"`
	// PriorWall sums the last observed durations of Timed outstanding
	// checks. Older inventories leave all outstanding checks untimed.
	Timed     int           `json:"timed,omitzero"`
	PriorWall time.Duration `json:"prior_wall_ns,omitzero"`
}

// CompareWaited orders lanes for both re-test and status. Among lanes owing
// work, judge fixes first, then named tests with no recorded result, then
// the oldest outstanding pass. A new test can share a lane with old passes
// (SQA-869). Once it runs, those passes again determine the lane's place.
func CompareWaited(a, b LaneOwed) int {
	if c := holdsFirst(a.Owed > 0, b.Owed > 0); c != 0 {
		return c
	}
	if c := holdsFirst(a.FailedDue > 0, b.FailedDue > 0); c != 0 {
		return c
	}
	if c := holdsFirst(a.NeverRun > 0, b.NeverRun > 0); c != 0 {
		return c
	}
	return a.OldestPass.Ended.Compare(b.OldestPass.Ended)
}

// holdsFirst orders what holds before what does not, ties equal.
func holdsFirst(a, b bool) int {
	switch {
	case a == b:
		return 0
	case a:
		return -1
	}
	return 1
}

// keptResult is a test's result as the record keeps it, its reads by their indices in the record's table; none and an
// empty list differ as a result's reads do (DataHeld).
type keptResult struct {
	TestResult
	Reads []int `json:"reads,omitzero"`
}

// readTestResults reads the record the trunk keeps (testResults), one kept before its reads were interned as well: each
// test's result at the top, its reads inline, which the next result kept writes as testResults (SQA-761).
func readTestResults(trunk processlock.Trunk) (testResults, error) {
	path := processlock.TestResults.Path(trunk)
	var kept testResults
	if _, err := jsonfile.DecodeKept(path, &kept); err != nil {
		return testResults{}, err
	}
	if kept.Tests != nil {
		for key, entry := range kept.Tests {
			if err := checkIndices(key, entry.Reads, len(kept.Reads)); err != nil {
				return testResults{}, err
			}
		}
		return kept, nil
	}
	inline := map[string]TestResult{}
	if _, err := jsonfile.DecodeKept(path, &inline); err != nil {
		return testResults{}, err
	}
	kept.Tests = make(map[string]keptResult, len(inline))
	read := recordTable(&kept.Reads)
	for _, test := range slices.Sorted(maps.Keys(inline)) {
		kept.Tests[test] = kept.entry(inline[test], read)
	}
	return kept, nil
}

// result is the result entry keeps, its reads named from the record's table.
func (kept testResults) result(entry keptResult) TestResult {
	result := entry.TestResult
	result.Reads = nil
	if entry.Reads != nil {
		result.Reads = make(map[string]string, len(entry.Reads))
		for _, index := range entry.Reads {
			result.Reads[kept.Reads[index][0]] = kept.Reads[index][1]
		}
	}
	return result
}

// entry is result as the record keeps it, each path it read, in order, by its index in the record's table (read).
func (testResults) entry(result TestResult, read func([2]string) int) keptResult {
	entry := keptResult{TestResult: result}
	entry.TestResult.Reads = nil
	if result.Reads != nil {
		entry.Reads = make([]int, 0, len(result.Reads))
		for _, path := range slices.Sorted(maps.Keys(result.Reads)) {
			entry.Reads = append(entry.Reads, read([2]string{path, result.Reads[path]}))
		}
	}
	return entry
}

// RecordEachTestResult keeps each test's result as its last (PassedTest) in the trunk's record (RecordResults).
func RecordEachTestResult(trunk processlock.Trunk, each map[string]TestResult, lanes ...string) error {
	return RecordResults(trunk, each, nil, lanes...)
}

// RecordResults keeps each test's result as its last (PassedTest) in the trunk's record, and what each lane owes as the re-test read
// it (LaneOwed), in one reading and one writing of the record, as a run's tests end, so a run cut short or yielded keeps
// what it ran (single-source/claim-record, lanes-record), except over a result kept at a commit the result's descends
// from, on the same data (ancestorOf). A result that is no pass keeps the last pass the one it replaces kept
// (LastPassed), so no yield or failure erases it (SQA-763). A run keeps a package's results so as the package ends,
// where it had rewritten the whole record after each test (SQA-711), and concurrent writers (a landing and a background
// lane) serialize read-merge-write under the state directory lock (SQA-573). The record it writes holds no test the
// trunk's checkout no longer holds, and, where lanes names the lanes the re-test runs (landing.RetestLaneNames), no lane
// kept whole or owing that is none of them (pruneRecords), and no read no result it holds read (compactTable).
func RecordResults(trunk processlock.Trunk, each map[string]TestResult, owed map[string]LaneOwed, lanes ...string) (err error) {
	if len(each)+len(owed) == 0 {
		return nil
	}
	path, err := processlock.TestResults.Place(trunk)
	if err != nil {
		return err
	}
	root := trunk.Checkout()
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	kept, err := readTestResults(trunk)
	if err != nil {
		return err
	}
	if kept.Tests == nil {
		kept.Tests = map[string]keptResult{}
	}
	older, read := ancestorOf(root), recordTable(&kept.Reads)
	var whole bool
	for _, test := range slices.Sorted(maps.Keys(each)) {
		result := each[test]
		recorded, known := kept.Tests[test]
		if known && sameData(kept.result(recorded), result) && older(result.Commit, recorded.Commit) {
			continue
		}
		if known && !result.Passed() && result.LastPass.Commit == "" {
			result.LastPass = recorded.LastPassed()
		}
		if strings.HasPrefix(test, LaneTest("")) && result.Passed() {
			result.Machine = MachineIdentity()
			whole = true
		}
		// A failure on the saved revision remains a disproof even after
		// a later revision overwrites this individual result.
		if result.Failed && !result.Yielded && result.Commit == kept.Checkpoint.Commit {
			kept.Checkpoint = LaneCheckpoint{}
		}
		kept.Tests[test] = kept.entry(result, read)
	}
	if len(owed) > 0 && kept.Lanes == nil {
		kept.Lanes = map[string]LaneOwed{}
	}
	maps.Copy(kept.Lanes, owed)
	if whole {
		kept.checkpoint(lanes)
	}
	pruneRecords(root, lanes, kept.Tests)
	if lanes != nil {
		maps.DeleteFunc(kept.Lanes, func(lane string, _ LaneOwed) bool { return !slices.Contains(lanes, lane) })
	}
	kept.Reads, _ = compactTable(kept.Reads, func(entry keptResult) []int { return entry.Reads }, kept.Tests)
	return jsonfile.WriteCompact(path, kept, runRecordMode)
}

// KeepStood keeps stood on each result of judged the trunk's record still holds as it was judged: the same run,
// by its commit, its end and what it said. A result kept anew since, or one the record no longer holds, keeps nothing:
// the judgment was of another run.
func KeepStood(trunk processlock.Trunk, judged map[string]TestResult, stood StoodAt) (err error) {
	if len(judged) == 0 || stood.Tree == "" || stood.Judge == "" {
		return nil
	}
	path, err := processlock.TestResults.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := authoritylock.AcquireContext(context.Background(), trunk.Checkout())
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	kept, err := readTestResults(trunk)
	if err != nil {
		return err
	}
	changed := false
	for test, was := range judged {
		entry, held := kept.Tests[test]
		if !held || entry.Commit != was.Commit || !entry.Ended.Equal(was.Ended) || entry.Failed != was.Failed || entry.Yielded != was.Yielded ||
			entry.Inapplicable != was.Inapplicable || entry.Stood == stood {
			continue
		}
		entry.Stood = stood
		kept.Tests[test], changed = entry, true
	}
	if !changed {
		return nil
	}
	return jsonfile.WriteCompact(path, kept, runRecordMode)
}

// sameData says two results of a test were held to the same data: the same digest of the whole data root and the same
// reads, distinguishing unknown reads from a known empty set.
func sameData(a, b TestResult) bool {
	return a.DataDigest == b.DataDigest && (a.Reads == nil) == (b.Reads == nil) && maps.Equal(a.Reads, b.Reads)
}

// ancestorOf answers whether one commit of the repository at root is a strict ancestor of another, asking git once a
// pair: a result or reach kept at a commit stands over one an older run reports at a commit it descends from, on the
// same data or machine (SQA-660: a re-test on an older commit wrote its passes over the newer landing's). Commits git
// does not know, as a fixture's are, are no ancestors.
func ancestorOf(root string) func(older, newer string) bool {
	asked := map[[2]string]bool{}
	return func(older, newer string) bool {
		if older == "" || newer == "" || older == newer {
			return false
		}
		pair := [2]string{older, newer}
		if answer, known := asked[pair]; known {
			return answer
		}
		_, err := gitCommand(context.Background(), root, "merge-base", "--is-ancestor", older, newer)
		asked[pair] = err == nil
		return err == nil
	}
}

// ReportResults are the top-level tests a run of go test passed, failed and declared inapplicable, by the key their
// results are kept under (PassedTest), the gate's lanes and the re-test alike; a pass is what a claim reads too
// (single-source/claim-record). A test that declared itself inapplicable where it ran is kept as such against what it
// reads, so it is not rerun to skip again until that changes (SQA-672: 11 Linux modeltest tests had run on every
// pass); one declared while its data is re-made says nothing of where it runs, and is not kept.
func ReportResults(report testevidence.GoTestReport) (passed, failed, inapplicable []string) {
	for _, test := range report.TestCosts() {
		switch named := PassedTest(test.Package, test.Name); {
		case strings.Contains(test.Name, "/"):
		case test.Action == "pass":
			passed = append(passed, named)
		case test.Action == "fail":
			failed = append(failed, named)
		}
	}
	for _, entry := range report.ClassifiedSkipped {
		if pkg, test, found := strings.Cut(entry, ": "); found && !strings.Contains(test, "/") && !slices.Contains(report.Remade, entry) {
			inapplicable = append(inapplicable, PassedTest(pkg, test))
		}
	}
	return passed, failed, inapplicable
}
