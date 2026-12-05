package plan

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// TestResult is a test's last result: the commit and external data identity
// the run that ran it read, whether it failed or yielded before finishing, and
// when it ended.
type TestResult struct {
	Commit     string    `json:"commit"`
	DataDigest string    `json:"data_digest,omitzero"`
	Failed     bool      `json:"failed,omitzero"`
	Yielded    bool      `json:"yielded,omitzero"`
	Ended      time.Time `json:"ended"`
}

// testResultsFile keeps each test's last result in the trunk checkout's state, which a landing and a run of the cycle's
// lanes from another checkout write too; it kept passes alone before, which read as results that did not fail.
const testResultsFile = "test_passes.json"

// PassedTest names a test as its result is kept: its package's import path, a space, and its name; a lane run whole
// is kept as LaneTest names it.
func PassedTest(pkg, test string) string { return pkg + " " + test }

// LaneTest names a cycle lane run whole as its result is kept, beside the tests of the lanes run test by test.
func LaneTest(lane string) string { return "cycle lane " + lane }

// ReadTestResults reads each test's last result kept at root, by PassedTest; none where nothing is kept or it cannot
// be read.
func ReadTestResults(root string) map[string]TestResult {
	kept := map[string]TestResult{}
	if jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, testResultsFile), &kept) != nil {
		return map[string]TestResult{}
	}
	return kept
}

// RecordTestResults keeps result as the last result of each test named (PassedTest) at root, as each ends, so a run
// cut short or yielded keeps what it ran (single-source/claim-record, lanes-record). Concurrent writers (a landing
// and a background lane) serialize read-merge-write under the state directory lock (SQA-573).
func RecordTestResults(root string, result TestResult, tests ...string) (err error) {
	if len(tests) == 0 {
		return nil
	}
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	results := ReadTestResults(root)
	for _, test := range tests {
		results[test] = result
	}
	return jsonfile.Write(filepath.Join(root, processlock.StateDirectory, testResultsFile), results, runRecordMode)
}

// LaneTestEntry identifies one test assigned to a cycle lane at a revision:
// Package is the "./dir" package path and Name is the top-level Go test name.
type LaneTestEntry struct {
	Package string `json:"package"`
	Name    string `json:"name"`
}

const laneInventoryFile = "lane_inventory.json"

// ReadLaneInventory returns the revision-bound cycle-lane test inventory stored
// for commit at root, and whether a receipt exists for that commit.
func ReadLaneInventory(root, commit string) (map[string][]LaneTestEntry, bool) {
	if commit == "" {
		return nil, false
	}
	all := map[string]map[string][]LaneTestEntry{}
	if jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, laneInventoryFile), &all) != nil {
		return nil, false
	}
	lanes, ok := all[commit]
	return lanes, ok
}

// RecordLaneInventory binds a cycle lane's discovered tests to commit in
// lane_inventory.json, replacing any older commit's receipt so the file stays
// bounded to the latest commit while older revisions fall back to listing.
func RecordLaneInventory(root, commit, lane string, tests []LaneTestEntry) (err error) {
	if commit == "" || lane == "" {
		return nil
	}
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	lanes, ok := ReadLaneInventory(root, commit)
	if !ok {
		lanes = map[string][]LaneTestEntry{}
	}
	sorted := slices.Clone(tests)
	if sorted == nil {
		sorted = []LaneTestEntry{}
	}
	slices.SortFunc(sorted, func(a, b LaneTestEntry) int {
		return cmp.Or(cmp.Compare(a.Package, b.Package), cmp.Compare(a.Name, b.Name))
	})
	lanes[lane] = sorted
	return jsonfile.Write(filepath.Join(root, processlock.StateDirectory, laneInventoryFile), map[string]map[string][]LaneTestEntry{commit: lanes}, runRecordMode)
}

// FailedLaneTests returns every sorted test in test_passes.json whose latest
// record is a failure (not a yield) and whose test function still exists in
// root when root holds a Go module. Whole-lane failures are returned only when
// no individual failing test is recorded.
func FailedLaneTests(root string) []string {
	results := ReadTestResults(root)
	_, hasModule := os.Stat(filepath.Join(root, "go.mod"))
	checkTree := hasModule == nil
	var tests, lanes []string
	for name, result := range results {
		if !result.Failed || result.Yielded {
			continue
		}
		if strings.HasPrefix(name, "cycle lane ") {
			lanes = append(lanes, name)
			continue
		}
		if checkTree && !testFunctionExists(root, name) {
			continue
		}
		tests = append(tests, name)
	}
	slices.Sort(tests)
	if len(tests) > 0 {
		return tests
	}
	slices.Sort(lanes)
	return lanes
}

func testFunctionExists(root, key string) bool {
	pkg, name, ok := strings.Cut(key, " ")
	if !ok || name == "" {
		return false
	}
	rel := strings.TrimPrefix(pkg, "overgo/")
	dir := filepath.Join(root, filepath.FromSlash(rel))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	needle := []byte("func " + name + "(")
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		data, readErr := os.ReadFile(filepath.Join(dir, entry.Name()))
		if readErr == nil && bytes.Contains(data, needle) {
			return true
		}
	}
	return false
}
