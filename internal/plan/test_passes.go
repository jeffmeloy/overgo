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
// the run that ran it read, whether it failed or yielded before finishing, or
// declared itself inapplicable where it ran, and when it ended. An inapplicable
// result neither failed nor passed: the rule over records keeps it current until
// what it reads changes, so the test is not rerun to skip again, and nothing that
// counts passes counts it (SQA-672).
type TestResult struct {
	Commit string `json:"commit"`
	// Lane is the lane the test ran in, whose reach of a change says whether it reaches the test; a result kept with
	// none, as the gate keeps its passes, is judged by the lane its reader names.
	Lane         string    `json:"lane,omitzero"`
	DataDigest   string    `json:"data_digest,omitzero"`
	Failed       bool      `json:"failed,omitzero"`
	Yielded      bool      `json:"yielded,omitzero"`
	Inapplicable bool      `json:"inapplicable,omitzero"`
	Ended        time.Time `json:"ended"`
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

// ReadTestResults reads each test's last result kept at root, by PassedTest; none where nothing is kept or it cannot
// be read. The trunk checkout keeps them, a landing and a run of the cycle's lanes from another checkout writing them
// too; it kept passes alone before, which read as results that did not fail.
func ReadTestResults(root string) map[string]TestResult {
	kept := map[string]TestResult{}
	if jsonfile.Decode(processlock.TestResults.Path(root), &kept) != nil {
		return map[string]TestResult{}
	}
	return kept
}

// RecordTestResults keeps result as the last result of each test named (PassedTest) at root, as each ends, so a run
// cut short or yielded keeps what it ran (single-source/claim-record, lanes-record), except over a result kept at a
// commit result's descends from, on the same data (ancestorOf). Concurrent writers (a landing and a background lane)
// serialize read-merge-write under the state directory lock (SQA-573).
func RecordTestResults(root string, result TestResult, tests ...string) (err error) {
	if len(tests) == 0 {
		return nil
	}
	lock, err := authoritylock.AcquireContext(context.Background(), root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	results, older := ReadTestResults(root), ancestorOf(root)
	for _, test := range tests {
		if kept, recorded := results[test]; recorded && kept.DataDigest == result.DataDigest && older(result.Commit, kept.Commit) {
			continue
		}
		results[test] = result
	}
	path, err := processlock.TestResults.Place(root)
	if err != nil {
		return err
	}
	return jsonfile.Write(path, results, runRecordMode)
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

// LaneTestEntry identifies one test assigned to a cycle lane at a revision:
// Package is the "./dir" package path and Name is the top-level Go test name.
type LaneTestEntry struct {
	Package string `json:"package"`
	Name    string `json:"name"`
}

// ReadLaneInventory returns the revision-bound cycle-lane test inventory stored
// for commit at root, and whether a receipt exists for that commit.
func ReadLaneInventory(root, commit string) (map[string][]LaneTestEntry, bool) {
	if commit == "" {
		return nil, false
	}
	all := map[string]map[string][]LaneTestEntry{}
	if jsonfile.Decode(processlock.LaneInventory.Path(root), &all) != nil {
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
	path, err := processlock.LaneInventory.Place(root)
	if err != nil {
		return err
	}
	return jsonfile.Write(path, map[string]map[string][]LaneTestEntry{commit: lanes}, runRecordMode)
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
