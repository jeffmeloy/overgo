package plan

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testevidence"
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

// ReadTestResults reads each test's last result kept at root, by PassedTest; none where nothing is kept, and an error
// where the record cannot be read (jsonfile.DecodeKept). The trunk checkout keeps them, a landing and a run of the cycle's lanes
// from another checkout writing them too; it kept passes alone before, which read as results that did not fail.
func ReadTestResults(root string) (map[string]TestResult, error) {
	kept := map[string]TestResult{}
	if _, err := jsonfile.DecodeKept(processlock.TestResults.Path(root), &kept); err != nil {
		return nil, err
	}
	return kept, nil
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
	results, err := ReadTestResults(root)
	if err != nil {
		return err
	}
	older := ancestorOf(root)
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

// FailedLaneTests returns every sorted test in test_passes.json whose latest
// record is a failure (not a yield) and whose test function still exists in
// root when root holds a Go module. Whole-lane failures are returned only when
// no individual failing test is recorded.
func FailedLaneTests(root string) ([]string, error) {
	results, err := ReadTestResults(root)
	if err != nil {
		return nil, err
	}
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
		return tests, nil
	}
	slices.Sort(lanes)
	return lanes, nil
}

func testFunctionExists(root, key string) bool {
	pkg, name, ok := strings.Cut(key, " ")
	if !ok || name == "" {
		return false
	}
	rel := strings.TrimPrefix(pkg, "overgo/")
	dir := filepath.Join(root, filepath.FromSlash(rel))
	// A directory gone holds no test; one that cannot be read is taken as holding it, so its failure is not dropped.
	entries, err := os.ReadDir(dir)
	if err != nil {
		return !errors.Is(err, fs.ErrNotExist)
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
