package plan

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestRecordEachTestResultSerializesConcurrentWriters verifies SQA-573: concurrent
// writers (e.g., a landing and a background cycle lane) serialize their
// read-merge-write under the state directory lock so no recorded pass is lost.
func TestRecordEachTestResultSerializesConcurrentWriters(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	rootTrunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	const writers, perWriter = 16, 8
	start := make(chan struct{})
	var group sync.WaitGroup
	errs := make(chan error, writers*perWriter)
	now, trunk := time.Now(), rootTrunk
	for writer := range writers {
		group.Go(func() {
			<-start
			for item := range perWriter {
				key := PassedTest("overgo/internal/p", fmt.Sprintf("TestW%02dI%02d", writer, item))
				if err := RecordEachTestResult(trunk, map[string]TestResult{key: TestResult{Commit: "abc", Ended: now}}); err != nil {
					errs <- err
				}
			}
		})
	}
	close(start)
	group.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent RecordEachTestResult error: %v", err)
	}
	results := testcheck.Must(ReadTestResults(rootTrunk))(t)
	if len(results) != writers*perWriter {
		t.Fatalf("kept %d of %d concurrent test results; unlocked read-merge-write dropped passes", len(results), writers*perWriter)
	}
}

// TestAnUnreadableRecordFailsLoud holds the records every runner reads to failing loud where they cannot be read
// (SQA-685): a malformed test_passes.json or test_reach.json is an error to read and to record over, and the file is
// left as it was. Read as empty, the next result kept had written over 6,385 entries and turned a red trunk green.
func TestAnUnreadableRecordFailsLoud(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	rootTrunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	results, reach := testcheck.Must(processlock.TestResults.Place(rootTrunk))(t), testcheck.Must(processlock.TestReach.Place(rootTrunk))(t)
	for _, path := range []string{results, reach} {
		testcheck.NoError(t, os.WriteFile(path, []byte("{\"cut short"), 0o600))
	}
	if _, err := ReadTestResults(rootTrunk); err == nil {
		t.Error("a malformed test_passes.json read without an error")
	}
	if _, err := ReadTestReach(rootTrunk); err == nil {
		t.Error("a malformed test_reach.json read without an error")
	}
	if err := RecordEachTestResult(rootTrunk, map[string]TestResult{PassedTest("overgo/internal/p", "TestOne"): TestResult{Commit: "abc"}}); err == nil {
		t.Error("a result was recorded over a malformed test_passes.json")
	}
	if err := RecordTestReaches(rootTrunk, map[string]ExecutedReach{PassedTest("overgo/internal/p", "TestOne"): ExecutedReach{Commit: "abc"}}); err == nil {
		t.Error("a reach was recorded over a malformed test_reach.json")
	}
	for _, path := range []string{results, reach} {
		if kept := string(testcheck.Must(os.ReadFile(path))(t)); kept != "{\"cut short" {
			t.Errorf("%s was written over: %q", path, kept)
		}
	}
	other := t.TempDir()
	if kept, err := ReadTestResults(testcheck.Must(processlock.TrunkOf(t.Context(), other))(t)); err != nil || len(kept) != 0 {
		t.Errorf("no record kept reads %v, %v; want none and no error", kept, err)
	}
}

// TestADeletedTestLeavesTheRecords holds the records of results and reaches to the tests the checkout holds (SQA-749):
// once a test is deleted from its package's files, or its package is gone, the next result or reach kept drops it, and
// the table of function keys drops each function only its reach executed; a test still declared, under any build
// constraint, and one of a package outside the checkout's module stay. The records had kept every deleted test for ever,
// 491 keys and 2.31 MB of test_passes.json and 54 tests of test_reach.json.
func TestADeletedTestLeavesTheRecords(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestKept(t *testing.T) {}\n\nfunc TestDeleted(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "p/elsewhere_windows_test.go", "package p\n\nimport \"testing\"\n\nfunc TestElsewhere(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "gone/gone_test.go", "package gone\n\nimport \"testing\"\n\nfunc TestGone(t *testing.T) {}\n")
	kept, deleted, elsewhere := PassedTest("fixture/p", "TestKept"), PassedTest("fixture/p", "TestDeleted"), PassedTest("fixture/p", "TestElsewhere")
	gone, outside := PassedTest("fixture/gone", "TestGone"), PassedTest("overgo/internal/p", "TestOutside")
	passed := TestResult{Commit: "c", Ended: time.Now()}
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{kept: passed, deleted: passed, elsewhere: passed, gone: passed, outside: passed}))
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{
		kept:    {Commit: "c", Machine: "m", Functions: []string{"p/p.go Kept", "p/p.go Shared"}},
		deleted: {Commit: "c", Machine: "m", Functions: []string{"p/p.go Deleted", "p/p.go Shared"}},
		gone:    {Commit: "c", Machine: "m", Functions: []string{"gone/gone.go Gone"}},
	}))
	testcheck.WriteTextFile(t, root, "p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestKept(t *testing.T) {}\n")
	testcheck.NoError(t, os.RemoveAll(filepath.Join(root, "gone")))
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{kept: TestResult{Commit: "d", Ended: time.Now()}}))
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{kept: {Commit: "d", Machine: "m", Functions: []string{"p/p.go Kept", "p/p.go Shared"}}}))
	results := testcheck.Must(ReadTestResults(trunk))(t)
	for test, want := range map[string]bool{kept: true, elsewhere: true, outside: true, deleted: false, gone: false} {
		if _, held := results[test]; held != want {
			t.Errorf("test_passes.json holds %s: %t; want %t", test, held, want)
		}
	}
	var reaches testReaches
	_, err := jsonfile.DecodeKept(processlock.TestReach.Path(trunk), &reaches)
	testcheck.NoError(t, err)
	if _, held := reaches.Tests[kept]; !held || len(reaches.Tests) != 1 || !slices.Equal(slices.Sorted(slices.Values(reaches.Functions)), []string{"p/p.go Kept", "p/p.go Shared"}) {
		t.Errorf("test_reach.json holds %v with the functions %v; want %s alone, with its own two functions", slices.Collect(maps.Keys(reaches.Tests)), reaches.Functions, kept)
	}
	if functions := slices.Collect(testcheck.Must(ReadTestReach(trunk))(t)[kept].Functions()); !slices.Equal(slices.Sorted(slices.Values(functions)), []string{"p/p.go Kept", "p/p.go Shared"}) {
		t.Errorf("%s reads its functions as %v after the table was compacted", kept, functions)
	}
}

// TestWholeLaneInputsStayTogether checks that incompatible or legacy
// whole-lane records cannot displace a complete bound checkpoint.
func TestWholeLaneInputsStayTogether(t *testing.T) {
	t.Parallel()
	names := []string{"cuda", "models", "journey"}
	key := LaneTest("models")
	entry := func(digest string) keptResult {
		return keptResult{TestResult: TestResult{Commit: "current", Ended: time.Now(), Machine: "device", DataDigest: digest}}
	}
	device := entry("")
	device.Reads = []int{}
	saved := testResults{Tests: map[string]keptResult{LaneTest("cuda"): device, key: entry("input"), LaneTest("journey"): entry("input")}}
	saved.checkpoint(names)
	if saved.Checkpoint.Commit != "current" || saved.Checkpoint.Machine != "device" || !maps.Equal(saved.Checkpoint.Data, map[string]string{"cuda": "", "models": "input", "journey": "input"}) {
		t.Fatalf("checkpoint %+v", saved.Checkpoint)
	}
	for _, change := range []func(*keptResult){
		func(r *keptResult) { r.Machine = "" },
		func(r *keptResult) { r.Machine = "other device" },
		func(r *keptResult) { r.DataDigest = "other data" },
		func(r *keptResult) { r.DataDigest = "" },
		func(r *keptResult) { r.Yielded = true },
		func(r *keptResult) { r.Failed = true },
		func(r *keptResult) { r.Inapplicable = true },
	} {
		saved.Checkpoint.Commit = "previous"
		model := entry("input")
		change(&model)
		saved.Tests[key] = model
		saved.checkpoint(names)
		if saved.Checkpoint.Commit != "previous" {
			t.Fatalf("replaced valid checkpoint with %+v", model)
		}
	}
}
