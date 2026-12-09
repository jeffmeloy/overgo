package plan

import (
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestRecordTestResultsSerializesConcurrentWriters verifies SQA-573: concurrent
// writers (e.g., a landing and a background cycle lane) serialize their
// read-merge-write under the state directory lock so no recorded pass is lost.
func TestRecordTestResultsSerializesConcurrentWriters(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const writers, perWriter = 16, 8
	start := make(chan struct{})
	var group sync.WaitGroup
	errs := make(chan error, writers*perWriter)
	now := time.Now()
	for writer := range writers {
		group.Go(func() {
			<-start
			for item := range perWriter {
				key := PassedTest("overgo/internal/p", fmt.Sprintf("TestW%02dI%02d", writer, item))
				if err := RecordTestResults(root, TestResult{Commit: "abc", Ended: now}, key); err != nil {
					errs <- err
				}
			}
		})
	}
	close(start)
	group.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent RecordTestResults error: %v", err)
	}
	results := testcheck.Must(ReadTestResults(root))(t)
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
	results, reach := testcheck.Must(processlock.TestResults.Place(root))(t), testcheck.Must(processlock.TestReach.Place(root))(t)
	for _, path := range []string{results, reach} {
		testcheck.NoError(t, os.WriteFile(path, []byte("{\"cut short"), 0o600))
	}
	if _, err := ReadTestResults(root); err == nil {
		t.Error("a malformed test_passes.json read without an error")
	}
	if _, err := ReadTestReach(root); err == nil {
		t.Error("a malformed test_reach.json read without an error")
	}
	if err := RecordTestResults(root, TestResult{Commit: "abc"}, PassedTest("overgo/internal/p", "TestOne")); err == nil {
		t.Error("a result was recorded over a malformed test_passes.json")
	}
	if err := RecordTestReaches(root, map[string]ExecutedReach{PassedTest("overgo/internal/p", "TestOne"): ExecutedReach{Commit: "abc"}}); err == nil {
		t.Error("a reach was recorded over a malformed test_reach.json")
	}
	for _, path := range []string{results, reach} {
		if kept := string(testcheck.Must(os.ReadFile(path))(t)); kept != "{\"cut short" {
			t.Errorf("%s was written over: %q", path, kept)
		}
	}
	other := t.TempDir()
	if kept, err := ReadTestResults(other); err != nil || len(kept) != 0 {
		t.Errorf("no record kept reads %v, %v; want none and no error", kept, err)
	}
}
