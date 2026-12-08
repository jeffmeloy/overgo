package plan

import (
	"fmt"
	"sync"
	"testing"
	"time"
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
	results := ReadTestResults(root)
	if len(results) != writers*perWriter {
		t.Fatalf("kept %d of %d concurrent test results; unlocked read-merge-write dropped passes", len(results), writers*perWriter)
	}
}
