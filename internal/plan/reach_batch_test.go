package plan

import (
	"os"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestReachesAreKeptInOneWrite holds SQA-690's third part: a landing's lane tests' reaches are kept in one reading and
// one writing of the record, each test's beside the others', and a batch that changes nothing writes nothing. Each test
// had read and written the whole record, about 50 ms a test on the live 7.9 MB record.
func TestReachesAreKeptInOneWrite(t *testing.T) {
	t.Parallel()
	repository := planRepository(t, Plan{Campaign: "batch"})
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), repository))(t)
	head := git(t, repository, "rev-parse", "HEAD")
	reaches := map[string]ExecutedReach{
		PassedTest("overgo/internal/x", "TestOne"):   {Commit: head, Machine: "m", Functions: []string{"internal/x/x.go One", "internal/x/x.go Shared"}},
		PassedTest("overgo/internal/x", "TestTwo"):   {Commit: head, Machine: "m", Functions: []string{"internal/x/x.go Shared"}},
		PassedTest("overgo/internal/y", "TestThree"): {Commit: head, Machine: "m", Spawns: true},
	}
	testcheck.NoError(t, RecordTestReaches(trunk, reaches))
	kept := testcheck.Must(ReadTestReach(trunk))(t)
	for test, reach := range reaches {
		if got := kept[test]; got.Commit != head || got.Spawns != reach.Spawns || len(got.Executed) != len(reach.Functions) {
			t.Errorf("%s kept %+v, want %+v", test, got, reach)
		}
	}
	path := testcheck.Must(processlock.TestReach.Place(trunk))(t)
	written := testcheck.Must(os.Stat(path))(t).ModTime()
	testcheck.NoError(t, os.Chtimes(path, written.Add(-time.Hour), written.Add(-time.Hour)))
	testcheck.NoError(t, RecordTestReaches(trunk, reaches))
	if again := testcheck.Must(os.Stat(path))(t).ModTime(); !again.Equal(written.Add(-time.Hour)) {
		t.Errorf("a batch that changes nothing rewrote the record (modified %s)", again)
	}
}
