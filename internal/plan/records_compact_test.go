package plan

import (
	"encoding/json"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheRecordsHoldEachPathOnce holds test_passes.json to each path of the data root its results read, with what its
// passes hold it by, once (SQA-761): a path two passes read appears once in the written record, each pass reads back
// what it read, and once the path changes and both pass again on its new digest, its old digest leaves the record. The
// record had kept each result's reads inline, 37,802 of them over 13,357 paths and digests on 2026-12-10.
func TestTheRecordsHoldEachPathOnce(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	shared, own := "/data/models/shared/model.safetensors", "/data/models/own/config.json"
	one, two := PassedTest("overgo/internal/p", "TestOne"), PassedTest("overgo/internal/p", "TestTwo")
	first := map[string]TestResult{
		one: {Commit: "c", Ended: time.Now(), Reads: map[string]string{shared: "file:1:2"}},
		two: {Commit: "c", Ended: time.Now(), Reads: map[string]string{shared: "file:1:2", own: "file:3:4"}},
	}
	testcheck.NoError(t, RecordEachTestResult(trunk, first))
	written := string(testcheck.Must(os.ReadFile(processlock.TestResults.Path(trunk)))(t))
	if held := strings.Count(written, shared); held != 1 {
		t.Errorf("a path read by two passes appears %d times in the written record; want once:\n%s", held, written)
	}
	for test, result := range testcheck.Must(ReadTestResults(trunk))(t) {
		if !maps.Equal(result.Reads, first[test].Reads) {
			t.Errorf("%s reads back the reads %v; want %v", test, result.Reads, first[test].Reads)
		}
	}
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{
		one: {Commit: "d", Ended: time.Now(), Reads: map[string]string{shared: "file:5:6"}},
		two: {Commit: "d", Ended: time.Now(), Reads: map[string]string{shared: "file:5:6", own: "file:3:4"}},
	}))
	written = string(testcheck.Must(os.ReadFile(processlock.TestResults.Path(trunk)))(t))
	if strings.Count(written, shared) != 1 || strings.Contains(written, "file:1:2") {
		t.Errorf("after the path changed the record holds it %d times and its old digest %t; want once and not:\n%s",
			strings.Count(written, shared), strings.Contains(written, "file:1:2"), written)
	}
}

// TestAnInlineRecordReadsAsItWasKept holds the record kept before its reads were interned (SQA-761) to reading as it
// was written, reads kept, none and empty alike (DataHeld), and to the next result kept writing it in the record's
// shape, a table of reads and the tests, beside what it held.
func TestAnInlineRecordReadsAsItWasKept(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	ended := time.Date(2026, 12, 10, 22, 0, 0, 0, time.UTC)
	inline := map[string]TestResult{
		PassedTest("overgo/internal/p", "TestReads"):   {Commit: "c", Lane: "models", Wall: time.Second, Ended: ended, Reads: map[string]string{"/data/a": "file:1:2", "/data/b": LookedDirectory}},
		PassedTest("overgo/internal/p", "TestBarred"):  {Commit: "c", Ended: ended, Reads: map[string]string{}},
		PassedTest("overgo/internal/p", "TestDigests"): {Commit: "c", DataDigest: "sha256:root", Failed: true, Ended: ended},
		LaneTest("models"): {Commit: "c", Yielded: true, Ended: ended, Reads: map[string]string{"/data/a": "file:1:2"}},
	}
	path := testcheck.Must(processlock.TestResults.Place(trunk))(t)
	testcheck.NoError(t, jsonfile.Write(path, inline, runRecordMode))
	same := func(got, want map[string]TestResult) bool {
		return string(testcheck.Must(json.Marshal(got))(t)) == string(testcheck.Must(json.Marshal(want))(t)) &&
			got[PassedTest("overgo/internal/p", "TestBarred")].Reads != nil && got[PassedTest("overgo/internal/p", "TestDigests")].Reads == nil
	}
	if got := testcheck.Must(ReadTestResults(trunk))(t); !same(got, inline) {
		t.Fatalf("the inline record reads as %+v; want %+v", got, inline)
	}
	added := PassedTest("overgo/internal/p", "TestAdded")
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{added: {Commit: "d", Ended: ended, Reads: map[string]string{"/data/a": "file:1:2"}}}))
	var shape map[string]json.RawMessage
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &shape))
	if keys := slices.Sorted(maps.Keys(shape)); !slices.Equal(keys, []string{"reads", "tests"}) {
		t.Errorf("the record kept after an inline one holds %v at its top; want its table of reads and its tests", keys)
	}
	inline[added] = TestResult{Commit: "d", Ended: ended, Reads: map[string]string{"/data/a": "file:1:2"}}
	if got := testcheck.Must(ReadTestResults(trunk))(t); !same(got, inline) {
		t.Errorf("the record kept after an inline one reads as %+v; want %+v", got, inline)
	}
}

// TestUnifiedEvidenceIdentity keeps partial read and function tables from
// turning missing evidence into a narrower successful run.
func TestUnifiedEvidenceIdentity(t *testing.T) {
	t.Parallel()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	test := PassedTest("overgo/internal/p", "TestDraw")
	if sameData(TestResult{}, TestResult{Reads: map[string]string{}}) {
		t.Error("an unknown data scope matched a run known to read nothing")
	}
	reads := testResults{Reads: [][2]string{{"model", "weights"}}, Tests: map[string]keptResult{test: {Reads: []int{0, 1}}}}
	testcheck.NoError(t, jsonfile.Write(testcheck.Must(processlock.TestResults.Place(trunk))(t), reads, runRecordMode))
	if _, err := ReadTestResults(trunk); err == nil {
		t.Error("pass lost its second input")
	}
	path := testcheck.Must(processlock.TestReach.Place(trunk))(t)
	const draw, edit = "internal/latentimage/h3_draw.go DrawH3", "internal/latentimage/h3_vae.go h3Encode"
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{test: {Commit: "base", Machine: "gpu", Functions: []string{draw, edit}}}))
	reach := testcheck.Must(ReadTestReach(trunk))(t)[test]
	if !slices.Equal(slices.Collect(reach.Functions()), []string{draw, edit}) {
		t.Fatal("coverage changed after replay")
	}
	for _, index := range []int{-1, 1} {
		entry := TestReach{Commit: "base", Machine: "gpu", Build: "draw", Inputs: "recipe", Executed: []int{0, index}}
		kept := testReaches{Functions: []string{"cmd/evaluate/klein_render.go readFlow"}, Tests: map[string]TestReach{test: entry}}
		testcheck.NoError(t, jsonfile.Write(path, kept, runRecordMode))
		if _, err := ReadTestReach(trunk); err == nil {
			t.Error("replay lost its renderer")
		}
		kept.Tests, kept.Cells = nil, map[string]TestReach{"model": entry}
		testcheck.NoError(t, jsonfile.Write(path, kept, runRecordMode))
		if _, err := CellReach(trunk); err == nil {
			t.Error("cell lost its renderer")
		}
	}
}
