package main

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAYieldKeepsTheLanesLastPass holds status to what the re-test keeps after a lane yields (SQA-763): the cuda lane,
// passed whole two hours ago and yielded ten minutes ago, owed 472 of its 494 tests as the re-test read it an hour ago,
// the oldest pass among them a day old. Status says, in its output and in status.json, the lane's last pass beside its
// yield, what it owes, when that was read and the oldest pass among it, and the re-test's debt summed over the lanes.
// It had said "lane cuda: yielded at" alone, the pass erased by the yield, and "re-test owes at <commit>: what is not
// current there" with no count while 494 cuda tests had last passed before two changes to the CUDA driver.
func TestAYieldKeepsTheLanesLastPass(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("kept")
	now := time.Now()
	passed, yielded, read, oldest := now.Add(-2*time.Hour), now.Add(-10*time.Minute), now.Add(-time.Hour), now.Add(-24*time.Hour)
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("cuda"): {Commit: "passedwhole0", Ended: passed}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("cuda"): {Commit: "yieldedthere", Yielded: true, Ended: yielded}}))
	// What the re-test read the lane owes, as it keeps it beside the results.
	path := processlock.TestResults.Path(trunkAt(t, root))
	var record map[string]any
	testcheck.NoError(t, jsonfile.Decode(path, &record))
	record["lanes"] = map[string]any{"cuda": map[string]any{"commit": "yieldedthere", "read": read, "owed": 472, "tests": 494,
		"first_due": "fixture TestDeferred (unknown, no previous result)", "unknown": 1, "skipped": map[string]bool{"fixture TestDeferred": true}, "oldest_pass": map[string]any{"commit": "oldestpassed", "ended": oldest}}}
	testcheck.NoError(t, jsonfile.Write(path, record, clioptions.PrivateFileMode))

	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	at := func(commit string, ended time.Time) string {
		return "at " + commit + ", " + ended.Local().Format("Jan 2 15:04")
	}
	for _, want := range []string{
		"1 passed over for a newer commit",
		"first due fixture TestDeferred (unknown, no previous result)",
		"3 lanes without a current reading",
		"lane cuda: owes 472 of 494 tests at yieldedthere, read 1h0m",
		"the oldest pass among them " + at("oldestpassed", oldest) + "; last passed whole " + at("passedwhole0", passed) +
			"; its last run yielded " + at("yieldedthere", yielded) + "\n",
		"re-test owes 472 tests at yieldedthere, read 1h0m",
		"cuda 472; the oldest pass among them " + at("oldestpassed", oldest) + "\n",
	} {
		if !strings.Contains(said.String(), want) {
			t.Errorf("status after the cuda lane yielded says\n%s\nwant %q", said.String(), want)
		}
	}
	var kept struct {
		Lanes []struct {
			Lane       string `json:"lane"`
			LastPassed string `json:"last_passed"`
			Owes       struct {
				Owed int `json:"owed"`
			} `json:"owes"`
		} `json:"lanes"`
		RetestOwes struct {
			Skipped int            `json:"skipped"`
			Unknown []string       `json:"unknown"`
			Tests   int            `json:"tests"`
			Lanes   map[string]int `json:"lanes"`
		} `json:"retest_owes"`
	}
	testcheck.NoError(t, jsonfile.Decode(processlock.Status.Path(trunkAt(t, root)), &kept))
	found := false
	for _, lane := range kept.Lanes {
		if lane.Lane == "cuda" {
			found = lane.LastPassed == "passedwhole0" && lane.Owes.Owed == 472
		}
	}
	if !found || kept.RetestOwes.Skipped != 1 || len(kept.RetestOwes.Unknown) != 3 || kept.RetestOwes.Tests != 472 || kept.RetestOwes.Lanes["cuda"] != 472 {
		t.Errorf("status.json keeps the lanes %+v and the re-test's debt %+v; want cuda's last pass at passedwhole0 and 472 owed", kept.Lanes, kept.RetestOwes)
	}
}
