package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheDriverWritesItsStatus holds what the owner reads in place of asking for progress: the decisions waiting on
// the owner's answer, those that are an act no session takes and are unanswered (one that changes a standing rule is the
// lead's to answer, doctrine-answer), and the campaign's pace from the gate's runs over the window its plan's baseline
// opens, here, with no plan, the record's first run (no-magic-numbers/delivery: a typed week before): commits a day, the
// share of commit attempts refused, a preflight no attempt, and the hours nothing was in flight, no run open and no
// refused row awaiting the run that followed it, where gaps over a typed hour had counted.
func TestTheDriverWritesItsStatus(t *testing.T) {
	t.Parallel()
	now := time.Date(2026, time.November, 7, 18, 0, 0, 0, time.UTC)
	at := func(hours float64) time.Time { return now.Add(-time.Duration(hours * float64(time.Hour))) }
	run := func(started, ended float64, outcome string) map[string]any {
		return map[string]any{"reference": "row/do", "started": at(started), "ended": at(ended), "outcome": outcome}
	}
	root := t.TempDir()
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	runs := []map[string]any{run(200, 199.9, "landed"), run(50, 49.9, "landed"), run(48, 47.9, "rules"), run(47, 46.95, "preflight"), run(10, 9.9, "landed")}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, "landing_waits.json"), runs, clioptions.PrivateFileMode))
	pace := testcheck.Must(landing.CampaignPace(t.Context(), trunkAt(t, root), now))(t)
	// Between the runs, the refused one's retry the preflight after it, and from the last to now.
	idle := at(50).Sub(at(199.9)) + at(48).Sub(at(49.9)) + at(10).Sub(at(46.95)) + now.Sub(at(9.9))
	perDay := float64(3) / (now.Sub(at(200)).Hours() / (24 * time.Hour).Hours())
	if !pace.Since.Equal(at(200)) || pace.LandingsPerDay != perDay || pace.RefusedShare != float64(1)/float64(4) || pace.IdleHours != idle.Hours() {
		t.Fatalf("the campaign's pace = %+v; want since the first run, 3 commits over 200 hours, 1 of 4 attempts refused and %.2f idle hours", pace, idle.Hours())
	}
	document := plan.Plan{Decisions: []plan.Decision{
		{ID: "push", Question: "Push the release?", OwnersAct: plan.OwnersActPush},
		{ID: "rule", Question: "Change the rule?", Doctrine: true},
		{ID: "loader", Question: "Which loader?", Recommendation: "the view"},
		{ID: "delete", Question: "Delete the duplicate?", OwnersAct: plan.OwnersActDeleteData, Answer: "keep it"},
	}}
	status := statusOf(now, "row / do: the work", "abc123 a commit", document, pace)
	if want := []string{"push: Push the release?"}; !slices.Equal(status.WaitingForOwner, want) || status.Pace != pace || status.Dispatched != "row / do: the work" {
		t.Fatalf("the status = %+v; want the unanswered owner's act waiting for the owner, %v, and the pace", status, want)
	}
}

// TestStatusShowsTheRunningRetestAndMeasurement holds status to saying the runs that hold the machine, in its output and
// in status.json (SQA-754): a re-test whose process runs, with its commit, start, process and how long it has run; one
// that yielded, with why; and the measurement run, as every tool says it (plan.MeasurementRunNotice). A 6h26m re-test
// and a measurement holding the card 90 min were said by nothing on 2026-12-10.
func TestStatusShowsTheRunningRetestAndMeasurement(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("kept")
	start, read := processcontrol.ProcessStart(os.Getpid())
	if !read {
		t.Fatal("this process's start cannot be read")
	}
	began := time.Now().Add(-90 * time.Second)
	lanesPath := testcheck.Must(processlock.LanesRun.Place(trunkAt(t, root)))(t)
	testcheck.NoError(t, jsonfile.Write(lanesPath, lanesRun{Commit: "c7d16c8438c6dcc6", Runner: "fixture", Process: os.Getpid(), Start: start, Began: began}, clioptions.PrivateFileMode))
	measured := testcheck.Must(processlock.MeasurementRun.Place(trunkAt(t, root)))(t)
	testcheck.NoError(t, jsonfile.Write(measured, plan.MeasurementRun{Commit: "fc0a24612d07aaaa", Process: os.Getpid(), ProcessStart: start, Started: began,
		Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	running := fmt.Sprintf("re-test running at c7d16c8438c6 since %s (pid %d, 1m3", began.Format(time.DateTime), os.Getpid())
	if !strings.Contains(said.String(), running) {
		t.Fatalf("status with a re-test running says\n%s\nwant %q", said.String(), running)
	}
	if !strings.Contains(said.String(), "OVERGO MEASUREMENT RUN: measurement run at fc0a24612d07, process ") || !strings.Contains(said.String(), "cells running since") {
		t.Fatalf("status with a measurement running says\n%s\nwant the measurement run", said.String())
	}
	var kept map[string]any
	testcheck.NoError(t, jsonfile.Decode(processlock.Status.Path(trunkAt(t, root)), &kept))
	if retest, _ := kept["retest"].(string); !strings.HasPrefix(retest, "re-test running at c7d16c8438c6") {
		t.Fatalf("status.json keeps the re-test as %q; want it running", kept["retest"])
	}
	if measurement, _ := kept["measurement_run"].(string); !strings.Contains(measurement, "measurement run at fc0a24612d07") {
		t.Fatalf("status.json keeps the measurement run as %q; want it", kept["measurement_run"])
	}

	yielded := landing.RetestYielded + "exit status 76: validate: validate -run: incomplete run: 1 lane(s) did not finish: cycle lane cuda: yielded to the newer commit due 0123456789ab\nthe last of what validate printed"
	testcheck.NoError(t, jsonfile.Write(lanesPath, lanesRun{Commit: "c7d16c8438c6dcc6", Runner: "fixture", Process: os.Getpid(), Start: start, Began: began, Ended: time.Now(), How: yielded}, clioptions.PrivateFileMode))
	said.Reset()
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	if want := "re-test at c7d16c8438c6: stopped incomplete (yielded): exit status 76: validate: validate -run: incomplete run: 1 lane(s) did not finish: cycle lane cuda: yielded to the newer commit due 0123456789ab\n"; !strings.Contains(said.String(), want) {
		t.Fatalf("status after a re-test yielded says\n%s\nwant %q", said.String(), want)
	}

	// From a linked worktree status reads and keeps the trunk's lanes and failures (SQA-796): it had read the worktree's
	// own records, which kept none, and written their empty standings and no failure over the trunk's status.json.
	t.Run("from a linked worktree it keeps the trunk's lane standings and failures", func(t *testing.T) {
		t.Setenv("OVERGO_DATA_ROOT", "")
		repository, key := redTrunk(t)
		head := gitFixture(t, repository, "rev-parse", "HEAD")
		testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, repository), map[string]plan.TestResult{plan.LaneTest("models"): {Commit: head, Ended: time.Now()}}))
		linked := filepath.Join(t.TempDir(), "linked")
		gitFixture(t, repository, "worktree", "add", "-q", "--detach", linked, "HEAD")
		t.Chdir(linked)
		said.Reset()
		testcheck.NoError(t, writeStatus(t.Context(), linked, trunkAt(t, linked), &said))
		var status workStatus
		testcheck.NoError(t, jsonfile.Decode(processlock.Status.Path(trunkAt(t, repository)), &status))
		models := slices.IndexFunc(status.Lanes, func(standing laneStanding) bool { return standing.Lane == "models" })
		if models < 0 || status.Lanes[models].LastPassed != head || !slices.Equal(status.Failing, []string{key}) {
			t.Fatalf("status from a linked worktree kept lanes %+v and failing %v in the trunk's status.json; want the models lane's pass at %.12s and %s failing", status.Lanes, status.Failing, head, key)
		}
	})
}
