package main

import (
	"context"
	"fmt"
	"io"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// statusFile is where go run ./cmd/loop -status keeps what it last read, in the checkout's process state, and percent
// turns the refused share into the percentage it prints.
const (
	statusFile = "status.json"
	percent    = 100
)

// workStatus is the state of the work in a checkout, as the owner asks for it: the dispatched step or why none is,
// the last commit, the decisions waiting on the owner's answer (an act only the owner takes; one that changes a standing
// rule is the lead's to answer, doctrine-answer) while the other rows run, and the week's pace.
type workStatus struct {
	Read            time.Time    `json:"read"`
	Dispatched      string       `json:"dispatched"`
	LastCommit      string       `json:"last_commit"`
	WaitingForOwner []string     `json:"waiting_for_owner,omitempty"`
	Week            landing.Pace `json:"week"`
	// Day is the day's delivery, the five measures the session start prints too (review-fixes/status-measures).
	Day landing.Delivery `json:"day"`
	// Worklist is the refusals by the rule or test that made each, most first (refusal-advice/worklist).
	Worklist []landing.WorkItem `json:"worklist,omitzero"`
	// Lanes are where each cycle lane stands (lane-passes/do).
	Lanes []laneStanding `json:"lanes,omitzero"`
	// Retest is the newest completed post-commit lanes re-test verdict
	// (slow-tests-after-commit/do).
	Retest *landing.LanesVerdict `json:"retest,omitempty"`
	// RetestRun is the re-test run last begun, which says how a run that reached no verdict ended (SQA-646).
	RetestRun *lanesRun `json:"retest_run,omitempty"`
	// RetestOwes is the commit the re-test is due at with the lanes landings put off that it has not run yet, so testing
	// put off never piles up unseen (status-shows-owed-retests: at 13:00 on 2026-12-06, 367 of 374 GPU tests were owed a
	// run at the code they reached and none showed it).
	RetestOwes *lanesDue `json:"retest_owes,omitempty"`
	// CampaignSize compares the checkout's current written size to the plan's
	// baseline as pressure, never a gate refusal (SQA-595).
	CampaignSize *campaignSizeStatus `json:"campaign_size,omitempty"`
}

type campaignSizeStatus struct {
	Current  plan.CampaignSize `json:"current"`
	Baseline plan.CampaignSize `json:"baseline"`
}

// laneStanding is a cycle lane as the status says it, from the results its tests keep wherever they ran
// (plan.RecordTestResults, lanes-record): how many passed, failed, or yielded, and the newest.
type laneStanding struct {
	Lane       string          `json:"lane"`
	Passed     int             `json:"passed"`
	Failed     int             `json:"failed"`
	Yielded    int             `json:"yielded,omitzero"`
	LastPassed string          `json:"last_passed,omitempty"`
	Newest     plan.TestResult `json:"newest,omitzero"`
}

// laneStandings reads where each of the cycle's declared lanes stands in the
// results kept at root, in the cycle's order, from each lane's own run record
// (plan.LaneTest): a lane that has not finished a run says so, a yielded lane
// is distinguished from a failed lane (SQA-618), and gate test-stage passes
// for the same packages are never counted as a lane run (SQA-608).
func laneStandings(root string) []laneStanding {
	results := plan.ReadTestResults(root)
	var standings []laneStanding
	for _, lane := range landing.CycleLanes(root) {
		standing := laneStanding{Lane: lane.Name}
		if result, ok := results[plan.LaneTest(lane.Name)]; ok {
			switch {
			case result.Yielded:
				standing.Yielded = 1
			case result.Failed:
				standing.Failed = 1
			default:
				standing.Passed = 1
				standing.LastPassed = result.Commit
			}
			standing.Newest = result
		}
		standings = append(standings, standing)
	}
	return standings
}

// String is a lane's standing in a line: how many of its results passed and failed and when the newest was taken,
// whether it yielded before finishing, or that it never ran.
func (standing laneStanding) String() string {
	if standing.Newest.Commit == "" {
		return "lane " + standing.Lane + ": never run"
	}
	if standing.Yielded > 0 {
		return fmt.Sprintf("lane %s: yielded at %.12s, %s", standing.Lane,
			standing.Newest.Commit, standing.Newest.Ended.Local().Format("Jan 2 15:04"))
	}
	return fmt.Sprintf("lane %s: %d passed, %d failed; the newest at %.12s, %s", standing.Lane, standing.Passed, standing.Failed,
		standing.Newest.Commit, standing.Newest.Ended.Local().Format("Jan 2 15:04"))
}

// statusOf is the status of a checkout whose dispatch line, last commit, plan and pace are given.
func statusOf(read time.Time, dispatched, lastCommit string, document plan.Plan, pace landing.Pace) workStatus {
	status := workStatus{Read: read, Dispatched: dispatched, LastCommit: lastCommit, Week: pace}
	for _, decision := range document.Decisions {
		if decision.Answer == "" && decision.IsOwnersAct() {
			status.WaitingForOwner = append(status.WaitingForOwner, decision.ID+": "+decision.Question)
		}
	}
	slices.Sort(status.WaitingForOwner)
	return status
}

// writeStatus reads the status of the checkout at root, keeps it in the process state and says it.
func writeStatus(root string, said io.Writer) error {
	ctx := context.Background()
	dispatch, err := plan.ResolveDispatch(ctx, root, plan.DispatchRequest{})
	dispatched := dispatch.Line
	if err != nil {
		dispatched = "no dispatch: " + err.Error()
	}
	last, err := gitauthority.Query(ctx, root, "log", "-1", "--format=%h %cI %s")
	if err != nil {
		return err
	}
	document, err := plan.Load("")
	if err != nil {
		return err
	}
	now := time.Now()
	pace, err := landing.WeekPace(root, now)
	if err != nil {
		return err
	}
	status := statusOf(now, dispatched, strings.TrimSpace(string(last)), document, pace)
	if status.Day, err = landing.DayDelivery(ctx, root, now, landing.ReportFiling); err != nil {
		return err
	}
	if status.Worklist, err = landing.Worklist(root); err != nil {
		return err
	}
	status.Lanes = laneStandings(root)
	if verdict, ok, err := landing.ReadLanesVerdict(root); err == nil && ok {
		status.Retest = &verdict
	}
	if run, found, err := lastLanesRun(root); err == nil && found {
		status.RetestRun = &run
	}
	if due, completed, err := lanesRecords(filepath.Join(root, processlock.StateDirectory)); err == nil && due.Commit != "" && !(completed.Commit == due.Commit && completed.Passed) {
		// A red run at the commit due leaves owed only what it did not pass (DeferredLanes.Owed).
		if completed.Commit == due.Commit {
			if due.Deferred, err = due.Deferred.Owed(root, due.Commit); err != nil {
				return err
			}
		}
		if due.Commit != completed.Commit || len(due.Deferred) > 0 {
			status.RetestOwes = &due
		}
	}
	if document.Baseline != nil {
		if current, err := plan.MeasureCampaignSize(root); err == nil {
			status.CampaignSize = &campaignSizeStatus{Current: current, Baseline: *document.Baseline}
		}
	}
	path, err := statePath(root, statusFile)
	if err != nil {
		return err
	}
	if err := jsonfile.Write(path, status, clioptions.PrivateFileMode); err != nil {
		return err
	}
	_, err = fmt.Fprintf(said, "dispatched: %s\nlast commit: %s\nwaiting for the owner: %d\nweek: %.1f commits a day, %.0f%% of attempts failed, %.1f idle hours\n",
		status.Dispatched, status.LastCommit, len(status.WaitingForOwner), status.Week.LandingsPerDay, percent*status.Week.RefusedShare, status.Week.IdleHours)
	if err != nil {
		return err
	}
	if _, err = fmt.Fprintln(said, status.Day); err != nil {
		return err
	}
	for _, line := range status.Day.StageWalls.Lines() {
		if _, err := fmt.Fprintln(said, line); err != nil {
			return err
		}
	}
	if overhead := status.Day.OverheadLine(); overhead != "" {
		if _, err := fmt.Fprintln(said, overhead); err != nil {
			return err
		}
	}
	if status.CampaignSize != nil {
		if _, err := fmt.Fprintf(said, "campaign size: %s\n", status.CampaignSize.Current.FormatDelta(status.CampaignSize.Baseline)); err != nil {
			return err
		}
	}
	for _, standing := range status.Lanes {
		if _, err := fmt.Fprintln(said, standing); err != nil {
			return err
		}
	}
	if status.Retest != nil {
		state := "passed"
		switch {
		case status.Retest.IsRed():
			state = "RED (" + status.Retest.Summary() + ")"
		case len(status.Retest.Settled) > 0:
			state = "settled: its failing tests passed since (" + strings.Join(status.Retest.Settled, ", ") + ")"
		}
		if _, err := fmt.Fprintf(said, "re-test at %.12s: %s\n", status.Retest.Commit, state); err != nil {
			return err
		}
	}
	if owes := status.RetestOwes; owes != nil {
		var put []string
		for _, lane := range slices.Sorted(maps.Keys(owes.Deferred)) {
			unit := "packages"
			if !strings.HasPrefix(owes.Deferred[lane][0], "./") {
				unit = "paths"
			}
			put = append(put, fmt.Sprintf("%s %d %s", lane, len(owes.Deferred[lane]), unit))
		}
		owed := "the cycle's lanes"
		if len(put) > 0 {
			owed += " and what landings put off: " + strings.Join(put, ", ")
		}
		if _, err := fmt.Fprintf(said, "re-test owes at %.12s: %s\n", owes.Commit, owed); err != nil {
			return err
		}
	}
	if status.RetestRun != nil && status.RetestRun.String() != "" {
		if _, err := fmt.Fprintf(said, "re-test run: %s\n", status.RetestRun); err != nil {
			return err
		}
	}
	for _, item := range status.Worklist {
		if _, err := fmt.Fprintf(said, "refused by %s: %d (%d in dry runs, %d said its edit); latest: %s\n", item.By, item.Refusals, item.DryRuns, item.Edits, item.Latest); err != nil {
			return err
		}
	}
	return nil
}

// statePath is the file name holds in the process state of the checkout at root, the directory made where it is missing.
func statePath(root, name string) (string, error) {
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return "", err
	}
	return filepath.Join(root, processlock.StateDirectory, name), nil
}
