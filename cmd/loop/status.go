package main

import (
	"context"
	"fmt"
	"io"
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

// percent turns the refused share into the percentage status prints.
const percent = 100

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
	// Failing are the tests failing on the trunk, which only a change reaching them may land past (landing.FailingTests).
	Failing []string `json:"failing,omitempty"`
	// RetestRun is the re-test run last begun, which says how a run that reached no verdict ended (SQA-646).
	RetestRun *lanesRun `json:"retest_run,omitempty"`
	// Retest is that run as status says it, by how it stood when read: running, with its process and how long, ended
	// without a verdict, yielded and why, or ended with its verdict (lanesRun.said, SQA-754).
	Retest string `json:"retest,omitempty"`
	// MeasurementRun is the measurement run running or last run, as every tool says it (plan.MeasurementRunNotice):
	// status had said nothing of a measurement holding the card 90 min (SQA-754).
	MeasurementRun string `json:"measurement_run,omitempty"`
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
// (plan.RecordEachTestResult, lanes-record): how many passed, failed, or yielded, and the newest.
type laneStanding struct {
	Lane       string          `json:"lane"`
	Passed     int             `json:"passed"`
	Failed     int             `json:"failed"`
	Yielded    int             `json:"yielded,omitzero"`
	LastPassed string          `json:"last_passed,omitempty"`
	Newest     plan.TestResult `json:"newest,omitzero"`
}

// laneStandings reads where each of the declared lanes of the cycle under ctx stands in the
// results kept at root, in the cycle's order, from each lane's own run record
// (plan.LaneTest): a lane that has not finished a run says so, a yielded lane
// is distinguished from a failed lane (SQA-618), and gate test-stage passes
// for the same packages are never counted as a lane run (SQA-608).
func laneStandings(ctx context.Context, root string) ([]laneStanding, error) {
	results, err := plan.ReadTestResults(root)
	if err != nil {
		return nil, err
	}
	var standings []laneStanding
	lanes, err := landing.RetestLanes(ctx, root)
	if err != nil {
		return nil, err
	}
	for _, lane := range lanes {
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
	return standings, nil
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

// writeStatus reads the status of the checkout at root under ctx, keeps it in the process state and says it.
func writeStatus(ctx context.Context, root string, said io.Writer) error {
	dispatch, err := plan.ResolveDispatch(ctx, root, plan.DispatchRequest{}, landing.FailingTests)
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
	if status.Lanes, err = laneStandings(ctx, root); err != nil {
		return err
	}
	if status.Failing, err = landing.FailingTests(ctx, root); err != nil {
		return err
	}
	switch run, found, err := lastLanesRun(root); {
	case err != nil:
		status.Retest = "re-test run: its record cannot be read: " + err.Error()
	case found:
		status.RetestRun, status.Retest = &run, run.said(now)
	}
	status.MeasurementRun = plan.MeasurementRunNotice(root)
	if due, completed, err := lanesRecords(root); err == nil && due.Commit != "" && !(completed.Commit == due.Commit && completed.passed()) {
		status.RetestOwes = &due
	}
	if document.Baseline != nil {
		if current, err := plan.MeasureCampaignSize(root); err == nil {
			status.CampaignSize = &campaignSizeStatus{Current: current, Baseline: *document.Baseline}
		}
	}
	// What it last read is kept in the checkout's process state.
	path, err := processlock.Status.Place(root)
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
	if len(status.Failing) > 0 {
		if _, err := fmt.Fprintf(said, "trunk RED: %d failing at inputs no commit since changed: %s\n", len(status.Failing), strings.Join(status.Failing, ", ")); err != nil {
			return err
		}
	}
	for _, run := range []string{status.Retest, status.MeasurementRun} {
		if run == "" {
			continue
		}
		if _, err := fmt.Fprintln(said, run); err != nil {
			return err
		}
	}
	if owes := status.RetestOwes; owes != nil {
		if _, err := fmt.Fprintf(said, "re-test owes at %.12s: what is not current there\n", owes.Commit); err != nil {
			return err
		}
	}
	return sayWorklist(said, status.Worklist, path)
}

// sayWorklist says the worklist, list, on said, after the lines that say what runs now: each entry more than one
// refusal made, most first, then how many entries one refusal made, which status.json, kept, lists in full. Every
// entry in a line each had printed 784 lines, 720 of them entries one refusal made, and buried the re-test's lines in
// a reader's cut output (SQA-743).
func sayWorklist(said io.Writer, list []landing.WorkItem, kept string) error {
	once := 0
	for _, item := range list {
		if item.Refusals == 1 {
			once++
			continue
		}
		if _, err := fmt.Fprintf(said, "refused by %s: %d (%d in dry runs, %d said its edit); latest: %s\n", item.By, item.Refusals, item.DryRuns, item.Edits, item.Latest); err != nil {
			return err
		}
	}
	if once == 0 {
		return nil
	}
	_, err := fmt.Fprintf(said, "refused once: %d more, listed in %s\n", once, kept)
	return err
}
