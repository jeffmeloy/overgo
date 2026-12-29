package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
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

// workStatus reports dispatch, the latest landing, explicit lead decisions and delivery pace.
type workStatus struct {
	Read          time.Time    `json:"read"`
	Dispatched    string       `json:"dispatched"`
	LastCommit    string       `json:"last_commit"`
	LeadDecisions []string     `json:"lead_decisions,omitempty"`
	Pace          landing.Pace `json:"pace"`
	// Day is the delivery since the last measured milestone, the five measures the session start prints too
	// (review-fixes/status-measures).
	Day landing.Delivery `json:"day"`
	// Worklist is the refusals by the rule or test that made each, most first (refusal-advice/worklist).
	Worklist []landing.WorkItem `json:"worklist,omitzero"`
	// Lanes are where each cycle lane stands (lane-passes/do).
	Lanes        []laneStanding `json:"lanes,omitzero"`
	LastComplete string         `json:"last_complete,omitempty"`
	NextRetest   string         `json:"next_retest"`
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
	// RetestOwes is what the re-test owes: the commit it is due at, and the tests each lane owed as it last read them, so
	// testing put off never piles up unseen (status-shows-owed-retests: at 13:00 on 2026-12-06, 367 of 374 GPU tests were
	// owed a run at the code they reached and none showed it; SQA-763: it had named the commit alone).
	RetestOwes *retestOwes `json:"retest_owes,omitempty"`
	// CampaignSize compares the checkout's current written size to the plan's
	// baseline as pressure, never a gate refusal (SQA-595).
	CampaignSize *campaignSizeStatus `json:"campaign_size,omitempty"`
}

type campaignSizeStatus struct {
	Current  plan.CampaignSize `json:"current"`
	Baseline plan.CampaignSize `json:"baseline"`
	// Unread is why the current size could not be measured, which then compares nothing.
	Unread string `json:"unread,omitempty"`
}

// laneStanding is a cycle lane as the status says it, from what the re-test keeps (plan.RecordResults, lanes-record):
// its last run, its last pass, which the yields and failures after it keep, and what it owed as the re-test last read
// it, with how long ago. Status reads no rule itself: the re-test reads what each lane owes as it starts a run.
type laneStanding struct {
	Lane string `json:"lane"`
	// Last is the lane's last run as its record keeps it (plan.LaneTest): passed, failed or yielded, at its commit.
	Last plan.TestResult `json:"last,omitzero"`
	// LastPassed is the commit of the lane's last pass and LastPassedAt when it ended, which no yield erases
	// (plan.TestResult.LastPassed, SQA-763).
	LastPassed   string    `json:"last_passed,omitempty"`
	LastPassedAt time.Time `json:"last_passed_at,omitzero"`
	// Owes is what the lane owed as the re-test last read it (plan.LaneOwed), and OwesReadAgo how long before the status.
	Owes        *plan.LaneOwed `json:"owes,omitempty"`
	OwesReadAgo time.Duration  `json:"owes_read_ago_ns,omitzero"`
}

// laneStandings reads the last complete revision and all lanes from one record. A test finishing
// between separate reads must not appear both due and newly passed.
func laneStandings(ctx context.Context, trunk processlock.Trunk, complete ...*string) ([]laneStanding, error) {
	now := time.Now()
	results, owed, checkpoint, err := plan.ReadCoverage(trunk)
	if err != nil {
		return nil, err
	}
	for _, revision := range complete {
		*revision = checkpoint.Commit
	}
	var standings []laneStanding
	for _, lane := range landing.RetestLaneNames(ctx) {
		record := results[plan.LaneTest(lane)]
		passed := record.LastPassed()
		standing := laneStanding{Lane: lane, Last: record, LastPassed: passed.Commit, LastPassedAt: passed.Ended}
		if owes, read := owed[lane]; read {
			standing.Owes, standing.OwesReadAgo = &owes, now.Sub(owes.Read).Round(time.Second)
		}
		standings = append(standings, standing)
	}
	slices.SortStableFunc(standings, func(a, b laneStanding) int { return plan.CompareWaited(a.owes(), b.owes()) })
	return standings, nil
}

// owes is what the lane owed as the re-test last read it, nothing where it was not read.
func (standing laneStanding) owes() plan.LaneOwed {
	if standing.Owes == nil {
		return plan.LaneOwed{}
	}
	return *standing.Owes
}

// String is a lane's standing in a line: what it owed as the re-test last read it, the oldest pass among the tests it
// owed, its last pass, and its last run where that was no pass.
func (standing laneStanding) String() string {
	parts := []string{"what it owes is not read yet"}
	if owes := standing.Owes; owes != nil {
		parts[0] = fmt.Sprintf("owes %d of %d tests at %.12s, read %s ago", owes.Owed, owes.Tests, owes.Commit, standing.OwesReadAgo)
		if skipped := len(owes.Skipped); skipped > 0 {
			parts[0] += fmt.Sprintf(", %d passed over for a newer commit", skipped)
		}
		if owes.NeverRun > 0 {
			parts[0] += fmt.Sprintf(", %d never run", owes.NeverRun)
		}
		if owes.Owed > 0 {
			if owes.FirstDue == "" {
				parts[0] += ", due reasons unknown"
			} else {
				parts[0] += ", first due " + owes.FirstDue
				if owes.Unknown > 0 {
					parts[0] += fmt.Sprintf(", %d due for unknown reasons", owes.Unknown)
				}
			}
		}
		switch {
		case owes.Owed > 0 && owes.OldestPass.Commit != "":
			parts[0] += ", the oldest pass among them " + passSaid(owes.OldestPass)
		case owes.Owed > owes.NeverRun:
			parts[0] += ", none of them ever passed"
		}
		if owes.Failing > 0 {
			parts = append(parts, fmt.Sprintf("%d failing at inputs nothing changed since", owes.Failing))
		}
	}
	switch last := standing.Last; {
	case last.Commit == "":
		parts = append(parts, "never run")
	case standing.LastPassed == "":
		parts = append(parts, "never passed whole")
	default:
		parts = append(parts, "last passed whole "+passSaid(plan.Pass{Commit: standing.LastPassed, Ended: standing.LastPassedAt}))
	}
	switch last := standing.Last; {
	case last.Yielded:
		parts = append(parts, "its last run yielded "+passSaid(plan.Pass{Commit: last.Commit, Ended: last.Ended}))
	case last.Failed:
		parts = append(parts, "its last run failed "+passSaid(plan.Pass{Commit: last.Commit, Ended: last.Ended}))
	}
	return "lane " + standing.Lane + ": " + strings.Join(parts, "; ")
}

// passSaid says where and when a run ended: at its commit, on its day and time.
func passSaid(pass plan.Pass) string {
	return fmt.Sprintf("at %.12s, %s", pass.Commit, pass.Ended.Local().Format("Jan 2 15:04"))
}

// retestOwes is what the re-test owes (RetestOwes): the commit it is due at where no run there has passed, and the tests
// each lane owed as the re-test last read them, at the commit of the newest reading and how long ago, with the oldest
// pass among them.
type retestOwes struct {
	Progress   *retestProgress `json:"progress,omitempty"`
	Mixed      bool            `json:"mixed_revisions,omitzero"`
	Unknown    []string        `json:"unknown,omitempty"`
	Skipped    int             `json:"skipped,omitzero"`
	Commit     string          `json:"commit,omitempty"`
	Tests      int             `json:"tests"`
	NeverRun   int             `json:"never_run,omitzero"`
	Lanes      map[string]int  `json:"lanes,omitempty"`
	At         string          `json:"at,omitempty"`
	ReadAgo    time.Duration   `json:"read_ago_ns,omitzero"`
	OldestPass plan.Pass       `json:"oldest_pass,omitzero"`
}

// retestProgress covers one measured revision, which can be older than
// the queued commit. No fraction is available until all lanes report.
type retestProgress struct {
	Current   int           `json:"current"`
	Total     int           `json:"total"`
	Failing   int           `json:"failing"`
	PriorWall time.Duration `json:"prior_wall_ns"`
	Untimed   int           `json:"untimed"`
}

// retestOwesOf is what the re-test owes (retestOwes) by the lanes' standings and the commit due, none where it owes
// nothing: no commit is due that a run has not passed, and no lane owed a test as the re-test last read it.
func retestOwesOf(due string, standings []laneStanding) *retestOwes {
	owes := retestOwes{Commit: due, Lanes: map[string]int{}}
	var progress retestProgress
	complete := true
	var newest time.Time
	for _, standing := range standings {
		lane := standing.Owes
		if lane == nil || due != "" && lane.Commit != due {
			owes.Unknown = append(owes.Unknown, standing.Lane)
		}
		if lane == nil {
			complete = false
			continue
		}
		if lane.Commit == "" || lane.Read.IsZero() {
			complete = false
		}
		if owes.At != "" && lane.Commit != owes.At {
			owes.Mixed = true
		}
		progress.Total += lane.Tests
		progress.Current += lane.Tests - lane.Owed - lane.Failing
		progress.Failing += lane.Failing
		progress.PriorWall += lane.PriorWall
		progress.Untimed += lane.Owed - lane.Timed
		if lane.Owed > 0 {
			owes.Tests += lane.Owed
			owes.Skipped += len(lane.Skipped)
			owes.NeverRun += lane.NeverRun
			owes.Lanes[standing.Lane] = lane.Owed
		}
		if lane.Read.After(newest) {
			newest, owes.At, owes.ReadAgo = lane.Read, lane.Commit, standing.OwesReadAgo
		}
		if pass := lane.OldestPass; lane.Owed > 0 && pass.Commit != "" && (owes.OldestPass.Commit == "" || pass.Ended.Before(owes.OldestPass.Ended)) {
			owes.OldestPass = pass
		}
	}
	if owes.Commit == "" && owes.Tests == 0 && progress.Failing == 0 {
		return nil
	}
	if owes.Mixed {
		owes.At, owes.ReadAgo = "", 0
	} else if complete && progress.Total > 0 {
		owes.Progress = &progress
	}
	return &owes
}

// String is what the re-test owes in a line: the tests each lane owed, the oldest pass among them, and the commit due.
func (owes retestOwes) String() string {
	said := "re-test owes"
	switch {
	case owes.Mixed:
		said += fmt.Sprintf(" %d tests across mixed revisions", owes.Tests)
	case owes.At == "":
		said += " what is not current: no re-test has read what the lanes owe"
	default:
		var lanes []string
		for _, lane := range slices.Sorted(maps.Keys(owes.Lanes)) {
			lanes = append(lanes, fmt.Sprintf("%s %d", lane, owes.Lanes[lane]))
		}
		said += fmt.Sprintf(" %d tests at %.12s, read %s ago", owes.Tests, owes.At, owes.ReadAgo)
		if p := owes.Progress; p != nil {
			said += fmt.Sprintf(", %d/%d current, %d failing", p.Current, p.Total, p.Failing)
			if owes.Tests > 0 {
				if p.Untimed < owes.Tests {
					said += fmt.Sprintf(", %s summed prior time", p.PriorWall.Round(time.Millisecond))
				}
				said += fmt.Sprintf(", %d untimed", p.Untimed)
			}
		}
		if owes.NeverRun > 0 {
			said += fmt.Sprintf(", %d never run", owes.NeverRun)
		}
		if len(lanes) > 0 {
			said += ": " + strings.Join(lanes, ", ")
		}
		if owes.OldestPass.Commit != "" {
			said += "; the oldest pass among them " + passSaid(owes.OldestPass)
		}
	}
	if owes.Commit != "" {
		said += fmt.Sprintf("; due at %.12s", owes.Commit)
	}
	return said
}

// nextRetest gives one action without scheduling a second runner or
// treating an old observation as coverage at a newer revision.
func (status workStatus) nextRetest(due string, readErr error) string {
	switch {
	case len(status.Failing) > 0:
		return "fix " + status.Failing[0]
	case status.RetestRun != nil && status.RetestRun.running():
		return "continue host work while the re-test runs"
	case readErr != nil && !errors.Is(readErr, fs.ErrNotExist):
		return "inspect the unreadable re-test record: " + readErr.Error()
	case due != "" && (status.RetestRun == nil || !status.RetestRun.passed() || status.RetestRun.Commit != due):
		return "go run ./cmd/loop -lanes-revive -after-release"
	default:
		return "continue with go run ./cmd/plan -next"
	}
}

// statusOf is the status of a checkout whose dispatch line, last commit, plan and pace are given.
func statusOf(read time.Time, dispatched, lastCommit string, document plan.Plan, pace landing.Pace) workStatus {
	status := workStatus{Read: read, Dispatched: dispatched, LastCommit: lastCommit, Pace: pace}
	for _, decision := range document.Decisions {
		if decision.Answer == "" && decision.LeadAnswers() {
			status.LeadDecisions = append(status.LeadDecisions, decision.ID+": "+decision.Question)
		}
	}
	slices.Sort(status.LeadDecisions)
	return status
}

// writeStatus reads the status of the checkout at root under ctx, keeps it in the process state and says it.
func writeStatus(ctx context.Context, root string, trunk processlock.Trunk, said io.Writer) error {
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
	pace, err := landing.CampaignPace(ctx, trunk, now)
	if err != nil {
		return err
	}
	status := statusOf(now, dispatched, strings.TrimSpace(string(last)), document, pace)
	if status.Day, err = landing.DayDelivery(ctx, root, now, landing.ReportFiling); err != nil {
		return err
	}
	if status.Worklist, err = landing.Worklist(trunk); err != nil {
		return err
	}
	if err := landing.Repaired(ctx, trunk, status.Worklist); err != nil {
		return err
	}
	if status.Lanes, err = laneStandings(ctx, trunk, &status.LastComplete); err != nil {
		return err
	}
	if status.Failing, err = landing.FailingTests(ctx, trunk); err != nil {
		return err
	}
	switch run, found, err := lastLanesRun(trunk); {
	case err != nil:
		status.Retest = "re-test run: its record cannot be read: " + err.Error()
	case found:
		status.RetestRun, status.Retest = &run, run.said(now)
	}
	status.MeasurementRun = plan.MeasurementRunNotice(trunk)
	// Status reports the last observation. Only a request to run or use
	// the tests resolves current evidence against a later checkout.
	due, completed, err := lanesRecords(trunk)
	status.NextRetest = status.nextRetest(due.Commit, err)
	if err == nil && completed.passed() && completed.Commit != due.Commit {
		status.Retest += fmt.Sprintf(". Coverage at %.12s is checked on request", due.Commit)
	}
	if err != nil || completed.passed() {
		due.Commit = ""
	}
	status.RetestOwes = retestOwesOf(due.Commit, status.Lanes)
	if document.Baseline != nil {
		status.CampaignSize = &campaignSizeStatus{Baseline: *document.Baseline}
		if current, err := plan.MeasureCampaignSize(root); err != nil {
			status.CampaignSize.Unread = err.Error()
		} else {
			status.CampaignSize.Current = current
		}
	}
	// What it last read is kept in the trunk's process state.
	path, err := processlock.Status.Place(trunk)
	if err != nil {
		return err
	}
	if err := jsonfile.Write(path, status, clioptions.PrivateFileMode); err != nil {
		return err
	}
	_, err = fmt.Fprintf(said, "dispatched: %s\nlast commit: %s\nlead decisions: %d\ncampaign since %s (%s): %.1f commits a day, %.0f%% of attempts failed, %.1f idle hours\n",
		status.Dispatched, status.LastCommit, len(status.LeadDecisions), status.Pace.Since.Format(time.DateTime), status.Pace.Opened, status.Pace.LandingsPerDay,
		percent*status.Pace.RefusedShare, status.Pace.IdleHours)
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
	for _, line := range []string{status.Day.OverheadLine(), status.Day.History.String(), status.Day.DeviceHolds.String()} {
		if line == "" {
			continue
		}
		if _, err := fmt.Fprintln(said, line); err != nil {
			return err
		}
	}
	if status.CampaignSize != nil {
		measured := status.CampaignSize.Current.FormatDelta(status.CampaignSize.Baseline)
		if status.CampaignSize.Unread != "" {
			measured = "unmeasured: " + status.CampaignSize.Unread
		}
		if _, err := fmt.Fprintf(said, "campaign size: %s\n", measured); err != nil {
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
		if _, err := fmt.Fprintln(said, owes); err != nil {
			return err
		}
	}
	if status.LastComplete != "" {
		if _, err = fmt.Fprintf(said, "last complete re-test at %.12s\n", status.LastComplete); err != nil {
			return err
		}
	}
	if owes := status.RetestOwes; owes != nil && len(owes.Unknown) > 0 {
		reading := "a current reading"
		if owes.Commit != "" {
			reading = fmt.Sprintf("a reading at %.12s", owes.Commit)
		}
		if _, err = fmt.Fprintf(said, "%d lanes without %s: %s\n", len(owes.Unknown), reading, strings.Join(owes.Unknown, ", ")); err != nil {
			return err
		}
	}
	if _, err = fmt.Fprintln(said, "next for coverage:", status.NextRetest); err != nil {
		return err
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
		if item.Recovered != "" {
			if _, err := fmt.Fprintln(said, item.Recovered); err != nil {
				return err
			}
		}
		if item.Refusals == 1 {
			once++
			continue
		}
		if _, err := fmt.Fprintf(said, "refused by %s: %d (%d in dry runs, %d said its edit; before landing %d changed production, %d tests alone, %d neither); latest: %s\n",
			item.By, item.Refusals, item.DryRuns, item.Edits, item.Production, item.Tests, item.Other, item.Latest); err != nil {
			return err
		}
	}
	if once == 0 {
		return nil
	}
	_, err := fmt.Fprintf(said, "refused once: %d more, listed in %s\n", once, kept)
	return err
}
