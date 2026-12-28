package landing

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/plan"
	"overgo/internal/planverify"
	"overgo/internal/processcontrol"
	"overgo/internal/testevidence"
	"overgo/internal/textcheck"
)

// History is what a window of the trunk's records says against the zero targets of the campaign's close
// (linux-close/close: no refusal put down to anything but the change it stopped, a re-test verdict for every commit, a
// named test for every red one, no rerun without an input change), read from Git, the gate's run and refusal records
// and the re-test runners' log, writing nothing (linux-evidence/history). Each event is classed once. What a record
// proves broken is named, since a close cannot take back what has happened, only certify what runs now; what no
// record can tell apart is counted as unknown, never as holding; and the hours each cause lost are counted once, by
// the run that lost them.
type History struct {
	// Refused counts the window's refused gate runs, commit attempts and preflights alike, by the cause each is put
	// down to (refusalCause), and Lost the hours lost by cause: each refused run's wall, and each re-test run's that
	// ended red or reached no verdict, by how it ended (lostTo).
	Refused map[string]int     `json:"refused_by_cause,omitempty"`
	Lost    map[string]float64 `json:"lost_hours_by_cause,omitempty"`
	// Unrelated names the refusals put down to something other than the change they stopped (unrelatedCauses).
	Unrelated []string `json:"unrelated_refusals,omitempty"`
	// Retries counts the runs that followed a refused run of a row they share, with no run of it passing between them,
	// by what changed between the two: the tree and the trunk they ran at differ (changed) or not (unchanged), a run kept
	// neither (unknown, every record from before runs kept their inputs), or the refusal followed was put down to a cause
	// outside the change ("after <cause>"), whose time it is. Reruns names the unchanged ones.
	Retries map[string]int `json:"retries,omitempty"`
	Reruns  []string       `json:"reruns_without_an_input_change,omitempty"`
	// Undo counts the landed commits that change more than the plan by what their messages say the undo run proved
	// (undoProof); NoEvidence names those whose undo failed before a test asserted anything.
	Undo       map[string]int `json:"undo,omitempty"`
	NoEvidence []string       `json:"undo_without_evidence,omitempty"`
	// Unlanded names the commits no landed run of the trunk's record names, since it named the commits its runs landed
	// as: nothing the gate checked speaks for them. Unrecorded counts those from before, of which it says nothing.
	Unlanded   []string `json:"commits_no_landing_names,omitempty"`
	Unrecorded int      `json:"commits_before_landings_were_named,omitempty"`
	// Retests counts the re-test runs by how each ended. Unverdicted names the commits that change more than the plan
	// that no re-test verdict at or after them settles; Unnamed the red runs that name no failing test; Unasserted the
	// failing tests whose output shows no assertion failing (ended from outside, timed out or crashed). PackageReach
	// counts the tests a re-test began again by its package reach, which no record shows an input change for, not those
	// it owed and never reached, and FailedAgain names those of them whose last result was a failure.
	Retests     map[string]int `json:"retests,omitempty"`
	Unverdicted []string       `json:"commits_without_a_retest_verdict,omitempty"`
	Unnamed     []string       `json:"reds_naming_no_test,omitempty"`
	Unasserted  []string       `json:"reds_without_an_assertion,omitempty"`
	// EarlierFailures names unchanged failures that stopped a re-test before it ran a test.
	EarlierFailures []string `json:"earlier_failures,omitempty"`
	PackageReach    int      `json:"reruns_by_package_reach,omitempty"`
	FailedAgain     []string `json:"failed_tests_rerun_by_package_reach,omitempty"`
	// RetestHours are the walls of the window's re-test runs, however each ended, and EmptyHours those of the window's
	// runs that completed no verdict: refused gate runs put down to a cause outside their change or to none known, and
	// re-test runs that yielded (SQA-805's churn) or ended without a verdict. A run that landed, one refused for its
	// change, and a re-test that passed or did not pass completed one.
	RetestHours float64 `json:"retest_hours,omitempty"`
	EmptyHours  float64 `json:"empty_hours,omitempty"`
	// Current is what the window says from its certification boundary on (CertifiedSince), counted again by the same
	// rules: the newest measurement run's start, where it falls after the window opened (CampaignHistory), the cycle a
	// campaign's close certifies.
	// What came before is history the close reports, and what came since is behaviour it certifies by the zero targets
	// (Violations): a close cannot take back what has happened (linux-evidence/audit). None where no run started in the
	// window.
	Current        *History  `json:"current,omitempty"`
	CertifiedSince time.Time `json:"certified_since,omitzero"`
}

// certify counts again, from boundary on, what classify read of the window (History.Current): the gate's runs, the
// refusals recorded of them, the re-test runs, and the window's commits from boundary on.
func (history *History) certify(boundary time.Time, runs []spent, refusals []Refusal, retests []retestLogRun, commits []historyCommit) {
	current := History{}
	current.classify(boundary, runs, refusals, retests, slices.DeleteFunc(slices.Clone(commits), func(commit historyCommit) bool { return commit.at.Before(boundary) }))
	history.Current, history.CertifiedSince = &current, boundary
}

// Violations are what the history proves against the zero targets of a campaign's close (linux-close/close), each
// named: refusals put down to something other than the change they stopped, commits no re-test verdict settles, red
// runs that name no failing test, failures no assertion shows, reruns without an input change, and failed tests a
// re-test began again by its package reach, which no record shows an input change for.
func (history History) Violations() []string {
	var violations []string
	for _, listed := range []struct {
		what  string
		items []string
	}{
		{"an unrelated refusal", history.Unrelated}, {"a commit without a re-test verdict", history.Unverdicted}, {"a red re-test naming no test", history.Unnamed},
		{"a failure with no assertion", history.Unasserted}, {"a rerun without an input change", history.Reruns}, {"a failed test run again by its package reach", history.FailedAgain},
	} {
		for _, item := range listed.items {
			violations = append(violations, listed.what+": "+item)
		}
	}
	return violations
}

// The causes a refused run, or a re-test run that lost its time, is put down to: the change it stopped, or something
// else (sqa.md: every refusal, rerun and redo is classed as caused by the change it stopped or by something else, and
// the second count is the system's defect). A cause no record names is unknown.
const (
	causeSetup       = "setup"
	causeAutomation  = "automation"
	causeChange      = "change"
	causeInterrupted = "interrupted"
	causeMachine     = "machine"
	causeRed         = "earlier failure"
	causeTrunk       = "trunk moved"
	causeRequest     = "request"
	causeRetestRed   = "re-test red"
	causeUnasserted  = "no assertion"
	causeUnknown     = "unknown"
)

// unrelatedCauses are the causes outside the change a refusal stopped: a run ended without finishing, the machine, a
// red trunk, a trunk that moved under the change, and a landing asking what the plan or the gate refuses.
var unrelatedCauses = []string{causeInterrupted, causeMachine, causeRed, causeTrunk, causeRequest, causeSetup, causeAutomation}

// saidCauses are the causes a refusal's text names, each by the phrase its producer says it with, so a phrase changes
// in one place and a record the table cannot read stays unknown.
var saidCauses = []struct{ phrase, cause string }{
	{endedUnfinished, causeInterrupted},
	{runtimeSetup, causeSetup},
	{trunkRed, causeRed},
	{redRetestRetired, causeRed},
	{writtenOn, causeTrunk},
	{notOpenStep, causeRequest},
	{plan.DispatchWithheld, causeAutomation},
	{planOnlyUnchanged, causeRequest},
	{creditsCoAuthor, causeRequest},
	{removedUnlanded, causeRequest},
}

// redRetestRetired opens the gate's refusal of a change while the newest re-test was red, from slow-tests-after-commit
// (5661b0208) until red-from-records (69b1903cc) refused by trunkRed instead: the records of those days hold it.
const redRetestRetired = "post-commit re-test at "

// refusalCause is the cause a refusal is put down to: one its text names (saidCauses); the machine, for a cause the
// gate named outside the change; unknown where the gate refused before or after its stages for a reason none of those
// names, or a stage that runs tests refused naming no failure; and otherwise the change, which the stage judged.
func refusalCause(refusal Refusal) string {
	for _, said := range saidCauses {
		if strings.Contains(refusal.Cause, said.phrase) {
			return said.cause
		}
	}
	switch {
	case refusal.External != "":
		return causeMachine
	case refusal.Class == gateClass || testStage(refusal.Class) && !namesFailure(refusal):
		return causeUnknown
	}
	return causeChange
}

// namesFailure says a refusal names what failed in it: the assertion that leads its cause, the failed tests its stage
// listed, or a test or package that made it beside its stage (madeBy), which a cause cut short still keeps.
func namesFailure(refusal Refusal) bool {
	return strings.HasPrefix(refusal.Cause, editSaid) || strings.Contains(refusal.Cause, testevidence.FailedTests) ||
		slices.ContainsFunc(refusal.By, func(by string) bool { return by != refusal.Class })
}

// testStage says the stage named runs tests, whose refusal speaks for the change only where it names what failed.
func testStage(name string) bool {
	return slices.ContainsFunc((&landing{}).checks(), func(check check) bool { return check.name == name && check.tests })
}

// classify reads the window from since into the history: the gate's runs (raw as the record keeps them) with the
// refusals recorded of them, the re-test runs and the window's commits, newest first.
// Delivery reuses the landing index for trial costs and candidate identities.
func (history *History) classify(since time.Time, runs []spent, refusals []Refusal, retests []retestLogRun, commits []historyCommit) map[string]*spent {
	refusals = append(slices.Clone(refusals), killedRefusals(runs, refusals)...)
	runs = settled(slices.Clone(runs))
	slices.SortStableFunc(runs, func(a, b spent) int { return a.Started.Compare(b.Started) })
	history.gateRuns(since, runs, refusals)
	history.retests(since, retests, commits)
	return history.landings(runs, commits)
}

// gateRuns classes each refused run of the window by its cause, and each run that followed a refused run of a row it
// shares by what changed between them; a row's refusals count until a run of it lands or passes its dry run, so the
// landing after a passing dry run is no second retry of the refusal before it (SQA-815).
func (history *History) gateRuns(since time.Time, runs []spent, refusals []Refusal) {
	recorded := map[string]Refusal{}
	for _, refusal := range refusals {
		recorded[runKey(refusal.Reference, refusal.RunStarted)] = refusal
	}
	causeOf := func(run spent) (Refusal, string) {
		refusal, found := recorded[runKey(run.Reference, run.Started)]
		switch {
		case found:
			return refusal, refusalCause(refusal)
		case run.Outcome == outcomeConflict:
			return refusal, causeTrunk
		}
		return refusal, causeUnknown
	}
	refused := map[string]spent{}
	for _, run := range runs {
		window := !run.Started.Before(since)
		if earlier, found := lastRefused(refused, run.Reference); found && window {
			_, after := causeOf(earlier)
			history.retry(run, earlier, after)
		}
		switch run.Outcome {
		case outcomeLanded, outcomePreflight:
			for _, row := range referenceRows(run.Reference) {
				delete(refused, row)
			}
		default:
			for _, row := range referenceRows(run.Reference) {
				refused[row] = run
			}
			if window {
				refusal, cause := causeOf(run)
				history.refused(run, refusal, cause)
			}
		}
	}
}

// runKey names a gate run by its reference and its start, as a refusal names the run that made it.
func runKey(reference string, started time.Time) string {
	return fmt.Sprintf("%s@%d", reference, started.UnixNano())
}

// lastRefused is the latest refused run of a row the reference names, among those not landed since.
func lastRefused(refused map[string]spent, reference string) (spent, bool) {
	var latest spent
	found := false
	for _, row := range referenceRows(reference) {
		if run, held := refused[row]; held && (!found || run.Started.After(latest.Started)) {
			latest, found = run, true
		}
	}
	return latest, found
}

// refused counts a refused run under its cause, with its wall, naming it where the cause is outside its change.
func (history *History) refused(run spent, refusal Refusal, cause string) {
	history.Refused = counted(history.Refused, cause)
	history.lostTo(cause, run.Ended.Sub(run.Started))
	if cause != causeChange {
		history.EmptyHours += run.Ended.Sub(run.Started).Hours()
	}
	if !slices.Contains(unrelatedCauses, cause) {
		return
	}
	kind := ""
	if run.Kind == kindPreflight {
		kind = " (dry run)"
	}
	said, _, _ := strings.Cut(refusal.Cause, "\n")
	history.Unrelated = append(history.Unrelated, fmt.Sprintf("%s %s%s, %s: %s", run.Started.Format(time.DateTime), run.Reference, kind, cause, cmp.Or(said, run.Outcome)))
}

// passedAfter requires positive stage evidence on the same inputs. Older
// records only establish that a stage passed when the entire run succeeded.
func (run spent) passedAfter(earlier spent) bool {
	if run.Tree == "" || run.Base == "" || run.Tree != earlier.Tree || run.Base != earlier.Base ||
		earlier.Ended.IsZero() || run.Started.Before(earlier.Ended) || run.Reference != earlier.Reference {
		return false
	}
	stage := earlier.Outcome
	switch stage {
	case "test", "verify":
	case "invariants":
		// A preflight includes host suites in addition to the whole-tree tests.
		if run.Kind != earlier.Kind {
			return false
		}
	case "lanes":
		if len(run.LaneWalls) == 0 {
			return false
		}
	default:
		return false
	}
	if len(run.PassedStages) > 0 {
		return slices.Contains(run.PassedStages, stage)
	}
	_, ran := run.Stages[stage]
	return ran && (run.Outcome == outcomeLanded || run.Outcome == outcomePreflight)
}

// recoveryNotes names the tests in the failed stage even when the worklist
// rolls several failures into a single package entry.
func recoveryNotes(matching []spent, refusals []Refusal) map[string]string {
	notes := map[string]string{}
	if len(matching) == 0 {
		return notes
	}
	failed := map[string]string{}
	for _, run := range matching {
		failed[runKey(run.Reference, run.Started)] = run.Outcome
	}
	for _, refusal := range refusals {
		stage, ok := failed[runKey(refusal.Reference, refusal.RunStarted)]
		if !ok || stage != refusal.Class {
			continue
		}
		_, summary, _ := strings.Cut(refusal.Cause, testevidence.FailedTests)
		tests, _ := testevidence.SummaryTests(summary)
		for _, by := range rolledUp(tests) {
			var named []string
			for _, test := range tests {
				if test == by || strings.HasPrefix(test, by+testNamed) {
					named = append(named, test)
				}
			}
			notes[by] = fmt.Sprintf("%s passed on the same tree and base after failing %s", stage, strings.Join(named, ", "))
		}
	}
	return notes
}

// retry classes a run that followed earlier, a refused run of a row it shares, put down to after.
func (history *History) retry(run, earlier spent, after string) {
	switch {
	case slices.Contains(unrelatedCauses, after):
		history.Retries = counted(history.Retries, "after "+after)
	case run.Tree == "" || earlier.Tree == "":
		history.Retries = counted(history.Retries, causeUnknown)
	case run.Tree == earlier.Tree && run.Base == earlier.Base:
		history.Retries = counted(history.Retries, "unchanged")
		history.Reruns = append(history.Reruns, fmt.Sprintf("%s %s ran tree %.12s on %.12s again, refused there at %s by %s",
			run.Started.Format(time.DateTime), run.Reference, run.Tree, run.Base, earlier.Started.Format(time.DateTime), earlier.Outcome))
	default:
		history.Retries = counted(history.Retries, "changed")
	}
}

// lostTo adds a wall to the hours lost to cause.
func (history *History) lostTo(cause string, wall time.Duration) {
	if history.Lost == nil {
		history.Lost = map[string]float64{}
	}
	history.Lost[cause] += wall.Hours()
}

// counted is counts with one more of key.
func counted(counts map[string]int, key string) map[string]int {
	if counts == nil {
		counts = map[string]int{}
	}
	counts[key]++
	return counts
}

// historyCommit is a commit of the window: its hash, when it was committed, its message and whether it changes the plan
// alone.
type historyCommit struct {
	hash, body string
	at         time.Time
	planOnly   bool
}

// said is the commit as a list names it: its short hash and its subject.
func (commit historyCommit) said() string {
	subject, _, _ := strings.Cut(commit.body, "\n")
	return fmt.Sprintf("%.12s %s", commit.hash, subject)
}

// landings classes each commit of the window: of those that change more than the plan, what their message says the
// undo run proved; and one no landed run names, since the record named the commits its runs landed as (Unrecorded
// counts those from before, of which the record can say nothing).
func (history *History) landings(runs []spent, commits []historyCommit) map[string]*spent {
	landed := map[string]*spent{}
	var named time.Time
	for i := range runs {
		run := &runs[i]
		if run.Outcome == outcomeLanded && run.Commit != "" {
			landed[run.Commit] = run
			if named.IsZero() || run.Started.Before(named) {
				named = run.Started
			}
		}
	}
	for _, commit := range commits {
		if !commit.planOnly {
			proof := undoProof(commit.body)
			history.Undo = counted(history.Undo, proof)
			if proof == undoNoEvidence {
				history.NoEvidence = append(history.NoEvidence, commit.said())
			}
		}
		switch {
		case landed[commit.hash] != nil:
		case named.IsZero() || commit.at.Before(named):
			history.Unrecorded++
		default:
			history.Unlanded = append(history.Unlanded, commit.said())
		}
	}
	return landed
}

// What a landing's undo run proved, as its message says (undoProof).
const (
	undoAssertion  = "assertion"
	undoNoEvidence = "no evidence"
	undoUnrecorded = "unrecorded"
)

// undoProof is what a landing's message says its undo run proved, the weakest of its checks: no evidence where one
// failed before a test asserted anything (said so since undo-every-check, and before it a failure that was not on an
// assertion), or the trailer says so; an assertion where one failed on one; otherwise the rule by which none ran
// (including the historical exemption for net deletions). A message with none of these is unrecorded.
func undoProof(body string) string {
	if strings.Contains(body, "\n"+undoEvidenceTrailer+": none") {
		return undoNoEvidence
	}
	_, section, _ := strings.Cut(body, undoSection+"\n")
	section, _, _ = strings.Cut(section, "\n\n")
	proof := ""
	for line := range strings.Lines(section) {
		_, failure, failed := strings.Cut(line, undoFails)
		_, exempt, none := strings.Cut(line, undoExempt)
		switch {
		case strings.Contains(line, undoBeforeAssertion) || failed && !strings.HasPrefix(failure, planverify.ErrAssertion.Error()):
			return undoNoEvidence
		case failed:
			proof = undoAssertion
		case none && proof == "":
			proof = undoExempt + strings.TrimSpace(exempt)
		}
	}
	return cmp.Or(proof, undoUnrecorded)
}

// AssertionChecks returns the exact checks that caught a restoration to
// parent. Keep the whole batch out if any of its checks lacks evidence.
func AssertionChecks(body, parent string) []string {
	if len(parent) < 12 || undoProof(body) != undoAssertion {
		return nil
	}
	_, section, _ := strings.Cut(body, undoSection+"\n")
	section, _, _ = strings.Cut(section, "\n\n")
	var checks []string
	for line := range strings.Lines(section) {
		change, failure, ok := strings.Cut(line, undoFails)
		_, check, bound := strings.Cut(change, " restored to "+parent[:12]+", ")
		if !ok || !strings.HasPrefix(failure, planverify.ErrAssertion.Error()) || !bound || check == "" {
			return nil
		}
		checks = append(checks, check)
	}
	return checks
}

// retestLogRun is one run of the re-test as its runners' log says it (readRetests): the commit it ran at, when it began
// and when it ended where its log says so (none for a run the next one's start cut off), how it ended and after how
// long, the tests that passed, those that failed with their walls, the failed tests whose assertion its output shows,
// and the tests it began again by their package reach (reran). A test passed where its package passed after it began,
// so one the run's stop or end cut off passed nothing; and a test its package reach owes is run again once it begins,
// so an owe the run never reached is no rerun (SQA-815). Owed holds those not begun yet, and running, by package, those
// begun whose package has not ended.
type retestLogRun struct {
	commit       string
	began        time.Time
	ended        time.Time
	how          string
	wall         time.Duration
	cardWait     time.Duration
	unknownWaits int
	passed       []string
	failed       map[string]string
	standing     []string
	asserted     []string
	reran        []string
	owed         []string
	running      map[string][]string
}

// readRetests reads the re-test runs the runners' log at path holds, oldest first: each from the line of its start to
// the line of its end (RetestBeganLine, RetestEndedLine); one whose runner left no end before the next began reached no
// verdict, and one the log leaves open runs or died, which the runner's record says, and is left out. A log never
// written holds none.
func readRetests(path string) ([]retestLogRun, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var runs []retestLogRun
	var open *retestLogRun
	for line := range strings.Lines(string(data)) {
		line = strings.TrimRight(line, "\n")
		at, said, timed := retestSaid(line)
		if commit, began := strings.CutPrefix(said, retestBegan); timed && began {
			if open != nil {
				open.how = RetestWithoutVerdict
				runs = append(runs, *open)
			}
			open = &retestLogRun{commit: fmt.Sprintf("%.12s", commit), began: at, failed: map[string]string{}, running: map[string][]string{}}
			continue
		}
		if ended, closing := strings.CutPrefix(said, retestEnded); timed && closing && open != nil && strings.HasPrefix(ended, open.commit+" ") {
			if open.how, open.wall, err = retestHow(strings.TrimPrefix(ended, open.commit+" ")); err != nil {
				return nil, fmt.Errorf("the re-test log %s: %w", path, err)
			}
			open.ended = at
			runs = append(runs, *open)
			open = nil
			continue
		}
		if open != nil {
			open.read(line)
		}
	}
	return runs, nil
}

// retestSaid parts a line the loop says with the moment it says it at from what it says, as RetestBeganLine and
// RetestEndedLine write it.
func retestSaid(line string) (time.Time, string, bool) {
	rest, found := strings.CutPrefix(line, loopSays)
	if !found || len(rest) <= len(time.DateTime) {
		return time.Time{}, "", false
	}
	at, err := time.ParseInLocation(time.DateTime, rest[:len(time.DateTime)], time.Local)
	return at, strings.TrimPrefix(rest[len(time.DateTime):], " "), err == nil
}

// retestHow parts how a run ended from the wall RetestEndedLine says after it, a whole number of seconds as a Duration
// writes it (retestWall); a line from before it said one has none, whatever words follow its last "after".
func retestHow(said string) (string, time.Duration, error) {
	at := strings.LastIndex(said, retestAfter)
	if at < 0 || !retestWall(said[at+len(retestAfter):]) {
		return said, 0, nil
	}
	wall, err := time.ParseDuration(said[at+len(retestAfter):])
	if err != nil {
		return "", 0, fmt.Errorf("the wall of %q: %w", said, err)
	}
	return said[:at], wall, nil
}

// retestWall says text is a wall as RetestEndedLine writes it, rounded to the second: whole hours and minutes where it
// has them, then whole seconds.
func retestWall(text string) bool {
	for _, unit := range []string{"h", "m"} {
		if count, rest, found := strings.Cut(text, unit); found && textcheck.Only(count, textcheck.Digits) {
			text = rest
		}
	}
	seconds, found := strings.CutSuffix(text, "s")
	return found && textcheck.Only(seconds, textcheck.Digits)
}

// read takes one line the run's log holds between its start and its end: a test it begins or one that failed, as go
// test's actions name them where the lane watch prints them (run, fail), a package's end with its wall
// (testevidence.PackageProgress), a list of failed tests (testevidence.FailedTests), a test's failed assertion as go
// test prints it, and a test it owes by its package reach (OwedByPackageReach), which the lane says before its tests.
func (run *retestLogRun) read(line string) {
	if _, turn, took := strings.Cut(line, " took the turn "+processcontrol.CardTurnPrefix); took {
		if _, wall, timed := strings.Cut(turn, retestAfter); timed {
			if waited, err := time.ParseDuration(wall); err != nil || waited < 0 {
				run.unknownWaits++
			} else {
				run.cardWait += waited
			}
		}
	}
	action, rest, _ := strings.Cut(line, "\t")
	pkg, rest, _ := strings.Cut(rest, "\t")
	test, said, four := strings.Cut(rest, "\t")
	named := four && strings.HasPrefix(test, "Test")
	_, notWall := time.ParseDuration(test)
	switch key := pkg + " " + test; {
	case named && action == "run":
		run.running[pkg] = append(run.running[pkg], key)
		if owed := slices.Index(run.owed, key); owed >= 0 {
			run.owed = slices.Delete(run.owed, owed, owed+1)
			run.reran = append(run.reran, key)
		}
	case named && action == "fail":
		run.failed[key] = said
	case !four && notWall == nil && slices.Contains([]string{"pass", "fail", "skip"}, action):
		if action == "pass" {
			run.passed = append(run.passed, run.running[pkg]...)
		}
		delete(run.running, pkg)
	case strings.HasPrefix(line, "validate -run: cycle lane ") && strings.HasSuffix(line, ": "+StandingFailure):
		_, tests, found := strings.Cut(strings.TrimSuffix(line, ": "+StandingFailure), " does not run ")
		if found {
			for key := range strings.SplitSeq(tests, ", ") {
				if pkg, test, named := strings.Cut(key, " "); named && pkg != "" && strings.HasPrefix(test, "Test") {
					run.standing = append(run.standing, key)
				}
			}
		}
	case strings.HasPrefix(strings.TrimSpace(line), goTestFailed):
		name, _, _ := strings.Cut(strings.TrimPrefix(strings.TrimSpace(line), goTestFailed), " ")
		run.asserted = append(run.asserted, name)
	case strings.Contains(line, testevidence.FailedTests):
		_, listed, _ := strings.Cut(line, testevidence.FailedTests)
		failed, _ := testevidence.SummaryTests(listed)
		for _, name := range failed {
			key := strings.Replace(name, ": ", " ", 1)
			run.failed[key] = cmp.Or(run.failed[key], "?")
		}
	default:
		if _, owed, found := strings.Cut(line, owesSaid); found {
			if key, _, reached := strings.Cut(owed, byPackageReach); reached {
				run.owed = append(run.owed, key)
			}
		}
	}
}

// goTestFailed opens the line go test prints as a test fails on what it asserted.
const goTestFailed = "--- FAIL: "

// assertedFailure says the run's output shows test, "package Test...", failing on an assertion: test itself, or one of
// its subtests, failed as go test says it. A subtest a list of failed tests names (testevidence.FailedTests) is matched
// whole, as go test names it: matching the top-level name alone left every failed subtest without one (SQA-815).
func (run retestLogRun) assertedFailure(test string) bool {
	_, name, _ := strings.Cut(test, " ")
	return slices.ContainsFunc(run.asserted, func(failed string) bool { return failed == name || strings.HasPrefix(failed, name+"/") })
}

// retests classes each re-test run of the window by how it ended, names the reds that name no test and the failures
// that show no assertion, counts the tests begun again by their package reach and names those whose last result was a
// failure, which only a pass clears, and names the window's commits that change more than the plan which no verdict at
// or after them settles.
func (history *History) retests(since time.Time, runs []retestLogRun, commits []historyCommit) {
	failedAt := map[string]retestLogRun{}
	verdictAt := map[string]bool{}
	for _, run := range runs {
		if !run.began.Before(since) {
			history.PackageReach += len(run.reran)
			for _, test := range run.reran {
				if earlier, failed := failedAt[test]; failed {
					history.FailedAgain = append(history.FailedAgain, fmt.Sprintf("%s failed at %s after %s, run again at %s by its package reach",
						test, earlier.commit, earlier.failed[test], run.commit))
				}
			}
			history.retest(run)
		}
		for _, test := range run.passed {
			if _, failed := run.failed[test]; !failed {
				delete(failedAt, test)
			}
		}
		for test := range run.failed {
			failedAt[test] = run
		}
		verdictAt[run.commit] = verdictAt[run.commit] || run.how == RetestPassed || strings.HasPrefix(run.how, RetestFailed)
	}
	settled := false
	for _, commit := range commits {
		settled = settled || verdictAt[fmt.Sprintf("%.12s", commit.hash)]
		if !settled && !commit.planOnly {
			history.Unverdicted = append(history.Unverdicted, commit.said())
		}
	}
}

// retest classes one re-test run of the window by how it ended, and its time where it ended red or without a verdict,
// or completed none.
func (history *History) retest(run retestLogRun) {
	history.RetestHours += run.wall.Hours()
	switch {
	case run.how == RetestPassed:
		history.Retests = counted(history.Retests, "passed")
	case strings.HasPrefix(run.how, RetestYielded):
		history.Retests = counted(history.Retests, "yielded")
		history.EmptyHours += run.wall.Hours()
	case strings.HasPrefix(run.how, RetestFailed):
		history.Retests = counted(history.Retests, "red")
		cause := causeRetestRed
		for _, test := range run.standing {
			history.EarlierFailures = append(history.EarlierFailures, fmt.Sprintf("%s at %s", test, run.commit))
		}
		switch {
		case len(run.failed) != 0:
			// New failures retain their own classification even in an older
			// log where tests ran past a standing failure.
		case len(run.standing) > 0:
			cause = causeRed
		default:
			cause = causeUnknown
			said, _, _ := strings.Cut(run.how, "\n")
			history.Unnamed = append(history.Unnamed, fmt.Sprintf("%s %s: %s", run.began.Format(time.DateTime), run.commit, said))
		}
		for _, test := range slices.Sorted(maps.Keys(run.failed)) {
			if !run.assertedFailure(test) {
				cause = causeUnasserted
				history.Unasserted = append(history.Unasserted, fmt.Sprintf("%s at %s after %s", test, run.commit, run.failed[test]))
			}
		}
		history.lostTo(cause, run.wall)
	default:
		history.Retests = counted(history.Retests, "no verdict")
		history.lostTo(causeInterrupted, run.wall)
		history.EmptyHours += run.wall.Hours()
	}
}

// How a re-test run of the lanes ended, as the runner's record keeps it and its log says it (cmd/loop), the history
// reading the log by them (readRetests). A run that passed or did not pass completed its commit, which no runner runs
// again.
const (
	// StandingFailure identifies a failure left out at unchanged inputs in the lane log.
	StandingFailure = "failed at inputs nothing has changed since, so it is not run again"
	// RetestPassed is how a run that passed ended.
	RetestPassed = "ended without a failure"
	// RetestFailed opens how a run that did not pass ended, before what failed.
	RetestFailed = "did not pass: "
	// RetestYielded opens how a run that yielded to a later commit before it finished ended.
	RetestYielded = "stopped incomplete (yielded): "
	// RetestWithoutVerdict opens how a run that reached no verdict ended, a signal ending it or its process gone.
	RetestWithoutVerdict = "ended without a verdict"
)

// The parts of the re-test log's lines the history reads: the loop's own opening, the start of a run and its end
// after the moment each is said at, the wall after how a run ended, and a test owed by its package reach.
const (
	loopSays       = "loop: "
	retestBegan    = "the cycle's lanes run at "
	retestEnded    = "the lanes at "
	retestAfter    = " after "
	owesSaid       = " owes "
	byPackageReach = " by its package reach: "
)

// RetestBeganLine is the re-test log's line of a run's start at commit, under the runner built at runner.
func RetestBeganLine(at time.Time, commit, runner string) string {
	return fmt.Sprintf("%s%s %s%.12s under the runner built at %s", loopSays, at.Format(time.DateTime), retestBegan, commit, runner)
}

// RetestEndedLine is the re-test log's line of a run's end at commit, how it ended said in its first line, after its
// wall.
func RetestEndedLine(at time.Time, commit, how string, wall time.Duration) string {
	said, _, _ := strings.Cut(how, "\n")
	return fmt.Sprintf("%s%s %s%.12s %s%s%s", loopSays, at.Format(time.DateTime), retestEnded, commit, said, retestAfter, wall.Round(time.Second))
}

// OwedByPackageReach is the re-test's line of a test of lane that its package reach owes, as what its last run
// executed cannot judge it, saying why: the re-test's cost of the fallback is read from its log.
func OwedByPackageReach(lane, test string, fallback ReachFallback) string {
	return fmt.Sprintf("validate -run: cycle lane %s%s%s%s%s", lane, owesSaid, test, byPackageReach, fallback)
}

// String says the history in one line, by what each target's records show; empty for a window that holds nothing.
func (history History) String() string {
	parts := history.parts()
	if len(parts) == 0 && history.Current == nil {
		return ""
	}
	said := "history: " + strings.Join(parts, "; ")
	if history.Current != nil {
		current := cmp.Or(strings.Join(history.Current.parts(), "; "), "nothing the zero targets count")
		said += fmt.Sprintf("; since the measurement run of %s: %s", history.CertifiedSince.Format("2006-01-02 15:04"), current)
	}
	return said
}

// parts are what String says of the history's counts, one a kind.
func (history History) parts() []string {
	var parts []string
	add := func(format string, args ...any) { parts = append(parts, fmt.Sprintf(format, args...)) }
	if len(history.Refused) > 0 {
		add("refusals by cause %s, %d of them unrelated", saidCounts(history.Refused), len(history.Unrelated))
	}
	if len(history.Retries) > 0 {
		add("retries %s", saidCounts(history.Retries))
	}
	if len(history.Undo) > 0 {
		add("undo %s", saidCounts(history.Undo))
	}
	if len(history.Retests) > 0 {
		add("re-tests %s, %d red naming no test, %d failures with no assertion, %d tests run again by package reach (%d of them failed before)",
			saidCounts(history.Retests), len(history.Unnamed), len(history.Unasserted), history.PackageReach, len(history.FailedAgain))
	}
	if len(history.Unlanded)+history.Unrecorded+len(history.Unverdicted) > 0 {
		add("%d commits no landing names (%d from before landings named theirs), %d without a re-test verdict", len(history.Unlanded), history.Unrecorded,
			len(history.Unverdicted))
	}
	if len(history.Lost) > 0 {
		var lost []string
		for _, cause := range slices.Sorted(maps.Keys(history.Lost)) {
			lost = append(lost, fmt.Sprintf("%s %.1f h", cause, history.Lost[cause]))
		}
		add("lost %s", strings.Join(lost, ", "))
	}
	return parts
}

// saidCounts says counts by key, in the keys' order.
func saidCounts(counts map[string]int) string {
	var said []string
	for _, key := range slices.Sorted(maps.Keys(counts)) {
		said = append(said, fmt.Sprintf("%s %d", key, counts[key]))
	}
	return strings.Join(said, ", ")
}
