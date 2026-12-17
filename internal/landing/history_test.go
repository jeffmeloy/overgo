package landing

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// historyView is what the status keeps of a window's history in status.json (Delivery's "history"), read the way any
// reader of that record reads it.
type historyView struct {
	Refused      map[string]int     `json:"refused_by_cause"`
	Lost         map[string]float64 `json:"lost_hours_by_cause"`
	Unrelated    []string           `json:"unrelated_refusals"`
	Retries      map[string]int     `json:"retries"`
	Reruns       []string           `json:"reruns_without_an_input_change"`
	Undo         map[string]int     `json:"undo"`
	NoEvidence   []string           `json:"undo_without_evidence"`
	Unlanded     []string           `json:"commits_no_landing_names"`
	Unrecorded   int                `json:"commits_before_landings_were_named"`
	Retests      map[string]int     `json:"retests"`
	Unverdicted  []string           `json:"commits_without_a_retest_verdict"`
	Unnamed      []string           `json:"reds_naming_no_test"`
	Unasserted   []string           `json:"reds_without_an_assertion"`
	PackageReach int                `json:"reruns_by_package_reach"`
	FailedAgain  []string           `json:"failed_tests_rerun_by_package_reach"`
}

// historyOf is the history a day's delivery keeps, as status.json holds it.
func historyOf(t *testing.T, day Delivery) historyView {
	t.Helper()
	var kept struct {
		History historyView `json:"history"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(day))(t), &kept))
	return kept.History
}

// historyRepo is a repository whose commits the test makes at the moments it names.
type historyRepo struct {
	t    *testing.T
	root string
}

// newHistoryRepo is a repository with a plan, committed before the day a delivery reads.
func newHistoryRepo(t *testing.T, now time.Time) historyRepo {
	t.Helper()
	repo := historyRepo{t: t, root: t.TempDir()}
	repo.git(now.Add(-48*time.Hour), "init", "-q")
	repo.commit(now.Add(-48*time.Hour), map[string]string{"docs/plan.json": `{"campaign":"fixture","items":[]}` + "\n"}, "base")
	return repo
}

// git runs git in the repository at the moment at, its author's and committer's.
func (repo historyRepo) git(at time.Time, arguments ...string) string {
	repo.t.Helper()
	command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
	command.Dir = repo.root
	stamp := at.Format(time.RFC3339)
	command.Env = append(os.Environ(), "GIT_AUTHOR_DATE="+stamp, "GIT_COMMITTER_DATE="+stamp)
	output, err := command.CombinedOutput()
	if err != nil {
		repo.t.Fatalf("git %v: %v: %s", arguments, err, output)
	}
	return strings.TrimSpace(string(output))
}

// commit writes files and commits them at at with message, returning the commit.
func (repo historyRepo) commit(at time.Time, files map[string]string, message string) string {
	repo.t.Helper()
	for name, content := range files {
		testcheck.WriteTextFile(repo.t, repo.root, name, content)
	}
	repo.git(at, "add", "-A")
	repo.git(at, "commit", "-q", "-m", message)
	return repo.git(at, "rev-parse", "HEAD")
}

// record writes one of the trunk's records, the runs or the refusals, as the gate keeps it.
func (repo historyRepo) record(name string, entries []map[string]any) {
	repo.t.Helper()
	testcheck.WriteTextFile(repo.t, repo.root, filepath.Join(".overgo-runtime", name), string(testcheck.Must(json.Marshal(entries))(repo.t)))
}

// retestLog writes the re-test runners' log as they write it, one line a string.
func (repo historyRepo) retestLog(lines ...string) {
	repo.t.Helper()
	testcheck.WriteTextFile(repo.t, repo.root, filepath.Join(".overgo-runtime", "lanes.log"), strings.Join(lines, "\n")+"\n")
}

// loopLine is a line the loop writes to the re-test log at a moment.
func loopLine(at time.Time, said string) string {
	return "loop: " + at.Format(time.DateTime) + " " + said
}

// gateRun is a run of the gate as its record keeps it: what it landed or refused, from started for wall.
func gateRun(reference, outcome string, started time.Time, wall time.Duration, fields map[string]any) map[string]any {
	run := map[string]any{"reference": reference, "started": started, "ended": started.Add(wall), "outcome": outcome, "kind": "commit",
		"heard": started.Add(wall)}
	maps.Copy(run, fields)
	return run
}

// TestCampaignHistorySeparatesUnknownsFromViolations holds the history of a window (linux-evidence/history) to classing
// every commit, refusal and re-test run of it from Git and the trunk's records alone, and to keeping what the records
// prove apart from what they cannot tell: the close's zero targets are literal, so a refusal put down to something other
// than its change, a commit whose undo failed before a test asserted anything, a commit no landing names, a red re-test
// naming no test, a failure with no assertion and a commit no verdict settles are each named; a refusal whose record
// keeps no cause the table can read, and a message that says nothing of its undo, are counted as unknown and named as
// no violation. A failed subtest the list of failed tests names, whose own assertion go test printed, failed on that
// assertion, as its top-level test did (SQA-815). The time each refused run lost is counted once, under its cause.
func TestCampaignHistorySeparatesUnknownsFromViolations(t *testing.T) {
	t.Parallel()
	t.Run("interrupted sibling", func(t *testing.T) {
		var history History
		run := retestLogRun{commit: "first", how: RetestFailed + "exit status 1", failed: map[string]string{}}
		run.read("failed tests/packages: example: TestWrite/sub, example, example: TestRead (did not finish)")
		run.read("--- FAIL: TestWrite/sub (0.01s)")
		passed := retestLogRun{commit: "second", how: RetestPassed, running: map[string][]string{}}
		passed.read("run\texample\tTestRead\tsince 00:00:00")
		passed.read("pass\texample\t1s")
		history.retests(time.Time{}, []retestLogRun{run, passed, {commit: "later", how: RetestPassed, reran: passed.passed}}, nil)
		if !maps.Equal(run.failed, map[string]string{"example TestWrite/sub": "?"}) || len(history.Unasserted)+len(history.FailedAgain) != 0 {
			t.Errorf("failed %v, unasserted %q, failed again %q", run.failed, history.Unasserted, history.FailedAgain)
		}
	})
	t.Run("earlier failure", func(t *testing.T) {
		var history History
		run := retestLogRun{commit: "earlier", how: RetestFailed + "exit status 1", wall: time.Hour}
		run.read("validate -run: cycle lane cuda does not run overgo/internal/card TestPutOff: failed at inputs nothing has changed since, so it is not run again")
		history.retest(run)
		if history.Lost[causeRed] != 1 || len(history.Unnamed)+len(history.Unasserted) != 0 ||
			!strings.Contains(string(testcheck.Must(json.Marshal(history))(t)), "overgo/internal/card TestPutOff") {
			t.Fatalf("earlier failure counted as a new or unnamed failure: %+v", history)
		}
		run.failed = map[string]string{"other TestNew": "1s"}
		history.retest(run)
		if history.Lost[causeUnasserted] != 1 || len(history.Unasserted) != 1 {
			t.Errorf("a standing failure hid a new failure: %+v", history)
		}
	})
	now := time.Now().Truncate(time.Second)
	repo := newHistoryRepo(t, now)
	at := func(hours float64) time.Time { return now.Add(-20*time.Hour + time.Duration(hours*float64(time.Hour))) }
	assertion := "Checked by undoing:\n- with internal/%s/%s.go restored to 0123456789ab, go test ./internal/%[1]s -count=1 -run '^TestX$' fails: FAILED on an assertion: exit code 1: failed tests/packages: overgo/internal/%[1]s: TestX\n\nLanded-Row: row/%[1]s\n"
	code := func(name string) map[string]string {
		return map[string]string{"internal/" + name + "/" + name + ".go": "package " + name + "\n"}
	}
	c1 := repo.commit(at(1), code("a"), "row/a: a\n\n"+fmt.Sprintf(assertion, "a", "a"))
	c2 := repo.commit(at(2), code("b"), "row/b: b\n\nChecked by undoing:\n- with internal/b/b.go restored to 0123456789ab, go test ./internal/b fails before a test asserts anything, so it is no evidence: FAILED: exit code 1\n\nUndo-Evidence: none\n")
	c3 := repo.commit(at(3), code("c"), "row/c: c\n\nChecked by undoing:\n- none run: the change shrinks production Go\n")
	c4 := repo.commit(at(4), map[string]string{"docs/plan.json": `{"campaign":"fixture, edited","items":[]}` + "\n"}, "plan\n\nChecked by undoing:\n- none run: the change touches no production Go\n")
	c5 := repo.commit(at(5), code("d"), "a commit made by hand\n")
	c6 := repo.commit(at(6), code("e"), "row/e: e\n\nChecked by undoing:\n- with internal/e/e.go restored to 0123456789ab, go test ./internal/e fails: FAILED: exit code 1: failed tests/packages: overgo/internal/e\n")
	c7 := repo.commit(at(7), code("f"), "row/f: f\n\n"+fmt.Sprintf(assertion, "f", "f"))

	gone := 1 << 22
	runs := []map[string]any{
		gateRun("row/a", "landed", at(0.9), 5*time.Minute, map[string]any{"commit": c1}),
		gateRun("row/b", "landed", at(1.9), 5*time.Minute, map[string]any{"commit": c2}),
		gateRun("row/c", "landed", at(2.9), 5*time.Minute, map[string]any{"commit": c3}),
		gateRun("plan", "landed", at(3.9), time.Minute, map[string]any{"commit": c4}),
		gateRun("row/e", "landed", at(5.9), 5*time.Minute, map[string]any{"commit": c6}),
		gateRun("row/f", "landed", at(6.9), 5*time.Minute, map[string]any{"commit": c7}),
		gateRun("row/vet", "vet", at(8), 2*time.Minute, nil),
		gateRun("row/lane-tool", "lanes", at(9), 3*time.Minute, nil),
		gateRun("row/killed", "test", at(10), 0, map[string]any{"ended": time.Time{}, "heard": at(10).Add(4 * time.Minute), "process": gone}),
		gateRun("row/red", "gate", at(11), 5*time.Minute, nil),
		gateRun("row/space", "space", at(12), 6*time.Minute, nil),
		gateRun("row/closed", "gate", at(13), 7*time.Minute, nil),
		gateRun("row/schema", "gate", at(14), 8*time.Minute, nil),
		gateRun("row/unrecorded", "test", at(15), 9*time.Minute, nil),
	}
	repo.record("landing_waits.json", runs)
	refusal := func(reference, class, cause string, started time.Time, fields map[string]any) map[string]any {
		entry := map[string]any{"reference": reference, "class": class, "cause": cause, "run_started": started, "by": []string{class}}
		maps.Copy(entry, fields)
		return entry
	}
	repo.record("landing_refusals.json", []map[string]any{
		refusal("row/vet", "vet", "vet: vet: internal/v/v.go:3:2: undefined: x (exit 1, go vet ./...)", at(8), nil),
		refusal("row/lane-tool", "lanes", "lanes: lane device: stat landing-candidate-0/cmd/device-lane: directory not found (exit 1, go run ./cmd/device-lane)", at(9), nil),
		refusal("row/red", "gate", "the trunk is red, overgo/internal/x TestY failing at inputs no commit since changed; only a change reaching them may land", at(11), nil),
		refusal("row/space", "space", "space: the volume has 1.0 GiB free, below its floor", at(12), map[string]any{"external": "the volume a commit's checks write to has less free space than their floor"}),
		refusal("row/closed", "gate", "row/closed is not an open step in docs/plan.json; cannot scope commit", at(13), nil),
		refusal("row/schema", "gate", `json: unknown field "card_work"`, at(14), nil),
	})
	repo.retestLog(
		loopLine(at(1.1), "the cycle's lanes run at "+c1[:12]+" under the runner built at "+c1[:12]),
		"run\tovergo/internal/a\tTestA\tsince 00:00:00",
		"fail\tovergo/internal/a\tTestA\t5m0s",
		"        a_test.go:9: a() = old, want new",
		"--- FAIL: TestA (300.00s)",
		"    --- FAIL: TestA/new_value (300.00s)",
		"fail\tovergo/internal/a\t5m0.4s",
		"failed tests/packages: overgo/internal/a: TestA/new_value, overgo/internal/a: TestA, overgo/internal/a",
		loopLine(at(1.2), "the lanes at "+c1[:12]+" did not pass: exit status 1 after 6m0s"),
		loopLine(at(2.1), "the cycle's lanes run at "+c2[:12]+" under the runner built at "+c2[:12]),
		"go: creating work dir: stat /tmp/gone: no such file or directory",
		loopLine(at(2.2), "the lanes at "+c2[:12]+" did not pass: exit status 1 after 1m0s"),
		loopLine(at(3.1), "the cycle's lanes run at "+c3[:12]+" under the runner built at "+c3[:12]),
		"run\tovergo/internal/s\tTestHang\tsince 00:00:00",
		"fail\tovergo/internal/s\tTestHang\t36m21s",
		"goroutine 1 [running]:",
		"rip    0x49d061",
		loopLine(at(3.8), "the lanes at "+c3[:12]+" did not pass: exit status 1: validate: validate -run: re-acquired 0 cell(s); 1 failed: cycle lane model-journey: test process exited with status 1 overgo/internal/s: TestHang failed after 37m0s"),
		loopLine(at(5.1), "the cycle's lanes run at "+c5[:12]+" under the runner built at "+c5[:12]),
		loopLine(at(5.2), "the lanes at "+c5[:12]+" stopped incomplete (yielded): exit status 76 after 2m0s"),
		loopLine(at(6.05), "the cycle's lanes run at "+c6[:12]+" under the runner built at "+c6[:12]),
		loopLine(at(6.1), "the cycle's lanes run at "+c6[:12]+" under the runner built at "+c6[:12]),
		loopLine(at(6.2), "the lanes at "+c6[:12]+" ended without a failure after 5m0s"),
	)

	history := historyOf(t, testcheck.Must(DayDelivery(t.Context(), repo.root, now, ""))(t))

	if want := map[string]int{"change": 1, "interrupted": 1, "earlier failure": 1, "machine": 1, "request": 1, "unknown": 3}; !maps.Equal(history.Refused, want) {
		t.Errorf("the window's refusals by cause = %v; want %v: a stage that judged the change, four causes outside it, and the gate's unread refusal, a lane tool's failure and a run with no refusal recorded as unknown", history.Refused, want)
	}
	if len(history.Unrelated) != 4 || !containsEach(history.Unrelated, "row/killed", "row/red", "row/space", "row/closed") {
		t.Errorf("the refusals named as unrelated = %q; want the killed run, the red trunk's, the full volume's and the closed step's, and no unknown one", history.Unrelated)
	}
	for _, unknown := range []string{"row/lane-tool", "row/schema", "row/unrecorded", "row/vet"} {
		if containsEach(history.Unrelated, unknown) {
			t.Errorf("%s, whose cause is the change or unknown, is named as a violation: %q", unknown, history.Unrelated)
		}
	}
	// The red re-test naming no test lost its minute to an unknown cause beside the three unknown refusals.
	lost := map[string]time.Duration{"change": 2, "interrupted": 4, "earlier failure": 5, "machine": 6, "request": 7, "unknown": 3 + 8 + 9 + 1,
		"re-test red": 6, "no assertion": 37}
	for cause, minutes := range lost {
		if got := lostWall(history, cause); got != minutes*time.Minute {
			t.Errorf("the time lost to %s = %s; want %s, each run's wall counted once", cause, got, minutes*time.Minute)
		}
	}
	if want := map[string]int{"assertion": 2, "no evidence": 2, "none run: the change shrinks production Go": 1, "unrecorded": 1}; !maps.Equal(history.Undo, want) {
		t.Errorf("the undo of the window's commits of code = %v; want %v: two assertions, two failures before one (said so, and the old form not on an assertion), a shrinking change, and a hand commit that says nothing", history.Undo, want)
	}
	if len(history.NoEvidence) != 2 || !containsEach(history.NoEvidence, c2[:12], c6[:12]) {
		t.Errorf("the commits named for undo without evidence = %q; want %.12s and %.12s", history.NoEvidence, c2, c6)
	}
	if len(history.Unlanded) != 1 || !containsEach(history.Unlanded, c5[:12]) || history.Unrecorded != 0 {
		t.Errorf("the commits no landing names = %q (%d from before), want only the hand commit %.12s: the plan's base predates the window", history.Unlanded, history.Unrecorded, c5)
	}
	if want := map[string]int{"red": 3, "yielded": 1, "passed": 1, "no verdict": 1}; !maps.Equal(history.Retests, want) {
		t.Errorf("the re-test runs = %v; want %v", history.Retests, want)
	}
	if len(history.Unnamed) != 1 || !containsEach(history.Unnamed, c2[:12]) {
		t.Errorf("the reds naming no test = %q; want the run at %.12s alone", history.Unnamed, c2)
	}
	if len(history.Unasserted) != 1 || !containsEach(history.Unasserted, "overgo/internal/s TestHang", c3[:12], "36m21s") {
		t.Errorf("the failures with no assertion = %q; want TestHang at %.12s after 36m21s, and neither TestA nor its subtest TestA/new_value, whose assertion failed", history.Unasserted, c3)
	}
	if len(history.Unverdicted) != 1 || !containsEach(history.Unverdicted, c7[:12]) {
		t.Errorf("the commits no verdict settles = %q; want only %.12s, newer than every verdict: a plan edit needs none, and a verdict at a later commit settles an earlier one", history.Unverdicted, c7)
	}
}

// TestTheLandingRecordsShowNoRerunWithoutAnInputChange holds the history to telling a rerun at the inputs a refusal of
// its change judged from one whose inputs changed (linux-close/close: no rerun without changed inputs, failed long runs
// included). A run that follows a refused run of a row it shares is one more attempt: the same tree on the same commit
// after a refusal the change earned is a rerun without an input change, and named; a changed tree is not; after a run
// ended from outside or a trunk that moved, it is that cause's; and between runs that kept no inputs, the record
// cannot tell, so it is unknown. A landing keeps its inputs in its record, so two dry runs of one unchanged change read
// as such a rerun. A run that follows a refused one and passes its dry run is the one retry of it: the landing after
// that pass retries nothing (SQA-815). A re-test that begins a failed test again by its package reach, which no record
// shows an input change for, names it with the failure it repeats; a test it owed and never reached, as a run yields
// first, is no rerun; and only a pass clears the failure, so a run cut off inside the test leaves it standing.
func TestTheLandingRecordsShowNoRerunWithoutAnInputChange(t *testing.T) {
	t.Parallel()
	now := time.Now().Truncate(time.Second)
	repo := newHistoryRepo(t, now)
	at := func(hours float64) time.Time { return now.Add(-20*time.Hour + time.Duration(hours*float64(time.Hour))) }
	failed := repo.commit(at(0.5), map[string]string{"internal/l/l.go": "package l\n"}, "row/l: l\n")
	later := repo.commit(at(2.5), map[string]string{"internal/m/m.go": "package m\n"}, "row/m: m\n")
	latest := repo.commit(at(2.85), map[string]string{"internal/n/n.go": "package n\n"}, "row/n: n\n")
	inputs := func(tree, base string) map[string]any { return map[string]any{"tree": tree, "base": base} }
	repo.record("landing_waits.json", []map[string]any{
		gateRun("row/a", "vet", at(1), time.Minute, inputs("tree-1", "base-1")),
		gateRun("row/a", "vet", at(1.1), time.Minute, inputs("tree-1", "base-1")),
		gateRun("row/a", "landed", at(1.2), time.Minute, inputs("tree-2", "base-1")),
		gateRun("row/b", "test", at(2), 0, map[string]any{"ended": time.Time{}, "heard": at(2).Add(time.Minute), "process": 1 << 22, "tree": "tree-3", "base": "base-1"}),
		gateRun("row/b", "landed", at(2.1), time.Minute, inputs("tree-3", "base-1")),
		gateRun("row/c", "rules", at(3), time.Minute, nil),
		gateRun("row/c", "landed", at(3.1), time.Minute, nil),
		gateRun("row/d", "gate", at(4), time.Minute, inputs("tree-4", "base-1")),
		gateRun("row/d", "landed", at(4.1), time.Minute, inputs("tree-4", "base-2")),
		gateRun("row/e", "conflict", at(5), time.Minute, inputs("tree-5", "base-2")),
		gateRun("row/e", "preflight", at(5.1), time.Minute, map[string]any{"kind": "preflight", "tree": "tree-6", "base": "base-3"}),
		gateRun("row/e", "landed", at(5.2), time.Minute, inputs("tree-6", "base-3")),
	})
	repo.record("landing_refusals.json", []map[string]any{
		{"reference": "row/a", "class": "vet", "cause": "vet: undefined: x", "by": []string{"vet"}, "run_started": at(1)},
		{"reference": "row/a", "class": "vet", "cause": "vet: undefined: x", "by": []string{"vet"}, "run_started": at(1.1)},
		{"reference": "row/c", "class": "rules", "by": []string{"rules"}, "run_started": at(3)},
		{"reference": "row/d", "class": "gate", "by": []string{"gate"}, "run_started": at(4),
			"cause": "the trunk refs/heads/master changed since 0123456789ab, which this change was written on, files this change also changes: docs/plan.json"},
	})
	owesByReach := "validate -run: cycle lane model-journey owes overgo/internal/server TestLongJourney by its package reach: it started a process whose code its coverage could not read"
	repo.retestLog(
		loopLine(at(0.6), "the cycle's lanes run at "+failed[:12]+" under the runner built at "+failed[:12]),
		"run\tovergo/internal/server\tTestLongJourney\tsince 00:00:00",
		"fail\tovergo/internal/server\tTestLongJourney\t36m21s",
		"fail\tovergo/internal/server\t36m21.4s",
		loopLine(at(1.3), "the lanes at "+failed[:12]+" did not pass: exit status 1 after 37m1s"),
		// The first run at the later commit yields before its first test, owing two it never reaches.
		loopLine(at(2.55), "the cycle's lanes run at "+later[:12]+" under the runner built at "+later[:12]),
		owesByReach,
		"validate -run: cycle lane model-journey owes overgo/internal/quant TestQuant by its package reach: its record names no function it executed",
		loopLine(at(2.56), "the lanes at "+later[:12]+" stopped incomplete (yielded): exit status 76 after 1m0s"),
		// The next is cut off inside TestLongJourney, its runner gone before the test or the run ends.
		loopLine(at(2.6), "the cycle's lanes run at "+later[:12]+" under the runner built at "+later[:12]),
		owesByReach,
		"run\tovergo/internal/server\tTestLongJourney\tsince 00:00:00",
		// The one after passes it, and a run at a newer commit owes and passes it again.
		loopLine(at(2.7), "the cycle's lanes run at "+later[:12]+" under the runner built at "+later[:12]),
		owesByReach,
		"run\tovergo/internal/server\tTestLongJourney\tsince 00:00:00",
		"pass\tovergo/internal/server\tTestLongJourney\t4m40s",
		"pass\tovergo/internal/server\t4m40.5s",
		loopLine(at(2.8), "the lanes at "+later[:12]+" ended without a failure after 4m46s"),
		loopLine(at(2.9), "the cycle's lanes run at "+latest[:12]+" under the runner built at "+latest[:12]),
		owesByReach,
		"run\tovergo/internal/server\tTestLongJourney\tsince 00:00:00",
		"pass\tovergo/internal/server\tTestLongJourney\t4m40s",
		"pass\tovergo/internal/server\t4m40.5s",
		loopLine(at(3.0), "the lanes at "+latest[:12]+" ended without a failure after 4m46s"),
	)

	history := historyOf(t, testcheck.Must(DayDelivery(t.Context(), repo.root, now, ""))(t))
	if want := map[string]int{"unchanged": 1, "changed": 1, "after " + "interrupted": 1, "unknown": 1, "after " + "trunk moved": 2}; !maps.Equal(history.Retries, want) {
		t.Errorf("the window's retries = %v; want %v: row/e's dry run after the trunk moved is one retry, and its landing after that pass none", history.Retries, want)
	}
	if len(history.Reruns) != 1 || !containsEach(history.Reruns, "row/a", "tree-1", "base-1") {
		t.Errorf("the reruns without an input change = %q; want row/a's second run of tree-1 on base-1 alone", history.Reruns)
	}
	repeated := "TestLongJourney failed at " + failed[:12] + " after 36m21s, run again at " + later[:12]
	if history.PackageReach != 3 || len(history.FailedAgain) != 2 || slices.ContainsFunc(history.FailedAgain, func(said string) bool { return !strings.Contains(said, repeated) }) {
		t.Errorf("%d tests run again by package reach, of them failed before %q; want 3, none of the yielded run's owes it never reached, and %q twice, by the run cut off in it and the one that passed it, and not at %.12s after that pass",
			history.PackageReach, history.FailedAgain, repeated, latest)
	}

	// The landing keeps the inputs it ran at, so two dry runs of a change vet refuses, nothing changed between them, read
	// as one rerun without an input change.
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.write("internal/p/p.go", "// Package p is the fixture.\npackage p\n\nimport \"fmt\"\n\n// Say says a number.\nfunc Say() { fmt.Printf(\"%d\\n\", \"x\") }\n")
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	for range 2 {
		if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: testWriter{t}, Preflight: true}); err == nil {
			t.Fatal("a dry run of a change vet refuses passed")
		}
	}
	var kept []map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(fixture.repo, ".overgo-runtime", "landing_waits.json")))(t), &kept))
	head := fixture.git("rev-parse", "HEAD")
	if len(kept) != 2 || kept[0]["tree"] == nil || kept[0]["tree"] != kept[1]["tree"] || kept[0]["base"] != head || kept[1]["base"] != head {
		t.Fatalf("the two dry runs kept %v; want each with the tree it checked, the same, and the commit %s it builds on", kept, head)
	}
	if rerun := historyOf(t, testcheck.Must(DayDelivery(t.Context(), fixture.repo, time.Now(), ""))(t)); rerun.Retries["unchanged"] != 1 || len(rerun.Reruns) != 1 {
		t.Errorf("two dry runs of one unchanged change read as retries %v, reruns %q; want one rerun without an input change", rerun.Retries, rerun.Reruns)
	}
}

// lostWall is the time the history says cause lost, to the second its records keep walls in.
func lostWall(history historyView, cause string) time.Duration {
	return time.Duration(history.Lost[cause] * float64(time.Hour)).Round(time.Second)
}

// containsEach says some entry of said holds each of parts.
func containsEach(said []string, parts ...string) bool {
	for _, part := range parts {
		if !slices.ContainsFunc(said, func(entry string) bool { return strings.Contains(entry, part) }) {
			return false
		}
	}
	return true
}
