package landing

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestTheFirstPassRateCountsAttemptsToEachLanding holds the delivery's line to how often a commit lands as first
// written (first-pass/do): the run records held every attempt (5 of 11 commits landed on their first on 2026-11-14), and
// no line said so. A landing's attempts are its reference's refused commit attempts since it last landed, and itself; a
// preflight, and a refused run of a record from before runs said their kind, is no attempt. Over the window and since
// the first run that said its kind the line says the landings made on a first attempt, and the most attempts one
// landing took: a whole record counted from Oct 18 read 1115 of 1180, where since 2026-11-11, when runs began to say
// their kind, it is 70 of 135 (first-pass/since).
//
// The window and what its work cost are read from the records, no number typed for them (no-magic-numbers/delivery):
// it opens as the newest measurement run began, the campaign's last measured milestone, where a typed day had opened
// it; it says the cost of each verdict the work completed, the gate's landings and refusals put down to their change,
// with the retries, waits, processor time (a run that recorded none counted apart) and card time of all its runs, and
// the re-test's passes and reds, with the hours of all its runs and its yields (SQA-805's churn); and the hours nothing
// was in flight, no run open and no refused row awaiting its retry, where gaps over a typed hour had counted as idle,
// and those of runs that completed no verdict.
func TestTheFirstPassRateCountsAttemptsToEachLanding(t *testing.T) {
	t.Parallel()
	now := time.Now().Truncate(time.Second)
	repo := newHistoryRepo(t, now)
	ago := func(minutes int) time.Time { return now.Add(-time.Duration(minutes) * time.Minute) }
	before := now.Add(-48 * time.Hour)
	run := func(reference string, at time.Time, wall time.Duration, outcome, kind string, fields map[string]any) map[string]any {
		recorded := gateRun(reference, outcome, at, wall, fields)
		recorded["kind"] = kind
		if kind == "" {
			delete(recorded, "kind")
		}
		return recorded
	}
	cpu := func(hours float64) map[string]any { return map[string]any{"cpu_ns": int64(hours * float64(time.Hour))} }
	repo.record("landing_waits.json", []map[string]any{
		run("older/do", before.Add(-time.Hour), time.Minute, "test", "", nil), run("older/do", before.Add(-time.Minute), time.Minute, outcomeLanded, "", nil),
		run("old/do", before, time.Minute, "test", kindCommit, nil), run("old/do", before.Add(time.Minute), time.Minute, outcomeLanded, kindCommit, nil),
		run("a/do", ago(480), time.Minute, "vet", kindCommit, cpu(0.1)), run("a/do", ago(470), time.Minute, "verify", kindCommit, cpu(0.1)),
		run("a/do", ago(460), time.Hour, outcomeLanded, kindCommit, map[string]any{"cpu_ns": int64(0.6 * float64(time.Hour)), "queue_wait": int64(24 * time.Minute),
			"model_verify": true, "stages": map[string]time.Duration{"scorecard": 36 * time.Minute, "verify": 12 * time.Minute}}),
		run("b/do", ago(390), time.Minute, "test", "", nil), run("b/do", ago(380), time.Minute, outcomeLanded, kindCommit, cpu(0.2)),
		run("c/do", ago(370), time.Minute, "form", kindPreflight, cpu(0.1)), run("c/do", ago(360), time.Minute, outcomeLanded, kindCommit, cpu(0.1)),
	})
	repo.record("landing_refusals.json", []map[string]any{{"reference": "a/do", "class": "vet", "run_started": ago(480),
		"cause": "vet: vet: internal/a/a.go:3:2: undefined: x (exit 1, go vet ./...)"}})
	testcheck.WriteTextFile(t, repo.root, filepath.Join(".overgo-runtime", "measurement_run.json"),
		`{"commit": "fc0a24612d07aaaa", "started": "`+ago(600).Format(time.RFC3339)+`", "ended": "`+ago(540).Format(time.RFC3339)+`"}`)
	repo.retestLog(
		loopLine(ago(300), "the cycle's lanes run at 0000000000c1 under the runner built at 0000000000c1"),
		loopLine(ago(290), "the lanes at 0000000000c1 ended without a failure after 10m0s"),
		loopLine(ago(280), "the cycle's lanes run at 0000000000c2 under the runner built at 0000000000c2"),
		loopLine(ago(275), "the lanes at 0000000000c2 stopped incomplete (yielded): exit status 76 after 5m0s"),
		loopLine(ago(270), "the cycle's lanes run at 0000000000c2 under the runner built at 0000000000c2"),
		loopLine(ago(265), "the lanes at 0000000000c2 stopped incomplete (yielded): exit status 76 after 5m0s"),
		loopLine(ago(250), "the cycle's lanes run at 0000000000c3 under the runner built at 0000000000c3"),
		"run\tovergo/internal/a\tTestA\tsince 00:00:00",
		"fail\tovergo/internal/a\tTestA\t5m0s",
		"--- FAIL: TestA (300.00s)",
		"fail\tovergo/internal/a\t5m0.4s",
		loopLine(ago(240), "the lanes at 0000000000c3 did not pass: exit status 1 after 10m0s"),
	)
	repo.commit(ago(400), map[string]string{"internal/a/a.go": "package a\n"}, "a/do: a\n\nLanded-Row: a/do")
	repo.commit(ago(359), map[string]string{"docs/plan.json": `{"campaign":"fixture, edited","items":[]}` + "\n"}, "plan: an edit")

	delivery := testcheck.Must(DayDelivery(t.Context(), repo.root, now, ""))(t)
	if !delivery.Since.Equal(ago(600)) {
		t.Errorf("the delivery's window opens at %v; want %v, when the newest measurement run began", delivery.Since, ago(600))
	}
	if delivery.FirstPass != 2 || delivery.Landings != 3 || delivery.FirstPassAll != 2 || delivery.LandingsAll != 4 ||
		delivery.Worst != 3 || delivery.WorstReference != "a/do" || !delivery.RecordSince.Equal(before) {
		t.Fatalf("the record reads first pass %d of %d, %d of %d since %v, the most %d (%s); want 2 of 3, 2 of 4 since %v, 3 (a/do)",
			delivery.FirstPass, delivery.Landings, delivery.FirstPassAll, delivery.LandingsAll, delivery.RecordSince, delivery.Worst, delivery.WorstReference, before)
	}
	line := delivery.String()
	for _, said := range []string{
		"(the measurement run at fc0a24612d07) to ",
		": first pass 2 of 3 landings, the most attempts 3 (a/do); 2 of 4 since ",
		"2 commits (1 plan-only); steps 1 landed",
		// Four verdicts of the gate: three landings and the refusal its vet stage put down to its change. Four retries, a
		// run after each refused one; 24 minutes waiting; 1.2 processor hours recorded, one run recording none; and 48
		// minutes on the card, a landing's scorecard and its verify on the card.
		"per completed verdict: the gate's 4 (3 landed, 1 refused for their change): 1.00 retries, 0.10 h waiting, 0.30 processor hours (1 runs recorded none), 0.20 card hours",
		// Two verdicts of the re-test, a pass and a red, over the half hour of its four runs, two of which yielded.
		"the re-test's 2 (1 passed, 1 red): 0.25 h, 2 yields",
		// From the window's opening, 408 minutes with no run open and no refused row awaiting its retry; and 13 minutes of
		// runs that completed no verdict: three refused for no cause known and two yields.
		"6.8 h with nothing in flight, 0.2 h of runs completing no verdict",
	} {
		if !strings.Contains(line, said) {
			t.Errorf("the delivery's line %q does not say %q", line, said)
		}
	}
}
