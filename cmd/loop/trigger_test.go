package main

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestAHandStartedRunWaitsForTheTrigger holds -improve, started by hand, to the trigger's terms with the dispatched step
// beside them (SQA-630): a cycle is due when none has completed,
// never while nothing it measures moved, and once something moved only when the dispatched step is a measurement row
// the whole scorecard judges (not an empty plan, a fix, or a single-model gap); and a cycle a run left unfinished
// continues once lanes are green.
func TestAHandStartedRunWaitsForTheTrigger(t *testing.T) {
	t.Parallel()
	// The store is never opened here: the trigger reads only the records published beside it.
	repository, store := t.TempDir(), filepath.Join(t.TempDir(), "overgodb-store")
	records := scorecard.Directory(store)
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	land := func(file, message string) {
		t.Helper()
		testcheck.WriteTextFile(t, repository, file, message+"\n")
		git("add", "-A")
		git("commit", "-q", "-m", message)
	}
	// The closure names a package and each file it compiles, as scorecard.CommandClosure lists them.
	surface := func(context.Context, string) (map[string]bool, error) {
		return map[string]bool{"internal/evaluation": true, "internal/evaluation/a.go": true}, nil
	}
	world := &improvement{ctx: t.Context(), watch: true, root: repository, trunk: trunkAt(t, repository), store: store, surface: surface}
	fix := plan.Dispatch{Item: "run-lanes", Step: "do", Verify: "go test ./internal/evaluation -run '^TestTheFix$'"}
	gap := plan.Dispatch{Item: "scorecard-regressed-x", Step: proposalStep, Verify: "go run ./cmd/validate -scorecard -gap scorecard-regressed-x -target 1"}
	closing := plan.Dispatch{Item: "campaign-close", Step: "run", Verify: "go run ./cmd/validate -scorecard | grep -c '| image-gen |' && go run ./cmd/validate -readme"}
	check := func(name string, dispatch plan.Dispatch, want bool) {
		t.Helper()
		due, reason, err := world.HandStartDue(dispatch)
		if err != nil || due != want || reason == "" {
			t.Fatalf("%s: a hand-started cycle is due = %t (%q, %v), want %t with a reason", name, due, reason, err, want)
		}
	}
	git("init", "-q", "-b", "master")
	land("internal/evaluation/a.go", "measured: first")
	check("no cycle has completed", fix, true)

	if _, err := scorecard.Publish(records, time.Date(2026, time.October, 31, 6, 0, 0, 0, time.UTC), scorecard.Record{Commit: git("rev-parse", "HEAD")}); err != nil {
		t.Fatal(err)
	}
	check("nothing moved since the cycle, a gap dispatched", gap, false)
	check("nothing moved since the cycle, a closing measurement dispatched", closing, false)

	land("internal/evaluation/a.go", "a fix to what the cycle measures")
	check("a fix its own check judges", fix, false)
	check("a decline its own model's cells judge", gap, false)
	check("a closing measurement the whole scorecard judges", closing, true)
	check("an empty plan without a measurement row", plan.Dispatch{Complete: true}, false)

	head := git("rev-parse", "HEAD")
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, repository), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: head, Failed: true, Ended: time.Now()}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, repository), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: head, Failed: false, Ended: time.Now()}}))
	check("a measurement row once lanes are green again", closing, true)

	testcheck.WriteTextFile(t, repository, filepath.Join(processlock.StateDirectory, processlock.CycleState.Name()), `{"key":"`+head+`","lanes":true}`)
	check("a cycle a run left unfinished", fix, true)
}

type stubImproveRunner struct {
	due        bool
	reason     string
	measureErr error
	measured   int
}

func (s *stubImproveRunner) HandStartDue(plan.Dispatch) (bool, string, error) {
	return s.due, s.reason, nil
}

func (s *stubImproveRunner) Measure() (*scorecard.Record, *scorecard.Record, error) {
	s.measured++
	if s.measureErr != nil {
		return nil, nil, s.measureErr
	}
	return &scorecard.Record{Commit: "abc"}, nil, nil
}

func (s *stubImproveRunner) Propose(scorecard.Record, []scorecard.Gap) (int, error) { return 0, nil }
func (s *stubImproveRunner) Fill(string, bool)                                      {}

// TestImproveOnceLandsMeasurementRow holds loop -improve to land the dispatched measurement row
// after a published cycle, never landing when measurement fails or when the dispatched row is
// not judged by the whole scorecard (SQA-632).
func TestImproveOnceLandsMeasurementRow(t *testing.T) {
	t.Parallel()
	measurement := plan.Dispatch{Item: "post-wan-measurement", Step: "run", Verify: "go run ./cmd/validate -scorecard"}
	fix := plan.Dispatch{Item: "some-fix", Step: "do", Verify: "go test -count=1 ./internal/plan"}

	var landed []string
	var out bytes.Buffer
	runner := &stubImproveRunner{due: true, reason: "due"}
	err := runImproveOnce(runner, func() (plan.Dispatch, error) { return measurement, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out)
	testcheck.NoError(t, err)
	if runner.measured != 1 || len(landed) != 1 || landed[0] != "post-wan-measurement/run" {
		t.Fatalf("measured=%d landed=%v, want measured=1 landed=[post-wan-measurement/run]", runner.measured, landed)
	}

	landed = nil
	failing := &stubImproveRunner{due: true, reason: "due", measureErr: errors.New("lanes failed")}
	if err := runImproveOnce(failing, func() (plan.Dispatch, error) { return measurement, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out); err == nil || len(landed) != 0 {
		t.Fatalf("failing improve err=%v landed=%v, want error and no landing", err, landed)
	}

	landed = nil
	unfinished := &stubImproveRunner{due: true, reason: "unfinished continues"}
	testcheck.NoError(t, runImproveOnce(unfinished, func() (plan.Dispatch, error) { return fix, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out))
	if unfinished.measured != 1 || len(landed) != 0 {
		t.Fatalf("non-measurement dispatch measured=%d landed=%v, want measured=1 landed=[]", unfinished.measured, landed)
	}
}
