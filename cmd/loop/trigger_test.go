package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestLoopStartsACycleWhenTheMeasuredSurfaceMoved holds the trigger to what moves a cycle's
// measurement: a change to a non-test Go file in the closure of a command a cycle runs, to a file
// one of those packages embeds by name (changed, deleted or renamed), or to the kernels, counts as
// a landing that moved it, and a test, a doc (beside an embedded file or not), a package outside
// the closure does not; and an empty plan runs a cycle only when something moved, so a failing
// cycle is not started again for the code it already judged.
func TestLoopStartsACycleWhenTheMeasuredSurfaceMoved(t *testing.T) {
	t.Parallel()
	repository, records := t.TempDir(), filepath.Join(t.TempDir(), "scorecards")
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	land := func(file, message string) {
		t.Helper()
		path := filepath.Join(repository, filepath.FromSlash(file))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, []byte(message+"\n"), 0o644))
		git("add", "-A")
		git("commit", "-q", "-m", message)
	}
	git("init", "-q", "-b", "master")
	land("internal/evaluation/a.go", "measured: first")
	measured := git("rev-parse", "HEAD")
	if _, err := scorecard.Publish(records, time.Date(2026, time.October, 5, 12, 0, 0, 0, time.UTC), scorecard.Record{Commit: measured}); err != nil {
		t.Fatal(err)
	}
	// The closure as go list reports it: each package, and beside it the files it embeds by name.
	surface := func(context.Context, string) (map[string]bool, error) {
		return map[string]bool{
			"internal/evaluation": true, "cmd/train": true,
			"internal/model": true, "internal/model/architecture_profiles.json": true, "internal/model/architectures.json": true, "internal/model/space name.json": true,
			"internal/trainingprogram": true, "internal/trainingprogram/optimizer_policy.json": true,
		}, nil
	}
	world := &improvement{watch: true, root: repository, records: records, surface: surface}
	check := func(name string, wantMoved int) {
		t.Helper()
		if _, moved, err := world.movedSince(); err != nil || moved != wantMoved {
			t.Fatalf("%s: %d landings moved what a cycle measures (%v), want %d", name, moved, err, wantMoved)
		}
		if worth, reason, err := world.CycleWorthRunning(); err != nil || worth != (wantMoved > 0) {
			t.Fatalf("%s: an empty plan's cycle is worth running = %t (%s, %v), want %t", name, worth, reason, err, wantMoved > 0)
		}
	}
	check("nothing landed since the cycle", 0)

	land("docs/notes.md", "a doc")
	land("internal/evaluation/a_test.go", "a test")
	land("internal/server/x.go", "a package outside the closure")
	check("landings that move nothing a cycle measures", 0)

	land("internal/evaluation/a.go", "moves the surface once")
	check("one landing that moved it", 1)

	land("kernels/k.cu", "moves it again through a kernel")
	check("a kernel moves it too", 2)

	// A cycle that completed at HEAD leaves nothing moved, whatever its outcome.
	if _, err := scorecard.Publish(records, time.Date(2026, time.October, 5, 13, 0, 0, 0, time.UTC), scorecard.Record{Commit: git("rev-parse", "HEAD")}); err != nil {
		t.Fatal(err)
	}
	check("the cycle that completed at HEAD", 0)
	land("cmd/train/main.go", "moves the surface")
	check("a command a cycle runs", 1)

	// A file a closure package embeds by name moves the surface as its Go does, once a landing,
	// and a doc beside it does not. The deletion and the rename hold the selector alone; in a
	// tree that loads, the same landing also edits the directive that named the file.
	if _, err := scorecard.Publish(records, time.Date(2026, time.October, 5, 14, 0, 0, 0, time.UTC), scorecard.Record{Commit: git("rev-parse", "HEAD")}); err != nil {
		t.Fatal(err)
	}
	land("internal/model/notes.md", "a doc beside an embedded input")
	check("a doc beside an embedded input", 0)
	land("internal/model/architecture_profiles.json", "the architecture catalog changes")
	check("one embedded input changed", 1)
	land("internal/trainingprogram/optimizer_policy.json", "the optimizer policy changes")
	git("rm", "-q", "internal/trainingprogram/optimizer_policy.json")
	git("commit", "-q", "-m", "the optimizer policy is deleted")
	check("a change and a deletion more", 3)
	git("mv", "internal/model/architecture_profiles.json", "internal/model/architectures.json")
	git("commit", "-q", "-m", "the architecture catalog is renamed")
	check("the rename", 4)
	land("internal/model/space name.json", "an embedded path containing spaces")
	closure, _ := surface(t.Context(), repository)
	if _, moved, err := scorecard.LandingsThatMovedTheSurface(t.Context(), repository, records, closure); err != nil || moved != 5 {
		t.Fatalf("embedded paths must remain whole: moved %d landings, want 5 (%v)", moved, err)
	}

	// Publishing at HEAD while carrying a serving reading from before the surface moved still leaves
	// the cycle worth running until that reading is re-measured after the move (SQA-645).
	carriedCells := map[metric.Name]scorecard.Cell{}
	for _, col := range metric.Columns {
		carriedCells[col] = scorecard.Cell{NotApplicable: true, Reason: "fixture"}
	}
	carriedCells[metric.FirstOutput] = scorecard.Cell{
		Value: 300, Source: testutil.ArtifactID(t, artifact.KindEvidence, "old"),
		Carried: true, Newest: time.Date(2026, time.October, 5, 11, 30, 0, 0, time.UTC).UnixNano(),
	}
	carriedRecord := scorecard.Record{
		Commit: git("rev-parse", "HEAD"),
		Rows:   []scorecard.Row{{Name: "example-video", Cells: carriedCells}},
	}
	if _, err := scorecard.Publish(records, time.Date(2026, time.October, 5, 15, 0, 0, 0, time.UTC), carriedRecord); err != nil {
		t.Fatal(err)
	}
	if worth, reason, err := world.CycleWorthRunning(); err != nil || !worth {
		t.Fatalf("published at HEAD carrying a pre-move reading: worth=%t (%s, %v), want true", worth, reason, err)
	}
}

// TestAHandStartedRunWaitsForTheTrigger holds -improve, started by hand, to the trigger's terms with the dispatched step
// beside them (SQA-630): failed lane tests on record block any cycle; otherwise a cycle is due when none has completed,
// never while nothing it measures moved, and once something moved only when the dispatched step is a measurement row
// the whole scorecard judges (not an empty plan, a fix, or a single-model gap); and a cycle a run left unfinished
// continues once lanes are green.
func TestAHandStartedRunWaitsForTheTrigger(t *testing.T) {
	t.Parallel()
	repository, records := t.TempDir(), filepath.Join(t.TempDir(), "scorecards")
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	land := func(file, message string) {
		t.Helper()
		testcheck.WriteTextFile(t, repository, file, message+"\n")
		git("add", "-A")
		git("commit", "-q", "-m", message)
	}
	surface := func(context.Context, string) (map[string]bool, error) {
		return map[string]bool{"internal/evaluation": true}, nil
	}
	world := &improvement{watch: true, root: repository, records: records, surface: surface}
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
	testcheck.NoError(t, plan.RecordTestResults(repository, plan.TestResult{Commit: head, Failed: true, Ended: time.Now()}, plan.LaneTest("models")))
	if worth, _, err := world.CycleWorthRunning(); err != nil || worth {
		t.Fatalf("CycleWorthRunning with failed lane tests = %t (%v), want false", worth, err)
	}
	testcheck.NoError(t, plan.RecordTestResults(repository, plan.TestResult{Commit: head, Failed: false, Ended: time.Now()}, plan.LaneTest("models")))
	check("a measurement row once lanes are green again", closing, true)

	testcheck.WriteTextFile(t, repository, filepath.Join(processlock.StateDirectory, cycleCreditFile), `{"Commit":"`+head+`"}`)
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
func (s *stubImproveRunner) Fill(string)                                            {}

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
