package plan

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALandingFollowsMeasurementRunCardHold verifies that worker admission
// follows the single deterministic dispatch order driven only by an active
// measurement run, never flipping on background card-turn holders (SQA-584).
func TestALandingFollowsMeasurementRunCardHold(t *testing.T) {
	t.Parallel()
	marked := Item{ID: "bridge", Title: "bridge", Steps: []Step{{ID: "capture", Title: "capture", Verify: "go test -tags modeltest ./internal/p -run '^TestA$'"}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "true"}}}
	later := Item{ID: "later", Title: "later", Steps: []Step{{ID: "do", Title: "do", Verify: "true"}}}
	document := Plan{Campaign: "fixture", Items: []Item{marked, host, later}}
	repository := planRepository(t, document)
	request := DispatchRequest{Mode: ExecutionInteractive, Worker: "fixture-worker"}

	// With no active measurement run, a worker is admitted only to the first step (bridge/capture).
	testcheck.NoError(t, AdmitLanding(t.Context(), repository, document, request, []Ref{{Item: "bridge", Step: "capture"}}))
	for _, refused := range []Ref{{Item: "host", Step: "do"}, {Item: "later", Step: "do"}} {
		err := AdmitLanding(t.Context(), repository, document, request, []Ref{refused})
		if err == nil || !strings.Contains(err.Error(), "a worker lands only the step dispatch gives it") {
			t.Errorf("with no measurement run, worker landing %s answered %v; want refusal", refused, err)
		}
	}

	// With a live measurement run recorded, a worker is admitted only to the host step (host/do).
	testcheck.Must(processlock.StateIgnore.Place(repository))(t)
	recordPath := filepath.Join(repository, processlock.StateDirectory, processlock.MeasurementRun.Name())
	testcheck.NoError(t, jsonfile.Write(recordPath, MeasurementRun{Process: os.Getpid(), Started: time.Now()}, 0o600))
	testcheck.NoError(t, AdmitLanding(t.Context(), repository, document, request, []Ref{{Item: "host", Step: "do"}}))
	for _, refused := range []Ref{{Item: "bridge", Step: "capture"}, {Item: "later", Step: "do"}} {
		err := AdmitLanding(t.Context(), repository, document, request, []Ref{refused})
		if err == nil || !strings.Contains(err.Error(), "a worker lands only the step dispatch gives it") {
			t.Errorf("with live measurement run, worker landing %s answered %v; want refusal", refused, err)
		}
	}
}

// TestDispatchFromALinkedWorktreeSeesTheTrunksMeasurementRun holds dispatch and admission run from a linked worktree to
// the measurement run the trunk's checkout keeps (SQA-795): while it measures, dispatch there gives the host step and
// admission refuses the card step, as they do in the trunk's checkout. They had read the linked worktree's own process
// state, which kept no run, and handed out card steps while a cycle held the card.
func TestDispatchFromALinkedWorktreeSeesTheTrunksMeasurementRun(t *testing.T) {
	t.Parallel()
	marked := Item{ID: "bridge", Title: "bridge", Steps: []Step{{ID: "capture", Title: "capture", Verify: "go test -tags modeltest ./internal/p -run '^TestA$'"}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "true"}}}
	document := Plan{Campaign: "fixture", Items: []Item{marked, host}}
	repository := planRepository(t, document)
	linked := filepath.Join(t.TempDir(), "linked")
	git(t, repository, "worktree", "add", "-q", "--detach", linked, "HEAD")
	request := DispatchRequest{Mode: ExecutionInteractive, Worker: "fixture-worker"}

	testcheck.Must(processlock.StateIgnore.Place(repository))(t)
	recordPath := filepath.Join(repository, processlock.StateDirectory, processlock.MeasurementRun.Name())
	testcheck.NoError(t, jsonfile.Write(recordPath, MeasurementRun{Process: os.Getpid(), Started: time.Now()}, 0o600))
	if dispatched := testcheck.Must(ResolveDispatch(t.Context(), linked, request, noneFailing))(t); dispatched.Item != "host" {
		t.Errorf("from a linked worktree while the trunk's measurement run holds the card, dispatch gave %q; want host, the step that needs no card", dispatched.Item)
	}
	if err := AdmitLanding(t.Context(), linked, document, request, []Ref{{Item: "bridge", Step: "capture"}}); err == nil {
		t.Error("from a linked worktree while the trunk's measurement run holds the card, admission let a worker land the card step")
	}
	testcheck.NoError(t, AdmitLanding(t.Context(), linked, document, request, []Ref{{Item: "host", Step: "do"}}))

	// The trunk's failing tests are read from its records as well (SQA-796): dispatch had handed the linked worktree to
	// Failing, whose own records kept none, and named no failure of a red trunk.
	t.Run("it names the trunk's failing tests", func(t *testing.T) {
		failure := PassedTest("overgo/internal/q", "TestB")
		testcheck.NoError(t, RecordEachTestResult(testcheck.Must(processlock.TrunkOf(t.Context(), repository))(t), map[string]TestResult{failure: {Commit: "c", Failed: true, Ended: time.Now()}}))
		kept := func(_ context.Context, trunk processlock.Trunk) (failed []string, err error) {
			results, err := ReadTestResults(trunk)
			for key, result := range results {
				if result.Failed {
					failed = append(failed, key)
				}
			}
			return failed, err
		}
		if dispatched := testcheck.Must(ResolveDispatch(t.Context(), linked, request, kept))(t); !slices.Equal(dispatched.FailedTests, []string{failure}) {
			t.Errorf("from a linked worktree while the trunk keeps %s failing, dispatch named %v failing; want it", failure, dispatched.FailedTests)
		}
	})
}
