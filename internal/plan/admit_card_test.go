package plan

import (
	"os"
	"path/filepath"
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
