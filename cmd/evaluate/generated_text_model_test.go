//go:build modeltest

package main

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// The minimum calibration for the control-vector fixture. Keep its answers
// in a private store and leave every scoring draw unopened.
func TestGeneratedTextCalibration4B(t *testing.T) {
	// Serial. All levels share one unedited runner.
	openCalibrated4B(t)
}

func openCalibrated4B(t *testing.T) (*inference.Runner, evaluation.GeneratedTextReading) {
	t.Helper()
	path := testcheck.Must(dataroot.Resolve())(t).References("bookstudio", "text_encoders", "Qwen3-4B-Instruct-2507-Q8_0.gguf")
	r := openSolverFixture(t, path, "model:sha256:fe11b4ec25d56025313790057f8bc033f3367994fa8c5e5196701915110a0d10")
	id := testcheck.Must(r.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
	store := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "generated-text/authorities", Artifacts: []artifact.Descriptor{{ID: id.Model}, {ID: id.Definition}, {ID: id.Recipe}}}))(t)
	env := testcheck.Must(processReading().onCard(0))(t)
	campaign := testcheck.Must(evaluation.NewCampaign(store, r, id, env, runrecord.RunningCommit()))(t)
	session := nativeSession{campaignSession: campaignSession{store, campaign, id.Model}, runner: r}
	testcheck.NoError(t, session.EvaluateDerived(t.Context(), "generated-text/1"))
	// Read back the command's reports. No prompt should reach the runner again.
	reading := testcheck.Must(campaign.GeneratedText(t.Context(), 1, 0))(t)
	if len(reading.Calibration) != 3 || reading.Scored.Total != 0 {
		t.Fatalf("expected three calibration levels only: %+v", reading)
	}
	for _, level := range reading.Calibration {
		if level.Total != 5 || level.Previous != level.Total || level.P == nil || *level.P != float64(level.Correct)/float64(level.Total) {
			t.Fatalf("incomplete calibration: %+v", level)
		}
		t.Logf("length=%d correct=%d/%d p=%g", level.Length, level.Correct, level.Total, *level.P)
	}
	t.Logf("selected length=%d", reading.Selected)
	return r, reading
}
