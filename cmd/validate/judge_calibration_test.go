package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/evaluation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestTheJudgeACalibrationSuiteNamesIsCalibrated holds which judge a cycle calibrates and how: the one a suite of the
// datasets root the judge is calibrated on names, by the file it names it by, with a suite the root does not hold naming
// none; and its cell runs evaluate's calibration on the judge's weights through the projector its active projection
// recipe binds, refused with no projector named.
func TestTheJudgeACalibrationSuiteNamesIsCalibrated(t *testing.T) {
	t.Parallel()
	datasets := t.TempDir()
	held := filepath.Join(datasets, evaluation.JudgeCalibrations[0].Suite)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(held), 0o755))
	testcheck.NoError(t, os.WriteFile(held, []byte(`{"kind":"generated-answer","judge":"judge.gguf","cases":[]}`), 0o600))
	judges := testcheck.Must(evaluation.CalibratedJudges(datasets))(t)
	if len(judges) != 1 || !judges["judge.gguf"] {
		t.Fatalf("the calibration suites name the judges %v, want judge.gguf alone", judges)
	}
	cell := ModelValidation{Kind: recipe.TaskProjection, Validation: judgeCalibration, Location: "/models/judge.gguf", Projector: "/models/mmproj.gguf"}
	name, args, err := reacquireCommand(cell, "")
	want := []string{"run", "./cmd/evaluate", "-build-judge-calibration", "/models/judge.gguf", "-projector", "/models/mmproj.gguf"}
	if err != nil || name != "go" || !slices.Equal(args, want) {
		t.Fatalf("the judge's calibration runs %s %v (%v), want go %v", name, args, err, want)
	}
	cell.Projector = ""
	if _, _, err := reacquireCommand(cell, ""); err == nil {
		t.Fatal("a judge's calibration with no projector named has a command")
	}
}
