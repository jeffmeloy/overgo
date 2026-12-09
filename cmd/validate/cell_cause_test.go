package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// cellCauseChild has the test binary, started again, stand for a cell's producer: it prints a preamble to its standard
// error and then fails, through clioptions.Main where the setting says "main", and outside it otherwise.
const cellCauseChild = "OVERGO_TEST_CELL_CAUSE_CHILD"

// TestACellsFailureIsTheErrorItsCommandEndedOn holds SQA-695: a cell whose command prints a preamble before it fails,
// as hostmath prints its calibration line, fails with the error the command ended on, which clioptions.Main writes to
// the file the cell names (clioptions.CommandCause), and the run's record names that cause; a command that ends outside
// Main's error path is named by the last line it printed. The cell had failed with its standard error whole, which the
// record cut to its first line: the calibration line stood for an Unlimited-OCR projection proof's failure.
func TestACellsFailureIsTheErrorItsCommandEndedOn(t *testing.T) {
	if mode := os.Getenv(cellCauseChild); mode != "" {
		fmt.Fprintln(os.Stderr, "[hostmath-dispatch-calibration] task=124ns f32=0.3361ns/mac f64=0.4968ns/mac workers=32")
		if mode != "main" {
			fmt.Fprintln(os.Stderr, "the producer's last word")
			os.Exit(3)
		}
		clioptions.Main(func() error { return errors.New("the projection proof refused: the projector is absent") })
		return
	}
	// Serial: it names a run record of its own in the process environment.
	record := filepath.Join(t.TempDir(), "run.json")
	began := time.Date(2026, 12, 8, 15, 13, 17, 0, time.UTC)
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
	t.Setenv(clioptions.MeasurementRunEnvironment, record)
	producer := func(mode string) error {
		return runCell(t.Context(), io.Discard, t.TempDir(), os.Args[0], []string{"-test.run=^TestACellsFailureIsTheErrorItsCommandEndedOn$"}, cellCauseChild+"="+mode)
	}
	failed := producer("main")
	if failed == nil || !strings.Contains(failed.Error(), "the projector is absent") || strings.Contains(failed.Error(), "calibration") {
		t.Fatalf("a producer that failed through Main after a preamble failed the cell with %v; want the error it ended on", failed)
	}
	proof := ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, "unlimited-ocr"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "unlimited-ocr"),
		ModelName: "Unlimited-OCR-bf16.gguf", Kind: recipe.TaskProjection, Validation: projectionProof}
	noteFailedCell(io.Discard, proof, "Unlimited-OCR-bf16.gguf "+projectionProof, failed)
	var run plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &run))
	if named := run.Phases[0].Failed; len(named) != 1 || !strings.Contains(named[0], "the projector is absent") || strings.Contains(named[0], "calibration") {
		t.Errorf("the run's record names %q; want the proof's failure by the error its command ended on", named)
	}
	if outside := producer("outside"); outside == nil || !strings.Contains(outside.Error(), "the producer's last word") || strings.Contains(outside.Error(), "calibration") {
		t.Errorf("a producer that ended outside Main failed the cell with %v; want the last line it printed", outside)
	}
}
