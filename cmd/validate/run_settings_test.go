package main

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/parity"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/vqaserve"
)

// TestTwoRunsAtOnceKeepTheirOwnSettings holds what a run reads of the run around it to the run's own. Two phases of
// different measurement runs at once each name their own cell's failure in their own run's record, and each
// publication reads its own model's reading as not measured and the other's as standing; two parity runs at once, each
// with its own decoder, each answer what their own decoder answered. The run record had been read from the process
// environment and the decoder from a package variable, which a test replaced, so every test that named either ran
// alone (SQA-758).
func TestTwoRunsAtOnceKeepTheirOwnSettings(t *testing.T) {
	t.Parallel()
	models := []artifact.ID{testutil.ArtifactID(t, artifact.KindModel, "first"), testutil.ArtifactID(t, artifact.KindModel, "second")}
	rows := make([]scorecard.Row, len(models))
	for index, model := range models {
		reading := scorecard.Cell{Value: 0.5, Source: testutil.ArtifactID(t, artifact.KindEvaluation, model.String()), Contract: scorecard.Contract{Suite: "store/mmlu-pro"}}
		rows[index] = scorecard.Row{Model: model, Cells: map[metric.Name]scorecard.Cell{metric.Quality: reading}}
	}
	published, publishedErr := make([][]scorecard.Row, len(models)), make([]error, len(models))
	var phases sync.WaitGroup
	for index, model := range models {
		record := filepath.Join(t.TempDir(), "measurement_run.json")
		began := time.Date(2026, 12, 10, 21, 0, 0, 0, time.UTC)
		testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
		ctx := withRecords(t.Context(), runRecords{record: record})
		phases.Go(func() {
			noteFailedCell(ctx, io.Discard, ModelValidation{Model: model, Kind: recipe.TaskInference, Validation: "mmlu-pro"}, model.String()+" mmlu-pro", errors.New("the suite did not answer"))
			published[index], publishedErr[index] = withoutFailedEvaluations(ctx, rows)
		})
	}
	phases.Wait()
	for index := range models {
		testcheck.NoError(t, publishedErr[index])
		for row, read := range published[index] {
			if failed := !read.Cells[metric.Quality].Measured(); failed != (row == index) {
				t.Errorf("run %d publishes %s's reading as not measured: %t; want only its own cell's failure read", index, read.Model, failed)
			}
		}
	}

	image := filepath.Join(t.TempDir(), "image")
	testcheck.NoError(t, os.WriteFile(image, []byte("image"), 0o600))
	answers := []string{"here", "there"}
	answered, answeredErr := make([]string, len(answers)), make([]error, len(answers))
	var decoding sync.WaitGroup
	decoding.Add(len(answers))
	var runs sync.WaitGroup
	for index, want := range answers {
		store := overgodbtest.Open(t, t.TempDir())
		model := testutil.ArtifactID(t, artifact.KindModel, "vqa-model")
		testutil.PublishArtifact(t, store, model)
		program := testcheck.Must(modelrecipe.CompileCapability(testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskVQA, model))(t)))(t)
		// decoded says this run is decoding, or has ended without: each decoder answers once both runs have said so, so
		// the two runs are under way at once.
		decoded := sync.OnceFunc(decoding.Done)
		ctx := context.WithValue(t.Context(), vqaRuntimeKey{}, vqaRuntime{
			prepare: func(string, []byte, string) (vqaserve.Prepared, error) { return vqaserve.Prepared{}, nil },
			answer: func(context.Context, string, vqaserve.Prepared, int, func(string)) (vqaserve.Result, string, error) {
				decoded()
				decoding.Wait()
				return vqaserve.Result{Generated: []int{index}}, want, nil
			},
		})
		campaign := &campaignContext{Campaign: parity.NewCampaign(filepath.Join(t.TempDir(), "parity.log"))}
		runs.Go(func() {
			defer decoded()
			execution, err := executeVQAProgram(campaign, ctx, store, model, program, image, "where?", "VERIFY")
			answered[index], answeredErr[index] = execution.text, err
		})
	}
	runs.Wait()
	for index, want := range answers {
		if answeredErr[index] != nil || answered[index] != want {
			t.Errorf("parity run %d answered %q, %v; want its own decoder's %q", index, answered[index], answeredErr[index], want)
		}
	}
}

// withRecords is ctx with the runs under it reading and writing records, a test's own, as run names the process's
// (runRecords).
func withRecords(ctx context.Context, records runRecords) context.Context {
	return context.WithValue(ctx, runRecordsKey{}, records)
}
