package main

import (
	"bytes"
	"context"
	"io"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestACellTheRunDidNotChooseOwesNoReading separates models under comparison from serving readings owed this cycle.
func TestACellTheRunDidNotChooseOwesNoReading(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	record := filepath.Join(directory, "run.json")
	ctx := withRecords(t.Context(), runRecords{record: record, credit: filepath.Join(directory, "credit.json")})
	began := time.Date(2026, 11, 28, 3, 32, 0, 0, time.UTC)
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))

	cell := func(name string, task recipe.Task, validation string) Selected {
		return Selected{ModelValidation: ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name),
			ModelName: name, Kind: task, Validation: validation, Location: "C:/models/" + name,
		}}
	}
	qwen, moss := cell("Qwen3.5-4B", recipe.TaskInference, servingValidation), cell("MOSS", recipe.TaskImageGen, servingValidation)
	measure := func(context.Context, io.Writer, func() error) (landing.Reading, error) { return landing.Reading{}, nil }
	var out bytes.Buffer
	chosen := Plan{Run: []Selected{qwen}, NotChosen: []Selected{moss}}
	testcheck.NoError(t, executeMeasured(ctx, &out, recipeModule(t), "C:/stores/selected", nil, chosen, scopeCells, measure))

	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "docs/verification/measured_models.json", `{"models": [{"name": "MOSS"}, {"name": "Qwen3.5-4B"}]}`, 0o600)
	other := cell("off-list", recipe.TaskInference, servingValidation)
	rows := []scorecard.Row{{Model: moss.Model, Name: moss.ModelName, Task: moss.Kind},
		{Model: qwen.Model, Name: qwen.ModelName, Task: qwen.Kind}, {Model: other.Model, Name: other.ModelName, Task: other.Kind}}
	store := overgodbtest.Create(t, t.TempDir())
	check := func(want ...string) {
		t.Helper()
		var run plan.MeasurementRun
		testcheck.NoError(t, jsonfile.Decode(record, &run))
		if run.Chosen == nil || !slices.Equal(run.Chosen, want) {
			t.Errorf("serving work = %v (missing %t), want %v", run.Chosen, run.Chosen == nil, want)
		}
		for _, row := range testcheck.Must(markUnchosen(ctx, store, root, rows))(t) {
			if row.Unchosen != (row.Model == other.Model) {
				t.Errorf("%s unchosen %t after choosing %v, only the off-list model should be excluded", row.Name, row.Unchosen, run.Chosen)
			}
		}
	}
	check(qwen.Model.String() + " " + string(qwen.Kind))
	noteChosen(ctx, &out, Plan{})
	check()
	noteChosen(ctx, &out, Plan{Run: []Selected{cell(qwen.ModelName, qwen.Kind, "mmlu-pro"), cell("projector", recipe.TaskProjection, projectionProof)},
		Background: []Selected{cell("other", recipe.TaskInference, "bbh")}})
	check()
	noteChosen(ctx, &out, Plan{Run: []Selected{moss, moss, cell(moss.ModelName, moss.Kind, imageUserSize)}})
	key := moss.Model.String() + " " + string(moss.Kind)
	check(key, key+" user-size")
}
