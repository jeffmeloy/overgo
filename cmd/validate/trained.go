package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/gosource"
	"overgo/internal/hfconvert"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// trainedModel names a pending checkpoint and whether it has an inference activation.
type trainedModel struct {
	path     string
	admitted bool
}

// benchmarkTrained supplies the guard's comparison for each activated checkpoint still due.
func benchmarkTrained(ctx context.Context, output io.Writer, root, repository string) error {
	models, err := unmeasuredTrained(ctx, repository)
	if err != nil {
		return err
	}
	steps, err := newOnboarding(root, output)
	if err != nil {
		return err
	}
	// Each model's steps start the same tools, built once for them all, as a run's cells do (runToolsKey).
	var tools gosource.Binaries
	steps.ready(context.WithValue(ctx, runToolsKey{}, &tools), output, models)
	return tools.Remove()
}

// ready leaves activation to explicit onboarding, even on a later measurement cycle.
func (steps onboarding) ready(ctx context.Context, output io.Writer, models []trainedModel) {
	for _, model := range models {
		if !model.admitted {
			fmt.Fprintf(output, "validate: trained model %s awaits explicit onboarding before inference measurement\n", model.path)
			continue
		}
		if err := steps.benchmark(ctx, output, model.path); err != nil {
			fmt.Fprintf(output, "validate: trained model %s is not measured yet, and the next run takes it up: %v\n", model.path, err)
		}
	}
}

// unmeasuredTrained is each trained model present and still to be measured.
func unmeasuredTrained(ctx context.Context, repository string) (models []trainedModel, err error) {
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	entries, truncated, err := discovery.RegisteredCatalog(ctx, store, catalogLimit, nil)
	if err != nil {
		return nil, err
	}
	if truncated {
		return nil, fmt.Errorf("validate: registered catalog exceeds listing bound %d; raise the bound", catalogLimit)
	}
	for _, entry := range entries {
		if !entry.Trained || entry.Measured || !entry.Present {
			continue
		}
		model := trainedModel{path: entry.Location, admitted: slices.ContainsFunc(entry.Capabilities, func(c discovery.Capability) bool {
			return c.Task == recipe.TaskInference
		})}
		if model.admitted {
			directory := filepath.Dir(model.path)
			if viewed, err := hfconvert.Viewed(directory); err != nil {
				return nil, err
			} else if viewed {
				model.path = directory
			}
		}
		models = append(models, model)
	}
	return models, nil
}

// measuredCells keeps the trained models whose every owed cell was acquired by this run, each with the task and recipe its
// mark names. A model with a cell that failed, or that a run narrowed to one validation did not ask for, has not had its
// measurement, and the next run measures it.
func measuredCells(cells []Selected, acquired map[artifact.ID]int) []ModelValidation {
	var measured []ModelValidation
	seen := map[artifact.ID]bool{}
	for _, sel := range cells {
		if sel.Trained && !sel.Measured && sel.Kind == recipe.TaskInference && !seen[sel.Model] && acquired[sel.Model] == sel.Owed {
			seen[sel.Model] = true
			measured = append(measured, sel.ModelValidation)
		}
	}
	return measured
}

// markMeasured records the one measurement of each model in the store.
func markMeasured(ctx context.Context, storeRoot string, measured []ModelValidation) (err error) {
	if len(measured) == 0 {
		return nil
	}
	repository, err := overgodb.Create(storeRoot)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, repository.Close()) }()
	for _, cell := range measured {
		if err := modelrecipe.MarkMeasured(ctx, repository, cell.Model, cell.Kind, cell.Recipe); err != nil {
			return err
		}
	}
	return nil
}
